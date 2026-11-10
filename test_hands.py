"""Gesture, clutch, filter and safety checks: python test_hands.py"""
import threading
import time
from types import SimpleNamespace as P

import numpy as np

import hands
from hands import Events, HandPilot, OneEuro, Sticks, gesture

S = 0.15  # palm size in image fractions


def hand(x, y, fingers=(1, 1, 1, 1), thumb="out", gap=None, rot=0.0, sz=S):
    """Synthetic 21 landmarks. (x, y) = palm centre (landmark 9); wrist is sz below it.
    fingers = extended flags for index..pinky; thumb in out | tucked | down; gap = pinch gap in palm sizes;
    sz = palm size; rot = clockwise on-screen roll of the hand in rad (rotates the index/pinky knuckle line)."""
    lm = [P(x=x, y=y) for _ in range(21)]
    lm[0] = P(x=x, y=y + sz)
    for i, (tip, pip) in enumerate(hands.FINGERS):
        fx = x + (i - 1.5) * 0.3 * sz
        lm[pip] = P(x=fx, y=y + sz - 1.2 * sz)
        lm[tip] = P(x=fx, y=y + sz - (2.0 if fingers[i] else 0.5) * sz)
    t = {"out": ((-.4, .6), (-.7, .4), (-1.0, .3)),
         "tucked": ((-.4, .6), (-.3, .5), (-.15, .55)),
         "down": ((-.3, .8), (-.3, 1.3), (-.3, 1.8))}[thumb if gap is None else "out"]
    for i, (dx, dy) in zip((2, 3, 4), t):
        lm[i] = P(x=x + dx * sz, y=y + dy * sz)
    if gap is not None:  # thumb tip meets index tip
        lm[4] = P(x=lm[8].x + gap * sz, y=lm[8].y)
    c, s_ = np.cos(rot), np.sin(rot)
    lm[5], lm[17] = (P(x=x + sgn * 0.4 * sz * c, y=y + sgn * 0.4 * sz * s_) for sgn in (-1, 1))
    return lm


def world(pitch_rad):
    """Synthetic MediaPipe world landmarks (metres): wrist at the origin, middle knuckle 9 cm up, tipped toward
    the camera (smaller z) by pitch_rad."""
    w = [P(x=0.0, y=0.0, z=0.0) for _ in range(21)]
    w[9] = P(x=0.0, y=-0.09 * np.cos(pitch_rad), z=-0.09 * np.sin(pitch_rad))
    return w


def run(sticks, hand_fn, frames=40, t0=0.0, world_fn=None):
    """Feed the same hand pose for `frames` frames at 30 Hz; return last cmd."""
    for k in range(frames):
        cmd, info = sticks.update(t0 + k / 30, hand_fn(), [world_fn()] if world_fn else None)
    return cmd


# ---- gestures
assert gesture(hand(.5, .5)) == "palm"
assert gesture(hand(.5, .5, (0, 0, 0, 0), "tucked")) == "fist"
assert gesture(hand(.5, .5, (0, 0, 0, 0), "down")) == "thumbs_down"
assert gesture(hand(.5, .5, (1, 1, 0, 0), "tucked")) == "other"  # peace sign
assert gesture(hand(.5, .5, (1, 1, 1, 1), "tucked")) == "other"  # four fingers, thumb tucked
assert gesture(hand(.5, .5, (1, 0, 0, 0), "out", gap=0.1)) == "pinch"

# ---- clutch + relative sticks: nothing moves unless pinching
st = Sticks(clutch="pinch")
assert not run(st, lambda: [hand(.75, .3)]).any(), "open hand far from centre must not command"
assert not st.grab

st = Sticks(clutch="pinch")
assert not run(st, lambda: [hand(.9, .8, gap=0.1)], frames=5).any(), "neutral = where the pinch started"
cmd = run(st, lambda: [hand(.9, .8 - 1.5 * S, gap=0.1)], t0=1)  # move up one full stick range
assert cmd[0] > 1.8 and cmd[1] == 0 and not cmd[2:].any(), f"right pinch up = forward: {cmd}"
cmd = run(st, lambda: [hand(.9 - 0.3 * S, .8, gap=0.1)], t0=3)  # lands exactly on neutral first, then moves
assert cmd[1] > 0 and cmd[0] == 0, f"right pinch left = strafe left (vy>0): {cmd}"
assert not run(st, lambda: [hand(.9, .8)], t0=5).any() and not st.grab, "release = centred"

st = Sticks(clutch="pinch")
run(st, lambda: [hand(.2, .6, gap=0.1)], frames=3)
cmd = run(st, lambda: [hand(.2, .6 - 1.5 * S, gap=0.1)], t0=1)
assert cmd[2] > 0.9 and not cmd[[0, 1, 3]].any(), f"left pinch up = climb: {cmd}"
cmd = run(st, lambda: [hand(.2 - 1.5 * S, .6, gap=0.1)], t0=3)
assert cmd[3] > 1.2 and not cmd[:3].any(), f"left pinch to screen-left = yaw CCW: {cmd}"
st.update(9.0, [])
assert not st.update(9.5, [])[0].any() and not st.grab, "lost hand = centred (after the grace period)"

st = Sticks(clutch="pinch")
run(st, lambda: [hand(.75, .5, gap=0.4)], frames=3)
assert not st.grab, "gap between ON and OFF must not start a grab"
run(st, lambda: [hand(.75, .5, gap=0.1)], frames=3, t0=1)
run(st, lambda: [hand(.75, .5, gap=0.4)], frames=3, t0=2)
assert st.grab, "gap between ON and OFF must not release a grab (hysteresis)"
run(st, lambda: [hand(.75, .5, gap=0.8)], frames=12, t0=3)
assert not st.grab

# ---- default clutch = open hand: grab by showing it, let go with a fist
OPEN, THREE, TWO = (1, 1, 1, 1), (1, 1, 1, 0), (1, 1, 0, 0)
FIST = dict(fingers=(0, 0, 0, 0), thumb="tucked")
st = Sticks()
assert not st.update(0, [])[0].any() and not st.grab, "no hands = centred"
assert not run(st, lambda: [hand(.9, .8)], frames=5).any() and st.grab, "open hand grabs where it appears: neutral there, no jump"
cmd = run(st, lambda: [hand(.9, .8 - 1.5 * S)], t0=1)
assert cmd[0] > 1.8 and not cmd[1:].any(), f"open hand up = forward: {cmd}"
cmd = run(st, lambda: [hand(.9 - 1.5 * S, .8 - 1.5 * S)], t0=3)
assert cmd[1] > 1.8, f"open hand moved left = strafe left: {cmd}"
assert not run(st, lambda: [hand(.9 - 1.5 * S, .8 - 1.5 * S, **FIST)], t0=5).any() and not st.grab, "fist lets go"
assert not run(st, lambda: [hand(.9, .5, **FIST)], t0=7).any() and not st.grab, "a fist never grabs"
assert not run(st, lambda: [hand(.9, .5, fingers=TWO, thumb="tucked")], t0=9).any() and not st.grab, "two fingers (peace sign) never grab"
run(st, lambda: [hand(.9, .5, fingers=THREE, thumb="tucked")], t0=11)
assert st.grab, "a relaxed hand with 3 fingers out grabs"
run(st, lambda: [hand(.9, .5, fingers=TWO, thumb="tucked")], t0=13)
assert st.grab, "hysteresis: closing a little keeps the grab"
run(st, lambda: [hand(.9, .5, fingers=(1, 0, 0, 0), thumb="tucked")], t0=15)
assert not st.grab, "closing further lets go"
run(st, lambda: [hand(.9, .5, **dict(FIST, thumb="down"))], t0=17)
assert not st.grab, "thumbs-down (landing gesture) never grabs"
st = Sticks()
run(st, lambda: [hand(.2, .6)], frames=3)
cmd = run(st, lambda: [hand(.2, .6 - 1.5 * S)], t0=1)
assert cmd[2] > 0.9 and not cmd[[0, 1, 3]].any(), f"left open hand up = climb: {cmd}"
st = Sticks(tilt=True)
run(st, lambda: [hand(.75, .5)], frames=3, world_fn=lambda: world(0))
cmd = run(st, lambda: [hand(.75, .5, rot=0.6)], t0=1, world_fn=lambda: world(0.6))
assert cmd[0] > 1.8 and cmd[1] < -1.8, f"tilt works with the open-hand clutch: {cmd}"

# ---- stick travel: palm-relative for far/small hands, capped for a hand close to the camera
for size, travel in ((0.08, 0.08), (0.15, 0.15), (0.35, 0.2)):  # (palm size, travel for a full stick)
    st = Sticks()
    run(st, lambda: [hand(.75, .6, sz=size)], frames=3)
    cmd = run(st, lambda: [hand(.75, .6 - travel, sz=size)], t0=1)
    assert cmd[0] > 1.9, f"palm {size}: moving {travel} should give a full stick, got {cmd[0]:.2f}"
    st = Sticks()
    run(st, lambda: [hand(.75, .6, sz=size)], frames=3)
    cmd = run(st, lambda: [hand(.75, .6 - travel / 2, sz=size)], t0=1)
    assert 0.5 < cmd[0] < 1.4, f"palm {size}: half travel should be about half stick, got {cmd[0]:.2f}"

# ---- grabs survive short dropouts (foreshortened fingers, a missed frame) and a hand crossing the centre line
def feed(st, poses, t0, step=1 / 30):
    for k, p in enumerate(poses):
        cmd, _ = st.update(t0 + k * step, p)
    return cmd


up = [hand(.75, .6 - .2)]
st = Sticks()
feed(st, [[hand(.75, .6)]] * 3, 0)
assert feed(st, [up] * 20, 0.2)[0] > 1.9, "driving forward"
assert feed(st, [[hand(.75, .4, **FIST)]] * 3, 1.0)[0] > 1.9, "a 0.1 s fist/flicker must not stop the drone"
assert feed(st, [up] * 5, 1.2)[0] > 1.9 and st.grab, "...and the neutral must not reset when the hand reopens"
assert feed(st, [[hand(.75, .4, **FIST)]] * 12, 1.5)[0] == 0 and not st.grab, "a real fist (0.4 s) lets go"
st = Sticks()
feed(st, [[hand(.75, .6)]] * 3, 0)
feed(st, [up] * 20, 0.2)
assert feed(st, [[]] * 3, 1.0)[0] > 1.9, "a 0.1 s tracking dropout keeps going"
assert feed(st, [[]] * 12, 1.2)[0] == 0 and not st.grab, "a hand gone for 0.4 s lets go"
st = Sticks()  # fingers flickering 4-1-4-1 every 0.1 s never resets the neutral
for k in range(8):
    feed(st, [[hand(.75, .6 - (0.1 if k > 1 else 0), **(FIST if k % 2 else {}))]] * 3, k * 0.1)
assert st.grab[True][1] == .6, "anchor stayed where the first grab happened"
st = Sticks()  # right hand drifts left over the centre line: still the right stick (strafe), not a new left stick
feed(st, [[hand(.55, .5)]] * 3, 0)
cmd = feed(st, [[hand(.35, .5)]] * 20, 0.2)
assert cmd[1] > 1.9 and not cmd[[0, 2, 3]].any() and list(st.grab) == [True], f"stick switched sides: {cmd} {list(st.grab)}"
st = Sticks()  # two hands keep their own sticks whatever order MediaPipe lists them in
feed(st, [[hand(.2, .6), hand(.8, .6)]] * 3, 0)
c1 = feed(st, [[hand(.8, .4), hand(.2, .4)]] * 20, 0.2)
assert c1[0] > 1.9 and c1[2] > 0.9, f"order swapped the sticks: {c1}"
st = Sticks()
feed(st, [[hand(.75, .6)]], 0)
assert st.fingers == {True: 4}, st.fingers

# ---- --tilt: wrist roll drives the left/right axis, sliding sideways does not
st = Sticks(tilt=True, clutch="pinch")
run(st, lambda: [hand(.75, .5, gap=0.1)], frames=3)
cmd = run(st, lambda: [hand(.75 + 1.5 * S, .5, gap=0.1)], t0=1)
assert not cmd.any(), f"tilt mode must ignore sideways sliding: {cmd}"
st = Sticks(tilt=True, clutch="pinch")
run(st, lambda: [hand(.75, .5, gap=0.1)], frames=3, world_fn=lambda: world(0))
cmd = run(st, lambda: [hand(.9, .2, gap=0.1)], t0=1, world_fn=lambda: world(0))
assert not cmd.any(), f"tilt mode with world landmarks must ignore position entirely: {cmd}"
cmd = run(st, lambda: [hand(.75, .5, gap=0.1, rot=0.6)], t0=3)
assert cmd[1] < -1.8 and abs(cmd[0]) < 1e-6, f"right hand rolled clockwise = strafe right (vy<0): {cmd}"
cmd = run(st, lambda: [hand(.75, .5, gap=0.1, rot=-0.6)], t0=5)
assert cmd[1] > 1.8, f"anticlockwise = strafe left: {cmd}"
cmd = run(st, lambda: [hand(.75, .5 - 1.5 * S, gap=0.1)], t0=7)
assert cmd[0] > 1.8 and abs(cmd[1]) < 1e-6, f"without world landmarks up/down falls back to position: {cmd}"
st = Sticks(tilt=True, clutch="pinch")
run(st, lambda: [hand(.2, .5, gap=0.1)], frames=3)
cmd = run(st, lambda: [hand(.2, .5, gap=0.1, rot=0.6)], t0=1)
assert cmd[3] < -1.2, f"left hand rolled clockwise = yaw right (negative): {cmd}"
st = Sticks(tilt=True, clutch="pinch")  # angle wraps at +-pi: 3.0 -> -3.0 rad is a small clockwise turn, not a huge anticlockwise one
run(st, lambda: [hand(.75, .5, gap=0.1, rot=3.0)], frames=3)
cmd = run(st, lambda: [hand(.75, .5, gap=0.1, rot=3.0 + 0.28)], t0=1)
assert -1.2 < cmd[1] < -0.3, f"wrap-around: {cmd}"

# ---- --tilt pitch: fingers tipped toward the camera = forward (right hand) / climb (left hand)
st = Sticks(tilt=True, clutch="pinch")
run(st, lambda: [hand(.75, .5, gap=0.1)], frames=3, world_fn=lambda: world(0.1))  # grab with the hand already tipped a bit
cmd = run(st, lambda: [hand(.75, .5, gap=0.1)], t0=1, world_fn=lambda: world(0.1 + 0.6))
assert cmd[0] > 1.8 and abs(cmd[1]) < 1e-6, f"right hand tipped toward camera = forward: {cmd}"
cmd = run(st, lambda: [hand(.75, .5, gap=0.1)], t0=3, world_fn=lambda: world(0.1 - 0.6))
assert cmd[0] < -1.8, f"tipped away = backward: {cmd}"
cmd = run(st, lambda: [hand(.75, .5, gap=0.1)], t0=5, world_fn=lambda: world(0.1 + 0.05))
assert not cmd.any(), f"tiny tilt stays inside the deadzone: {cmd}"
cmd = run(st, lambda: [hand(.75, .5, gap=0.1, rot=0.6)], t0=7, world_fn=lambda: world(0.1 + 0.6))
assert cmd[0] > 1.8 and cmd[1] < -1.8, f"roll and pitch together: {cmd}"
st = Sticks(tilt=True, clutch="pinch")
run(st, lambda: [hand(.2, .5, gap=0.1)], frames=3, world_fn=lambda: world(0))
cmd = run(st, lambda: [hand(.2, .5, gap=0.1)], t0=1, world_fn=lambda: world(0.6))
assert cmd[2] > 0.9 and not cmd[[0, 1, 3]].any(), f"left hand tipped toward camera = climb: {cmd}"
st = Sticks(tilt=False, clutch="pinch")  # normal mode ignores world landmarks
run(st, lambda: [hand(.75, .5, gap=0.1)], frames=3, world_fn=lambda: world(0))
assert not run(st, lambda: [hand(.75, .5, gap=0.1)], t0=1, world_fn=lambda: world(0.6)).any(), "pitch must not matter without --tilt"
for _ in range(3):  # world landmark noise is smoothed: +-0.05 rad of jitter must not flicker past the deadzone often
    st = Sticks(tilt=True, clutch="pinch")
    rng = np.random.default_rng(1)
    run(st, lambda: [hand(.75, .5, gap=0.1)], frames=3, world_fn=lambda: world(0))
    out = [st.update(1 + k / 30, [hand(.75, .5, gap=0.1)], [world(rng.normal(0, 0.05))])[0][0] for k in range(60)]
    assert np.abs(out[15:]).max() < 0.5, f"pitch noise leaks into the stick: {np.abs(out[15:]).max():.2f}"

st = Sticks(tilt=True, clutch="pinch")  # live readout: filled while grabbed, cleared on release, drawable
run(st, lambda: [hand(.75, .5, gap=0.1)], frames=3, world_fn=lambda: world(0))
run(st, lambda: [hand(.75, .5, gap=0.1)], t0=1, world_fn=lambda: world(0.3))
assert st.dbg[True][1] > 5, f"pitch readout: {st.dbg}"
frame = hands.draw(np.zeros((480, 640, 3), np.uint8), np.zeros(4), {True: (.75, .5, True, (.75, .5))}, st.dbg)
assert frame.any(), "overlay drawn"
st.update(9.0, [hand(.75, .5)], [world(0)])
st.update(9.4, [hand(.75, .5)], [world(0)])
assert not st.dbg, "readout cleared on release"

st = Sticks(tilt=True, clutch="pinch")  # world data arriving mid-grab must not make the stick jump
run(st, lambda: [hand(.75, .5, gap=0.1)], frames=3)
cmd = run(st, lambda: [hand(.75, .5, gap=0.1)], t0=1, world_fn=lambda: world(0.5))
assert not cmd.any() and max(abs(v) for v in st.dbg[True]) < 1, f"stick jumped when world landmarks appeared: {cmd} {st.dbg}"

# ---- takeoff / land: only the right gesture, held long enough, in the right state
def fires(pose, flying, seconds=5.0, step=0.1):
    ev = Events()
    return {ev.update(k * step, [pose], flying) for k in range(int(seconds / step))} - {None}

assert fires(hand(.5, .5), flying=False) == {"takeoff"}
assert not fires(hand(.5, .5), flying=True), "open palm in flight must not do anything"
assert not fires(hand(.5, .5), flying=False, seconds=1.4), "palm held too briefly"
assert fires(hand(.5, .5, (0, 0, 0, 0), "down"), flying=True) == {"land"}
assert not fires(hand(.5, .5, (0, 0, 0, 0), "down"), flying=False), "thumbs-down on the ground"
for name, pose in (("fist", hand(.5, .5, (0, 0, 0, 0), "tucked")), ("peace", hand(.5, .5, (1, 1, 0, 0), "tucked")),
                   ("pinch", hand(.5, .5, (1, 0, 0, 0), gap=0.1)), ("four-no-thumb", hand(.5, .5, (1, 1, 1, 1), "tucked"))):
    for flying in (False, True):
        assert not fires(pose, flying), f"{name} must never take off or land (flying={flying})"
ev = Events()  # interrupted hold restarts
pose, other = hand(.5, .5), hand(.5, .5, (1, 1, 0, 0), "tucked")
assert [ev.update(t, [pose], False) for t in (0, 1.0)] == [None, None]
assert ev.update(1.2, [other], False) is None
assert ev.update(1.4, [pose], False) is None and ev.update(2.5, [pose], False) is None
assert ev.update(3.0, [pose], False) == "takeoff"

# ---- one-euro filter: calm when still, quick when moving
f, rng = OneEuro(), np.random.default_rng(0)
out = [f(0.03 * rng.choice([-1, 1]), k / 30) for k in range(90)]
assert np.std(out[30:]) < 0.5 * 0.03, f"jitter not suppressed: std {np.std(out[30:]):.4f} vs raw 0.03"
f = OneEuro()
f(0.0, 0.0)
step = [f(1.0, (k + 1) / 30) for k in range(10)]
assert step[-1] > 0.9, f"lags a deliberate move: {step}"

# ---- camera safety: a stalled or crashed camera must not leave the drone flying on old commands
class Cap:
    def __init__(self, fail=False):
        self.n, self.fail, self.gate = 0, fail, threading.Event()

    def read(self):
        self.n += 1
        if self.fail:
            raise OSError("camera unplugged")
        if self.n > 3:
            self.gate.wait(60)  # camera stalls
        return True, np.zeros((480, 640, 3), np.uint8)


pilot = HandPilot(Cap())
time.sleep(2)  # worker has consumed its 3 frames and is now stuck in read()
pilot.reading = pilot.reading._replace(cmd=np.ones(4), engaged=True, stamp=time.perf_counter())
assert pilot.latest().cmd.all(), "fresh reading passes through"
pilot.reading = pilot.reading._replace(stamp=time.perf_counter() - 1.0)
assert not pilot.latest().cmd.any() and not pilot.latest().engaged, "stale reading must centre the sticks"
pilot.cap.gate.set()
bad = HandPilot(Cap(fail=True))
time.sleep(1)
try:
    bad.latest()
    raise AssertionError("worker crash must surface")
except RuntimeError:
    pass
print("ok")
