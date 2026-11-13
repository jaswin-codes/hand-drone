"""Headless flight checks: python test_drone.py"""
import math

import numpy as np

from drone import Drone, euler, wrap

d = Drone(hover_height=1.0)

d.advance((0, 0, 0, 0), 6)
assert abs(d.pos[2] - 1.0) < 0.05, f"takeoff/hover z={d.pos[2]:.3f}"
assert np.linalg.norm(d.pos[:2]) < 0.1, f"drift {d.pos[:2]}"

d.advance((1, 0, 0, 0), 3)
assert d.pos[0] > 1.5 and abs(d.pos[1]) < 0.3, f"forward flight {d.pos}"
assert abs(d.pos[2] - 1.0) < 0.15, f"altitude lost in forward flight z={d.pos[2]:.3f}"

d.advance((0, 0, 0, 0), 3)
assert np.linalg.norm(d.data.qvel[:3]) < 0.1, f"did not stop, v={d.data.qvel[:3]}"

d.advance((0, 0, 0, 1), 1.5)
d.advance((0, 0, 0, 0), 2)
assert abs(wrap(d.yaw - 1.5)) < 0.2, f"yaw={d.yaw:.2f}"

x0, y0 = d.pos[:2].copy()
d.advance((1, 0, 0, 0), 2)  # must follow the new heading, not world +x
heading = math.atan2(d.pos[1] - y0, d.pos[0] - x0)
assert abs(wrap(heading - d.yaw)) < 0.3, f"moved {heading:.2f} rad, heading {d.yaw:.2f}"

d.advance((0, 0, 0, 0), 3)
x0, y0 = d.pos[:2].copy()
d.advance((0, 1, 0, 0), 2)  # strafe left = 90 deg CCW of heading
strafe = math.atan2(d.pos[1] - y0, d.pos[0] - x0)
assert abs(wrap(strafe - d.yaw - math.pi / 2)) < 0.3, f"strafe {strafe:.2f}, heading {d.yaw:.2f}"
d2 = Drone(); d2.advance((0, 0, 1, 0), 2)
assert d2.pos[2] > 1.8, f"climb z={d2.pos[2]:.2f}"
print("ok", d.pos.round(2), round(d.yaw, 2))

g = Drone(landed=True)  # starts on the ground and ignores sticks until takeoff
g.advance((1, 0, 1, 1), 2)
assert g.pos[2] < 0.1 and np.linalg.norm(g.pos[:2]) < 0.05 and not g.flying, f"moved while landed {g.pos}"
g.takeoff()
g.advance((0, 0, 0, 0), 5)
assert abs(g.pos[2] - 1.0) < 0.05 and g.flying, f"takeoff z={g.pos[2]:.2f}"
g.land()
g.advance((1, 0, 1, 0), 5)  # sticks ignored while landing
assert g.pos[2] < 0.1 and not g.flying and np.linalg.norm(g.pos[:2]) < 0.3, f"landing z={g.pos[2]:.2f} {g.pos}"
print("ok landed/takeoff/land")

# ---- 360 spin and flips: one full turn, back to level hover, never hit the floor
def turn_tracker(d, axis, sign, seconds=4.0):
    """Fly `seconds`, return (total angle turned about the body axis, min z, max |tilt| at the end)."""
    total, zmin = 0.0, 9.0
    for _ in range(int(seconds / 0.016)):
        before = d.yaw
        d.advance((0, 0, 0, 0), 0.016)
        total += wrap(d.yaw - before) if axis == 2 else sign * d.data.qvel[3 + axis] * 0.016
        zmin = min(zmin, d.pos[2])
    return total, zmin

s = Drone(); s.advance((0, 0, 0, 0), 4)
s.spin()
total, zmin = turn_tracker(s, 2, 1, 5)
assert abs(total - 2 * math.pi) < 0.3 and abs(wrap(s.yaw)) < 0.05, f"spin turned {total:.2f} rad, ended at yaw {s.yaw:.2f}"
assert abs(s.pos[2] - 1.0) < 0.05 and np.linalg.norm(s.pos[:2]) < 0.1, f"spin drifted {s.pos}"
s.spin(-1)
total, _ = turn_tracker(s, 2, -1, 5)
assert abs(total + 2 * math.pi) < 0.3, f"clockwise spin turned {total:.2f} rad"

for name, axis, sign in (("front", 1, 1), ("back", 1, -1), ("left", 0, -1), ("right", 0, 1)):
    f = Drone(); f.advance((0, 0, 0, 0), 4)
    f.flip(axis, sign)
    assert f.busy, f"{name} flip did not start"
    total, zmin = turn_tracker(f, axis, sign)
    roll, pitch, _ = euler(f.data.qpos[3:7])
    assert abs(total - 2 * math.pi) < 0.8, f"{name} flip turned {total:.2f} rad"
    assert abs(roll) < 0.05 and abs(pitch) < 0.05 and not f.busy, f"{name} flip did not end level: roll {roll:.2f} pitch {pitch:.2f}"
    assert zmin > 0.5 and abs(f.pos[2] - 1.0) < 0.1, f"{name} flip lost height: min z {zmin:.2f}, end {f.pos[2]:.2f}"
    assert np.linalg.norm(f.pos[:2]) < 1.5 and np.linalg.norm(f.data.qvel[:3]) < 0.1, f"{name} flip drifted {f.pos}"

g = Drone(landed=True)  # not while grounded, not too low, not twice at once
g.flip(1, 1); g.spin()
assert not g.busy, "flip/spin must be ignored while landed"
g.takeoff(); g.advance((0, 0, 0, 0), 5)
low = Drone(hover_height=0.4); low.advance((0, 0, 0, 0), 4); low.flip(1, 1)
assert not low.busy, "flip needs FLIP_MIN_Z of height"
g.flip(1, 1); first = list(g.maneuver); g.flip(0, 1); g.spin()
assert g.maneuver == first and g.spin_left == 0, "a second maneuver must not start mid-flip"
print("ok spin and flips")

for name, axis, sign in (("front", 1, 1), ("left", 0, -1)):  # flipping out of 1.5 m/s flight brakes to level first
    m = Drone(); m.advance((0, 0, 0, 0), 3); m.advance((1.5, 0, 0, 0), 1.0)
    m.flip(axis, sign)
    zmin = 9.0
    for _ in range(int(7 / 0.016)):
        m.advance((0, 0, 0, 0), 0.016)
        zmin = min(zmin, m.pos[2])
    roll, pitch, _ = euler(m.data.qpos[3:7])
    assert not m.busy and abs(roll) < 0.05 and abs(pitch) < 0.05 and zmin > 0.4 and abs(m.pos[2] - 1.0) < 0.1, \
        f"{name} flip from speed: zmin {zmin:.2f} z {m.pos[2]:.2f} roll {roll:.2f} pitch {pitch:.2f} busy {m.busy}"
    assert np.linalg.norm(m.data.qvel[:3]) < 0.1, f"{name} flip from speed did not settle: {m.data.qvel[:3]}"
print("ok flips from speed")

# ---- course worlds: buildings, start, ceiling, touching/vel/tilt
import mujoco
from drone import scene_xml

p = Drone()
assert p.model.ngeom == 1 + 4 + 8 and all(mujoco.mj_name2id(p.model, mujoco.mjtObj.mjOBJ_GEOM, f"bld{i}") >= 0 for i in range(4)), "default scene changed"
assert not p.touching()

wall = {"buildings": [[3, 0, 2, 2, 4]]}
w = Drone(course=wall); w.advance((0, 0, 0, 0), 4)
assert not w.touching() and w.tilt < 0.05 and np.linalg.norm(w.vel) < 0.1, f"hover tilt {w.tilt:.3f}"
assert np.allclose(w.vel, w.data.qvel[:3])
w.advance((1, 0, 0, 0), 0.3)
assert w.tilt > 0.1, f"tilt while accelerating {w.tilt:.3f}"
hit = False
for _ in range(int(6 / 0.016)):
    w.advance((1, 0, 0, 0), 0.016)
    hit = hit or w.touching()
    assert w.pos[0] < 2.2, f"inside the building x={w.pos[0]:.2f}"
assert hit, "flying into the building never reported touching()"

f = Drone(landed=True, course=wall); f.takeoff()  # floor contact must not count
for secs, cmd in ((3, (0, 0, 0, 0)), (1, (0, 0, -1, 0))):
    for _ in range(int(secs / 0.016)):
        f.advance(cmd, 0.016)
        assert not f.touching(), "floor counted as touching"
f.land()
for _ in range(int(5 / 0.016)):
    f.advance((0, 0, 0, 0), 0.016)
    assert not f.touching(), "floor counted as touching while landing"
assert f.pos[2] < 0.1

s = Drone(course={"buildings": [[3, 3, 2, 2, 4]]}); s.advance((0, 0, 0, 0), 3)
for _ in range(int(5 / 0.016)):
    s.advance((1, 0, 0, 0), 0.016)
    assert not s.touching(), "building off the flight line was touched"
assert s.pos[0] > 4, f"did not fly past {s.pos}"

st = Drone(course={"buildings": [[10, 10, 2, 2, 4]], "start": [-5, 2]})
assert np.allclose(st.pos[:2], [-5, 2]); st.advance((0, 0, 0, 0), 3)
assert np.linalg.norm(st.pos[:2] - [-5, 2]) < 0.2 and abs(st.pos[2] - 1) < 0.1, f"start {st.pos}"
st.reset(); assert np.allclose(st.pos[:2], [-5, 2])

c = Drone(course={"buildings": [[10, 10, 2, 2, 4]], "ceiling": 2.0})
top = 0.0
for _ in range(int(5 / 0.016)):
    c.advance((0, 0, 1, 0), 0.016)
    top = max(top, c.pos[2])
assert 1.8 < top < 2.2, f"ceiling 2.0 (small overshoot from climb speed ok), reached {top:.2f}"

big = {"buildings": [[(i % 8) * 20 - 70, (i // 8) * 20 - 40, 3, 3, 5 + i % 7] for i in range(40)]}
m = mujoco.MjModel.from_xml_string(scene_xml(big))
assert m.ngeom == 1 + 40 + 8 and m.geom_size[0][0] >= 1.5 * 71.5 + 10 - 1e-6, f"big course: {m.ngeom} geoms, plane {m.geom_size[0]}"
Drone(course=big).advance((0, 0, 0, 0), 1)
print("ok courses")
