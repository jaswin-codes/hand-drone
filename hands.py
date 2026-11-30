"""Webcam hands -> drone commands, like two RC sticks you grab with a pinch.

The (mirrored) camera image is split in two halves:
  left-half hand : up/down = climb/descend, left/right = yaw
  right-half hand: up/down = forward/back,  left/right = strafe
Show an open hand to grab a stick (--pinch: pinch thumb and index instead). Its neutral is where you grabbed,
so rest your hand anywhere; close it to a fist (or lower it out of view) to let go = stick centred. Open palm held 1.5 s while landed = take off;
thumbs-down held 0.8 s while flying = land.
"""
import math
import os
import threading
import time
import urllib.request
from collections import namedtuple

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "hand_landmarker.task")
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
MAX_SPEED, MAX_CLIMB, MAX_YAW = 2.0, 1.0, 2.5
DEADZONE = 0.15
GRAB_RANGE = 1.0  # hand travel, in palm sizes, for a full stick (palm-relative, so a far-away small hand still works)
MAX_RANGE = 0.2  # ...but never more than this fraction of the image: a hand close to the camera has a huge palm and would run out of frame
PINCH_ON, PINCH_OFF = 0.3, 0.5  # thumb-index gap / palm size; hysteresis stops flicker at the threshold
TAKEOFF_HOLD, LAND_HOLD, TRICK_HOLD = 1.5, 0.8, 0.5  # seconds a gesture must be held
TILT_RANGE = 0.6  # wrist roll / pitch (rad, ~35 deg) for a full stick in --tilt mode
PITCH_SIGN = 1  # flip to -1 if tipping the fingers toward the camera moves the stick the wrong way
RELEASE_DELAY = 0.25  # s a grab survives a fist, a lost hand or a flickering finger count before letting go
STALE = 0.5  # seconds without a camera frame before the sticks are forced to centre
FINGERS = ((8, 6), (12, 10), (16, 14), (20, 18))  # (tip, middle joint)


def stick(v, deadzone=DEADZONE):
    """Apply deadzone to v in [-1, 1], rescaling so the output still reaches +-1."""
    v = max(-1.0, min(1.0, v))
    return 0.0 if abs(v) < deadzone else math.copysign((abs(v) - deadzone) / (1 - deadzone), v)


def _p(lm, i):
    return np.array([lm[i].x, lm[i].y])


def palm_size(lm):
    return max(np.linalg.norm(_p(lm, 9) - _p(lm, 0)), 1e-6)


def roll(lm):
    """On-screen rotation of the hand (rad, clockwise positive): angle of the knuckle line index -> pinky."""
    return math.atan2(lm[17].y - lm[5].y, lm[17].x - lm[5].x)


def pitch(w):
    """Hand pitch (rad) from MediaPipe's metric world landmarks: wrist -> middle knuckle tipping toward the camera is positive.
    World z is smaller nearer the camera; it is estimated, so it is noisy (the one-euro filter smooths it)."""
    return PITCH_SIGN * math.atan2(-(w[9].z - w[0].z), -(w[9].y - w[0].y))


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def pinch_ratio(lm):
    return np.linalg.norm(_p(lm, 4) - _p(lm, 8)) / palm_size(lm)


def fingers_out(lm):
    """(index, middle, ring, pinky) flags: tip farther from the wrist than its middle joint."""
    wrist = _p(lm, 0)
    return tuple(bool(np.linalg.norm(_p(lm, t) - wrist) > np.linalg.norm(_p(lm, p) - wrist)) for t, p in FINGERS)


def extended(lm):
    """Number of fingers (0-4, thumb ignored) that are out."""
    return sum(fingers_out(lm))


def gesture(lm):
    """'pinch' | 'thumbs_up' | 'thumbs_down' | 'point' | 'palm' | 'fist' | 'other' for one hand's 21 landmarks."""
    wrist, ext = _p(lm, 0), extended(lm)
    s = palm_size(lm)
    if pinch_ratio(lm) < PINCH_ON:
        return "pinch"
    if fingers_out(lm) == (True, False, False, False):
        return "point"
    if ext <= 1:  # fingers curled
        if lm[4].y - lm[2].y > 0.6 * s and lm[4].y > lm[0].y:
            return "thumbs_down"
        return "thumbs_up" if lm[2].y - lm[4].y > 0.6 * s and lm[4].y < lm[0].y else "fist"
    thumb_out = np.linalg.norm(_p(lm, 4) - wrist) > np.linalg.norm(_p(lm, 3) - wrist)
    return "palm" if ext == 4 and thumb_out else "other"


class OneEuro:
    """Low-pass that smooths jitter when the hand is still and keeps up when it moves fast."""

    def __init__(self, min_cutoff=0.8, beta=0.5, d_cutoff=1.0):
        self.min_cutoff, self.beta, self.d_cutoff, self.x = min_cutoff, beta, d_cutoff, None

    @staticmethod
    def _alpha(cutoff, dt):
        return 1 / (1 + 1 / (2 * math.pi * cutoff) / dt)

    def __call__(self, x, t):
        if self.x is None:
            self.x, self.dx, self.t = x, 0.0, t
            return x
        dt = max(t - self.t, 1e-3)
        self.dx += self._alpha(self.d_cutoff, dt) * ((x - self.x) / dt - self.dx)
        self.x += self._alpha(self.min_cutoff + self.beta * abs(self.dx), dt) * (x - self.x)
        self.t = t
        return self.x


class Sticks:
    """Clutch + relative sticks. update() -> (cmd, info); info[side] = (x, y, grabbed, anchor).
    clutch="palm": an open hand (3+ fingers out) grabs, a fist (0-1 fingers) lets go, 2 keeps the current state.
    clutch="pinch": thumb-index pinch grabs.
    tilt=True: both axes come from the hand's tilt instead of its position: wrist roll for left/right,
    pitch (fingers toward/away from the camera) for up/down. Without world landmarks, up/down falls back to position."""

    def __init__(self, tilt=False, clutch="palm"):
        self.tilt, self.clutch = tilt, clutch
        self.dbg = {}  # side -> (roll, pitch) change since the grab, in degrees (--tilt readout for live tuning)
        self.fingers = {}  # side -> fingers out this frame (palm clutch; shown on screen so flicker is visible)
        self.grab = {}  # side (False=left, True=right) -> (anchor x, anchor y, palm size, filter u, filter v, anchor roll, anchor pitch)
        self.off = {}  # side -> time its grab condition first failed (grace period before letting go)
        self.last = {}  # side -> that stick's last command, held through the grace period
        self.sides = {}  # hand index -> side, from the latest update

    def _assign(self, hands):
        """hand index -> side. A hand that holds a stick keeps it even if it drifts over the centre line."""
        sides, used = {}, set()
        near = sorted((math.hypot(lm[9].x - self.grab[s][0], lm[9].y - self.grab[s][1]), i, s)
                      for i, lm in enumerate(hands) for s in self.grab)
        for d, i, s in near:
            if d < 0.45 and i not in sides and s not in used:
                sides[i], used = s, used | {s}
        for i, lm in enumerate(hands):
            s = lm[9].x >= 0.5
            if i not in sides and s not in used:  # one hand per half
                sides[i], used = s, used | {s}
        return sides

    def _grace(self, side, t):
        """True while a grab may bridge a brief dropout (flickering finger count, a missed frame)."""
        return t - self.off.setdefault(side, t) < RELEASE_DELAY

    def _release(self, side):
        for d in (self.grab, self.off, self.last, self.dbg, self.fingers):
            d.pop(side, None)

    def update(self, t, hands, worlds=None):
        cmd, info, active = np.zeros(4), {}, set()
        self.sides = self._assign(hands)
        for i, side in self.sides.items():
            lm, w = hands[i], (worlds[i] if worlds else None)
            x, y = lm[9].x, lm[9].y  # middle-finger knuckle ~ palm centre
            active.add(side)
            held = side in self.grab
            if self.clutch == "pinch":
                r = pinch_ratio(lm)
                on = r < PINCH_ON or (held and r < PINCH_OFF)
            else:
                n = self.fingers[side] = extended(lm)
                on = n >= 3 or (held and n >= 2)
            if on:
                self.off.pop(side, None)
                if side not in self.grab:
                    self.grab[side] = (x, y, palm_size(lm), OneEuro(), OneEuro(), roll(lm), pitch(w) if w else None)
                ax, ay, s, fu, fv, r0, p0 = self.grab[side]
                if self.tilt and w and p0 is None:  # world data appeared mid-grab: anchor now so the stick doesn't jump
                    p0 = pitch(w)
                    self.grab[side] = (ax, ay, s, fu, fv, r0, p0)
                rng = min(GRAB_RANGE * s, MAX_RANGE)
                dx = _wrap(roll(lm) - r0) / TILT_RANGE if self.tilt else (x - ax) / rng
                dy = _wrap(pitch(w) - p0) / TILT_RANGE if self.tilt and w else (ay - y) / rng
                u, v = fu(dx, t), fv(dy, t)
                self.dbg[side] = (math.degrees(dx * TILT_RANGE), math.degrees(dy * TILT_RANGE)) if self.tilt and w else None
                c = np.zeros(4)
                if side:
                    c[0], c[1] = MAX_SPEED * stick(v), -MAX_SPEED * stick(u)
                else:
                    c[2], c[3] = MAX_CLIMB * stick(v), -MAX_YAW * stick(u)
                self.last[side] = c
                cmd += c
                info[side] = (x, y, True, (ax, ay))
            elif held and self._grace(side, t):
                cmd += self.last[side]
                info[side] = (x, y, True, self.grab[side][:2])
            else:
                self._release(side)
                info[side] = (x, y, False, None)
        for side in set(self.grab) - active:  # hand lost: ride out a short dropout, then let go
            if self._grace(side, t):
                cmd += self.last[side]
            else:
                self._release(side)
        return cmd, info


def trick(lm):
    """Trick named by a free hand's shape, or None: thumbs-up = spin (left-half hand anticlockwise, right-half
    clockwise); pointing = flip toward where the finger points (up front, down back, left/right roll)."""
    g = gesture(lm)
    if g == "thumbs_up":
        return "spin_left" if lm[9].x < 0.5 else "spin_right"
    if g == "point":
        dx, dy = lm[8].x - lm[0].x, lm[8].y - lm[0].y
        if abs(dy) >= 1.5 * abs(dx):  # diagonals are ambiguous: no trick
            return "flip_front" if dy < 0 else "flip_back"
        if abs(dx) >= 1.5 * abs(dy):
            return "roll_left" if dx < 0 else "roll_right"
    return None


TRICKS = ("spin_left", "spin_right", "flip_front", "flip_back", "roll_left", "roll_right")


class Events:
    """'takeoff' (open palm) / 'land' (thumbs-down) / a trick, once the gesture has been held long enough.
    Tricks only come from `free` hands (not steering) and fire once per gesture: drop it and repeat to fire again."""

    def __init__(self):
        self.want, self.since, self.done = None, 0.0, False

    def hold(self):
        return {"takeoff": TAKEOFF_HOLD, "land": LAND_HOLD}.get(self.want, TRICK_HOLD)

    def update(self, t, hands, flying, free=None):
        seen = {gesture(lm) for lm in hands}
        want = "takeoff" if not flying and "palm" in seen else "land" if flying and "thumbs_down" in seen else None
        if want is None and flying:
            want = next((k for k in map(trick, hands if free is None else free) if k), None)
        if want != self.want:
            self.want, self.since, self.done = want, t, False
            return None
        if want and not self.done and t - self.since >= self.hold():
            self.since, self.done = t, want in TRICKS  # takeoff/land re-arm (idempotent); tricks wait for a new gesture
            return want
        return None


Reading = namedtuple("Reading", "seq stamp cmd engaged event frame")


class HandPilot:
    """Runs camera + hand detection on its own thread so the simulation never waits for the webcam."""

    def __init__(self, cap, tilt=False, clutch="palm"):
        if not os.path.exists(MODEL):
            print("downloading hand model (7.5 MB)...")
            os.makedirs(os.path.dirname(MODEL), exist_ok=True)
            urllib.request.urlretrieve(MODEL_URL, MODEL)
        self.landmarker = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=MODEL),
            running_mode=vision.RunningMode.VIDEO, num_hands=2))
        self.cap, self.sticks, self.events = cap, Sticks(tilt, clutch), Events()
        self.flying, self.error = False, None  # main thread sets flying; the worker records any crash in error
        self.reading = Reading(0, 0.0, np.zeros(4), False, None, None)
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def close(self):
        """Stop the worker before exit: MediaPipe aborts the process if torn down mid-detect."""
        self.stop.set()
        self.thread.join(2)
        if not self.thread.is_alive():  # a worker stuck in a stalled cap.read() may still call detect later
            self.landmarker.close()

    def latest(self):
        """Newest reading; sticks forced to centre if the camera has stalled."""
        r = self.reading
        if self.error:
            raise RuntimeError("hand tracking thread crashed") from self.error
        return r if time.perf_counter() - r.stamp < STALE else r._replace(cmd=np.zeros(4), engaged=False, event=None)

    def _hint(self, t):
        e = self.events
        if e.want and not e.done:  # tricks, and takeoff/land so a new player sees the hold is working
            return "%s %d%%" % (e.want.replace("_", " ").upper(), round(min(100, 100 * (t - e.since) / e.hold())))

    def detect(self, frame, ts_ms):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = self.landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts_ms)
        return res.hand_landmarks, res.hand_world_landmarks

    def _run(self):
        t0 = time.perf_counter()
        try:
            while not self.stop.is_set():
                ok, frame = self.cap.read()
                if not ok:
                    time.sleep(0.01)
                    continue
                frame, t = cv2.flip(frame, 1), time.perf_counter()  # mirror so it feels like a mirror
                hands, worlds = self.detect(frame, int((t - t0) * 1000))
                cmd, info = self.sticks.update(t, hands, worlds)
                free = [lm for i, lm in enumerate(hands) if self.sticks.sides.get(i) not in self.sticks.grab]
                event = self.events.update(t, hands, self.flying, free)
                self.reading = Reading(self.reading.seq + 1, t, cmd, bool(self.sticks.grab), event, draw(frame, cmd, info, self.sticks.dbg, self.sticks.fingers, self._hint(t)))
        except Exception as e:  # surfaced by latest() instead of silently freezing the sticks
            self.error = e


def draw(frame, cmd, info, dbg=None, fingers=None, hint=None):
    h, w = frame.shape[:2]
    if hint:  # a gesture is being held: show it charging (mid-frame, clear of main.py's status and HUD lines)
        cv2.putText(frame, hint, (w // 2 - 90, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)
    for right, label in ((False, "ALT / YAW"), (True, "FWD / STRAFE")):
        cv2.rectangle(frame, (int(w * 0.5 * right), 0), (int(w * (0.5 + 0.5 * right)) - 1, h - 1), (90, 90, 90), 1)
        cv2.putText(frame, label, (int(w * (0.75 if right else 0.25)) - 60, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        if right in info:
            x, y, grabbed, anchor = info[right]
            p = (int(x * w), int(y * h))
            if grabbed:
                a = (int(anchor[0] * w), int(anchor[1] * h))
                cv2.drawMarker(frame, a, (200, 200, 200), cv2.MARKER_CROSS, 20, 1)
                cv2.line(frame, a, p, (0, 255, 0), 2)
            if fingers and right in fingers:  # open-hand clutch: grabs at 3+, lets go at 0-1; watch it for flicker
                cv2.putText(frame, "fingers %d" % fingers[right], (p[0] - 40, p[1] + 36), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
            if dbg and dbg.get(right):  # --tilt: show the measured tilt so signs and range can be checked live
                cv2.putText(frame, "roll %+.0f  pitch %+.0f deg" % dbg[right], (p[0] - 70, p[1] - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            cv2.circle(frame, p, 14, (0, 255, 0) if grabbed else (0, 200, 255), -1 if grabbed else 2)
    cv2.putText(frame, "fwd %.1f  left %.1f  up %.1f  yaw %.1f" % tuple(cmd), (10, h - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
    return frame
