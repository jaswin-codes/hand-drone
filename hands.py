"""Webcam hands -> drone commands, like two RC sticks you grab with a pinch.

The (mirrored) camera image is split in two halves:
  left-half hand : up/down = climb/descend, left/right = yaw
  right-half hand: up/down = forward/back,  left/right = strafe
Pinch thumb and index to grab a stick. Its neutral is where you pinched, so rest your hand anywhere;
release (or lose the hand) = stick centred. Open palm held 1.5 s while landed = take off;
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
MAX_SPEED, MAX_CLIMB, MAX_YAW = 2.0, 1.0, 1.5
DEADZONE = 0.15
GRAB_RANGE = 1.5  # hand travel, in palm sizes, for a full stick (palm-relative, so distance to camera doesn't matter)
PINCH_ON, PINCH_OFF = 0.3, 0.5  # thumb-index gap / palm size; hysteresis stops flicker at the threshold
TAKEOFF_HOLD, LAND_HOLD = 1.5, 0.8  # seconds a gesture must be held
TILT_RANGE = 0.6  # wrist roll (rad, ~35 deg) for a full stick in --tilt mode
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


def pinch_ratio(lm):
    return np.linalg.norm(_p(lm, 4) - _p(lm, 8)) / palm_size(lm)


def gesture(lm):
    """'pinch' | 'thumbs_down' | 'palm' | 'fist' | 'other' for one hand's 21 landmarks."""
    wrist = _p(lm, 0)
    ext = sum(np.linalg.norm(_p(lm, t) - wrist) > np.linalg.norm(_p(lm, p) - wrist) for t, p in FINGERS)
    s = palm_size(lm)
    if pinch_ratio(lm) < PINCH_ON:
        return "pinch"
    if ext <= 1:  # fingers curled
        return "thumbs_down" if lm[4].y - lm[2].y > 0.6 * s and lm[4].y > lm[0].y else "fist"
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
    """Pinch clutch + relative sticks. update() -> (cmd, info); info[side] = (x, y, grabbed, anchor).
    tilt=True: the left/right axis comes from wrist roll instead of sliding the hand."""

    def __init__(self, tilt=False):
        self.tilt = tilt
        self.grab = {}  # side (False=left, True=right) -> (anchor x, anchor y, palm size, filter u, filter v, anchor roll)

    def update(self, t, hands):
        cmd, info, seen = np.zeros(4), {}, set()
        for lm in hands:
            x, y = lm[9].x, lm[9].y  # middle-finger knuckle ~ palm centre
            side = x >= 0.5
            if side in seen:
                continue  # one hand per half
            seen.add(side)
            r = pinch_ratio(lm)
            if r < PINCH_ON or (side in self.grab and r < PINCH_OFF):
                if side not in self.grab:
                    self.grab[side] = (x, y, palm_size(lm), OneEuro(), OneEuro(), roll(lm))
                ax, ay, s, fu, fv, r0 = self.grab[side]
                dx = ((roll(lm) - r0 + math.pi) % (2 * math.pi) - math.pi) / TILT_RANGE if self.tilt else (x - ax) / (GRAB_RANGE * s)
                u, v = fu(dx, t), fv((ay - y) / (GRAB_RANGE * s), t)
                if side:
                    cmd[0], cmd[1] = MAX_SPEED * stick(v), -MAX_SPEED * stick(u)
                else:
                    cmd[2], cmd[3] = MAX_CLIMB * stick(v), -MAX_YAW * stick(u)
                info[side] = (x, y, True, (ax, ay))
            else:
                self.grab.pop(side, None)
                info[side] = (x, y, False, None)
        for side in set(self.grab) - seen:  # hand lost = released
            del self.grab[side]
        return cmd, info


class Events:
    """'takeoff' (open palm) / 'land' (thumbs-down) once the gesture has been held long enough."""

    def __init__(self):
        self.want, self.since = None, 0.0

    def update(self, t, hands, flying):
        seen = {gesture(lm) for lm in hands}
        want = "takeoff" if not flying and "palm" in seen else "land" if flying and "thumbs_down" in seen else None
        if want != self.want:
            self.want, self.since = want, t
            return None
        if want and t - self.since >= (TAKEOFF_HOLD if want == "takeoff" else LAND_HOLD):
            self.since = t  # re-arm; both events are idempotent if main hasn't caught up yet
            return want
        return None


Reading = namedtuple("Reading", "seq stamp cmd engaged event frame")


class HandPilot:
    """Runs camera + hand detection on its own thread so the simulation never waits for the webcam."""

    def __init__(self, cap, tilt=False):
        if not os.path.exists(MODEL):
            print("downloading hand model (7.5 MB)...")
            os.makedirs(os.path.dirname(MODEL), exist_ok=True)
            urllib.request.urlretrieve(MODEL_URL, MODEL)
        self.landmarker = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=MODEL),
            running_mode=vision.RunningMode.VIDEO, num_hands=2))
        self.cap, self.sticks, self.events = cap, Sticks(tilt), Events()
        self.flying, self.error = False, None  # main thread sets flying; the worker records any crash in error
        self.reading = Reading(0, 0.0, np.zeros(4), False, None, None)
        threading.Thread(target=self._run, daemon=True).start()

    def latest(self):
        """Newest reading; sticks forced to centre if the camera has stalled."""
        r = self.reading
        if self.error:
            raise RuntimeError("hand tracking thread crashed") from self.error
        return r if time.perf_counter() - r.stamp < STALE else r._replace(cmd=np.zeros(4), engaged=False, event=None)

    def detect(self, frame, ts_ms):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return self.landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts_ms).hand_landmarks

    def _run(self):
        t0 = time.perf_counter()
        try:
            while True:
                ok, frame = self.cap.read()
                if not ok:
                    time.sleep(0.01)
                    continue
                frame, t = cv2.flip(frame, 1), time.perf_counter()  # mirror so it feels like a mirror
                hands = self.detect(frame, int((t - t0) * 1000))
                cmd, info = self.sticks.update(t, hands)
                event = self.events.update(t, hands, self.flying)
                self.reading = Reading(self.reading.seq + 1, t, cmd, bool(self.sticks.grab), event, draw(frame, cmd, info))
        except Exception as e:  # surfaced by latest() instead of silently freezing the sticks
            self.error = e


def draw(frame, cmd, info):
    h, w = frame.shape[:2]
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
            cv2.circle(frame, p, 14, (0, 255, 0) if grabbed else (0, 200, 255), -1 if grabbed else 2)
    cv2.putText(frame, "fwd %.1f  left %.1f  up %.1f  yaw %.1f" % tuple(cmd), (10, h - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
    return frame
