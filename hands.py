"""Webcam hands -> drone commands, like two RC sticks.

The (mirrored) camera image is split in two halves:
  left-half hand : up/down = climb/descend, left/right = yaw
  right-half hand: up/down = forward/back,  left/right = strafe
Move a hand from its half's centre to push the stick. Closed fist or no hand = stick centred.
"""
import os
import urllib.request

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "hand_landmarker.task")
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
DEADZONE = 0.2
MAX_SPEED, MAX_CLIMB, MAX_YAW = 2.0, 1.0, 1.5
V_RANGE = 0.35  # hand this far above/below image centre (fraction of image height) = full stick


def stick(v, deadzone=DEADZONE):
    """Apply deadzone to v in [-1, 1], rescaling so the output still reaches +-1."""
    v = max(-1.0, min(1.0, v))
    return 0.0 if abs(v) < deadzone else np.sign(v) * (abs(v) - deadzone) / (1 - deadzone)


def is_fist(lm):
    """True if at least 3 fingertips are closer to the wrist than their middle joint."""
    w = np.array([lm[0].x, lm[0].y])
    closed = sum(np.linalg.norm([lm[t].x, lm[t].y] - w) < np.linalg.norm([lm[p].x, lm[p].y] - w)
                 for t, p in ((8, 6), (12, 10), (16, 14), (20, 18)))
    return closed >= 3


def hands_to_cmd(hands):
    """hands: list of landmark lists (normalised image coords, mirrored view).
    Returns (vx, vy, vz, yaw_rate) and the stick positions drawn on screen."""
    cmd = np.zeros(4)
    sticks = {}
    for lm in hands:
        x, y = lm[9].x, lm[9].y  # middle-finger knuckle ~ palm centre
        right = x >= 0.5
        if right in sticks:
            continue  # one hand per half
        u = (x - (0.75 if right else 0.25)) / 0.25
        v = (0.5 - y) / V_RANGE
        fist = is_fist(lm)
        sticks[right] = (x, y, fist)
        if fist:
            continue
        if right:
            cmd[0], cmd[1] = MAX_SPEED * stick(v), -MAX_SPEED * stick(u)
        else:
            cmd[2], cmd[3] = MAX_CLIMB * stick(v), -MAX_YAW * stick(u)
    return cmd, sticks


class HandPilot:
    def __init__(self):
        if not os.path.exists(MODEL):
            print("downloading hand model (7.5 MB)...")
            os.makedirs(os.path.dirname(MODEL), exist_ok=True)
            urllib.request.urlretrieve(MODEL_URL, MODEL)
        self.landmarker = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=MODEL),
            running_mode=vision.RunningMode.VIDEO, num_hands=2))

    def process(self, frame, ts_ms):
        """frame: mirrored BGR image. Returns (cmd, annotated frame)."""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = self.landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts_ms)
        cmd, sticks = hands_to_cmd(res.hand_landmarks)
        return cmd, draw(frame, cmd, sticks)


def draw(frame, cmd, sticks):
    h, w = frame.shape[:2]
    for right, label in ((False, "ALT / YAW"), (True, "FWD / STRAFE")):
        cx, cy = int(w * (0.75 if right else 0.25)), h // 2
        cv2.rectangle(frame, (int(w * 0.5 * right), 0), (int(w * (0.5 + 0.5 * right)) - 1, h - 1), (90, 90, 90), 1)
        cv2.ellipse(frame, (cx, cy), (int(DEADZONE * w * 0.25), int(DEADZONE * V_RANGE * h)), 0, 0, 360, (200, 200, 200), 1)
        cv2.drawMarker(frame, (cx, cy), (200, 200, 200), cv2.MARKER_CROSS, 20, 1)
        cv2.putText(frame, label, (cx - 60, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        if right in sticks:
            x, y, fist = sticks[right]
            cv2.circle(frame, (int(x * w), int(y * h)), 14, (0, 0, 255) if fist else (0, 255, 0), -1)
    cv2.putText(frame, "fwd %.1f  left %.1f  up %.1f  yaw %.1f" % tuple(cmd), (10, h - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
    return frame
