"""Fly the simulated drone with your hands: python main.py  (q in the camera window quits, r resets)"""
import time

import cv2
import mujoco.viewer
import numpy as np

from drone import Drone
from hands import HandPilot

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
assert cap.isOpened(), "cannot open webcam 0"
pilot, drone = HandPilot(), Drone()
cmd, t0 = np.zeros(4), time.perf_counter()

with mujoco.viewer.launch_passive(drone.model, drone.data) as viewer:
    viewer.cam.type, viewer.cam.trackbodyid = mujoco.mjtCamera.mjCAMERA_TRACKING, drone.body
    viewer.cam.distance, viewer.cam.elevation = 2.5, -20
    while viewer.is_running():
        ok, frame = cap.read()
        if not ok:
            break
        now = time.perf_counter()
        dt, t0 = min(now - t0, 0.1), now
        target, frame = pilot.process(cv2.flip(frame, 1), int(now * 1000))
        cmd += 0.3 * (target - cmd)  # smooth jittery hand tracking
        with viewer.lock():
            drone.advance(cmd, dt)
        viewer.cam.azimuth = np.degrees(drone.yaw)  # chase camera follows heading
        viewer.sync()
        cv2.imshow("hands", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("r"):
            with viewer.lock():
                drone.reset()
cap.release()
cv2.destroyAllWindows()
