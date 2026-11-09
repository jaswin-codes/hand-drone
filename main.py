"""Fly the simulated drone with your hands: python main.py  (q in the camera window quits, r resets)
Pinch to grab a stick; open palm to take off, thumbs-down to land (see hands.py).
Camera and hand tracking run on their own thread; physics and viewer run at a fixed rate.
--ros: the sim flies on /cmd_vel from the ROS2 bridge (ros2_bridge.py in WSL) instead of straight from the hands."""
import subprocess
import sys
import time

import cv2
import mujoco.viewer
import numpy as np

from drone import Drone
from hands import HandPilot
from rosio import RosLink

DT = 4 * 0.004  # four physics steps per frame, ~62 Hz

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
assert cap.isOpened(), "cannot open webcam 0"
pilot, drone = HandPilot(cap), Drone(landed=True)
seen, blank = 0, np.zeros((480, 640, 3), np.uint8)
# WSL2 does not forward UDP from Windows localhost, so target WSL's own (per-boot) IP
ros = RosLink(subprocess.check_output(["wsl", "hostname", "-I"], text=True).split()[0]) if "--ros" in sys.argv else None

with mujoco.viewer.launch_passive(drone.model, drone.data) as viewer:
    viewer.cam.type, viewer.cam.trackbodyid = mujoco.mjtCamera.mjCAMERA_TRACKING, drone.body
    viewer.cam.distance, viewer.cam.elevation = 2.5, -20
    next_t = time.perf_counter()
    while viewer.is_running():
        r = pilot.latest()
        if r.seq != seen and r.event:  # act on each camera frame's event once
            drone.takeoff() if r.event == "takeoff" else drone.land()
        seen = r.seq
        pilot.flying = drone.flying
        cmd = ros.exchange(r.cmd, r.engaged, drone.data) if ros else r.cmd
        with viewer.lock():
            drone.advance(cmd, DT)
        viewer.cam.azimuth = np.degrees(drone.yaw)  # chase camera follows heading
        viewer.sync()
        frame = blank if r.frame is None else r.frame.copy()
        cv2.putText(frame, "FLYING" if drone.flying else "LANDED: hold open palm to take off", (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0) if drone.flying else (0, 200, 255), 2)
        if ros:
            cv2.putText(frame, "ROS bridge: " + ("connected" if ros.alive else "WAITING (is ros2_bridge.py running?)"),
                        (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0) if ros.alive else (0, 0, 255), 2)
        cv2.imshow("hands", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("r"):
            with viewer.lock():
                drone.reset()
        next_t += DT
        time.sleep(max(0.0, next_t - time.perf_counter()))
        next_t = max(next_t, time.perf_counter() - 0.1)  # don't spiral if a frame ran long
cap.release()
cv2.destroyAllWindows()
