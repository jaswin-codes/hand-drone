"""Fly the simulated drone with your hands: python main.py  (q in the camera window quits, r resets)
Tricks: with a hand that isn't steering, thumbs-up = spin, point up/down/left/right = front/back/left/right flip; or keys t/y spin, f/b flip, a/d roll in the camera window.
Open hand to grab a stick (--pinch: pinch instead), fist to let go; hold an open palm to take off, thumbs-down to land (see hands.py).
Camera and hand tracking run on their own thread; physics and viewer run at a fixed rate.
--pinch: grab with a thumb-index pinch instead of an open hand.
--tilt: control by hand tilt (wrist roll + finger pitch) instead of hand position.
--game: race through gates against the clock and your ghost (game.py).
--ros: the sim flies on /cmd_vel from the ROS2 bridge (ros2_bridge.py in WSL) instead of straight from the hands."""
import subprocess
import sys
import time

import cv2
import mujoco.viewer
import numpy as np

import game
from drone import Drone
from hands import HandPilot
from rosio import RosLink

DT = 4 * 0.004  # four physics steps per frame, ~62 Hz
FLIPS = {ord("f"): (1, 1), ord("b"): (1, -1), ord("a"): (0, -1), ord("d"): (0, 1)}  # key -> (axis, sign): front, back, roll left, roll right

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
assert cap.isOpened(), "cannot open webcam 0"
pilot, drone = HandPilot(cap, tilt="--tilt" in sys.argv, clutch="pinch" if "--pinch" in sys.argv else "palm"), Drone(landed=True)
EVENTS = {"takeoff": drone.takeoff, "land": drone.land, "spin_left": lambda: drone.spin(1), "spin_right": lambda: drone.spin(-1),
          "flip_front": lambda: drone.flip(1, 1), "flip_back": lambda: drone.flip(1, -1),
          "roll_left": lambda: drone.flip(0, -1), "roll_right": lambda: drone.flip(0, 1)}
seen, blank = 0, np.zeros((480, 640, 3), np.uint8)
race = game.Race(DT) if "--game" in sys.argv else None
# WSL2 does not forward UDP from Windows localhost, so target WSL's own (per-boot) IP
ros = RosLink(subprocess.check_output(["wsl", "hostname", "-I"], text=True).split()[0]) if "--ros" in sys.argv else None

with mujoco.viewer.launch_passive(drone.model, drone.data) as viewer:
    viewer.cam.type, viewer.cam.trackbodyid = mujoco.mjtCamera.mjCAMERA_TRACKING, drone.body
    viewer.cam.distance, viewer.cam.elevation = 2.5, -20
    next_t = time.perf_counter()
    while viewer.is_running():
        r = pilot.latest()
        if r.seq != seen and r.event:  # act on each camera frame's event once
            EVENTS[r.event]()
        seen = r.seq
        pilot.flying = drone.flying
        cmd = ros.exchange(r.cmd, r.engaged, drone.data) if ros else r.cmd
        prev = drone.pos.copy()
        with viewer.lock():
            drone.advance(cmd, DT)
            if race:
                race.update(prev, drone.pos)
                game.draw(viewer.user_scn, race)
        viewer.cam.azimuth = np.degrees(drone.yaw)  # chase camera follows heading
        viewer.sync()
        frame = blank if r.frame is None else r.frame.copy()
        cv2.putText(frame, "FLYING" if drone.flying else "LANDED: hold open palm to take off", (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0) if drone.flying else (0, 200, 255), 2)
        if ros:
            cv2.putText(frame, "ROS bridge: " + ("connected" if ros.alive else "WAITING (is ros2_bridge.py running?)"),
                        (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0) if ros.alive else (0, 0, 255), 2)
        for i, line in enumerate(race.hud() if race else ()):
            cv2.putText(frame, line, (10, 115 + 28 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, "keys: t/y spin 360  f/b flip  a/d roll flip  r reset  q quit", (10, frame.shape[0] - 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
        cv2.imshow("hands", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key in FLIPS:
            with viewer.lock():
                drone.flip(*FLIPS[key])
        if key in (ord("t"), ord("y")):  # t = spin anticlockwise, y = clockwise
            with viewer.lock():
                drone.spin(1 if key == ord("t") else -1)
        if key == ord("r"):
            with viewer.lock():
                drone.reset()
            if race:
                race.reset()
        next_t += DT
        time.sleep(max(0.0, next_t - time.perf_counter()))
        next_t = max(next_t, time.perf_counter() - 0.1)  # don't spiral if a frame ran long
cap.release()
cv2.destroyAllWindows()
