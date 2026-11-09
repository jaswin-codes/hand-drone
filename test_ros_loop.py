"""Windows half of the ROS2 end-to-end test (driven by test_ros.sh in WSL), no webcam needed:
    python test_ros_loop.py <wsl-ip> external|hand
external: some other node publishes /cmd_vel x=1.0; the sim must fly forward on it.
hand: this script plays a grabbed right-hand stick (left, 0.5 m/s) then releases; the command must go
      Windows -> /cmd_vel -> Windows and move the drone left, then stop on release."""
import sys
import time

import numpy as np

from drone import Drone
from rosio import RosLink

DT = 4 * 0.004
host, mode = sys.argv[1], sys.argv[2]
drone, link = Drone(), RosLink(host)
t0, speed_after_release = time.perf_counter(), None
while (t := time.perf_counter() - t0) < 7:
    grabbed = mode == "hand" and 1 <= t < 4
    hand = np.array([0, 0.5, 0, 0]) if grabbed else np.zeros(4)
    drone.advance(link.exchange(hand, grabbed, drone.data), DT)
    time.sleep(max(0, t0 + (int(t / DT) + 1) * DT - time.perf_counter()))
x, y, _ = drone.pos
speed = np.linalg.norm(drone.data.qvel[:2])
assert link.alive, "bridge never answered"
if mode == "external":
    assert x > 1.5 and abs(y) < 0.5, f"did not fly on /cmd_vel: {drone.pos}"
else:
    assert y > 0.8 and abs(x) < 0.5, f"hand command did not round-trip through ROS: {drone.pos}"
    assert speed < 0.2, f"did not stop after release: speed {speed:.2f}"
print("ok", mode, drone.pos.round(2))
