"""Fly the simulated drone with your hands: python main.py  (q in the camera window quits, r resets)
Tricks: with a hand that isn't steering, thumbs-up = spin, point up/down/left/right = front/back/left/right flip; or keys t/y spin, f/b flip, a/d roll in the camera window.
Open hand to grab a stick (--pinch: pinch instead), fist to let go; hold an open palm to take off, thumbs-down to land (see hands.py).
Camera and hand tracking run on their own thread; physics and viewer run at a fixed rate.
--pinch: grab with a thumb-index pinch instead of an open hand.
--tilt: control by hand tilt (wrist roll + finger pitch) instead of hand position.
--game / --course NAME: race through the gates of a course (courses/NAME.json, default classic) against the clock and your ghost (game.py).
--course newyork: delivery mode, pick the food up at the orange pad and hover at the green pad in time (delivery.py).
--shift (with --course newyork): delivery shift, back-to-back orders for 5 minutes, stars and tips add up.
--tutorial: guided first flight (also runs by itself on the very first plain run); k skips it.
--ros: the sim flies on /cmd_vel from the ROS2 bridge (ros2_bridge.py in WSL) instead of straight from the hands."""
import subprocess
import sys
import time

import cv2
import numpy as np

try:
    import mujoco.viewer
except (ImportError, OSError) as e:  # WinError 4551: Windows Smart App Control blocks the unsigned mujoco.dll
    sys.exit("MuJoCo could not load (%s).\nOn Windows 11 this is usually Smart App Control; see 'Windows Smart App Control' in README.md." % (e.__cause__ or e))

import courses
import delivery
import game
import tutorial
from drone import Drone
from hands import HandPilot
from rosio import RosLink

DT = 4 * 0.004  # four physics steps per frame, ~62 Hz
FLIPS = {ord("f"): (1, 1), ord("b"): (1, -1), ord("a"): (0, -1), ord("d"): (0, 1)}  # key -> (axis, sign): front, back, roll left, roll right


def pick_course():
    """Course for --game / --course NAME, or None; exits with a one-line message if it can't be used."""
    if "--tutorial" in sys.argv and ("--course" in sys.argv or "--game" in sys.argv):
        sys.exit("--tutorial flies without a course; drop --game / --course")
    if "--shift" in sys.argv and "--course" not in sys.argv:
        sys.exit("--shift needs a city delivery course, e.g. --course newyork")
    if "--course" not in sys.argv and "--game" not in sys.argv:
        return None
    i, name = sys.argv.index("--course") if "--course" in sys.argv else -1, "classic"
    if i >= 0:
        if i + 1 >= len(sys.argv):
            sys.exit("--course needs a name; available: " + ", ".join(courses.names()))
        name = sys.argv[i + 1]
    try:
        c = courses.load(name)
    except FileNotFoundError:
        sys.exit("no course %r; available: %s" % (name, ", ".join(courses.names())))
    except (ValueError, OSError) as e:
        sys.exit("bad course %r: %s" % (name, e))
    if "--shift" in sys.argv and not ("city" in c and "pads" in c):
        sys.exit("--shift needs a city delivery course (with city and pads), e.g. --course newyork")
    if "pads" in c and not ("par" in c and "limit" in c):
        sys.exit("delivery course %r needs par and limit" % name)
    return c


course = pick_course()
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cap.isOpened():
    sys.exit("cannot open webcam 0: is it plugged in and not in use by another app (Teams, Zoom, browser)?")
pilot, drone = HandPilot(cap, tilt="--tilt" in sys.argv, clutch="pinch" if "--pinch" in sys.argv else "palm"), Drone(landed=True, course=course)
EVENTS = {"takeoff": drone.takeoff, "land": drone.land, "spin_left": lambda: drone.spin(1), "spin_right": lambda: drone.spin(-1),
          "flip_front": lambda: drone.flip(1, 1), "flip_back": lambda: drone.flip(1, -1),
          "roll_left": lambda: drone.flip(0, -1), "roll_right": lambda: drone.flip(0, 1)}
seen, blank = 0, np.zeros((480, 640, 3), np.uint8)
delivering = course is not None and "pads" in course
race = game.Race(DT, course["gates"], courses.best_file(course), course["laps"], course.get("medals")) if course and not delivering else None
mission = (delivery.Shift if "--shift" in sys.argv else delivery.Delivery)(DT, course) if delivering else None  # race or mission, never both
game_on = race or mission
tut = tutorial.Tutorial(DT) if course is None and ("--tutorial" in sys.argv or tutorial.first_run()) else None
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
        if tut:
            tut.update(r.cmd, r.engaged, drone.flying)
        pilot.flying = drone.flying
        cmd = ros.exchange(r.cmd, r.engaged, drone.data) if ros else r.cmd
        prev = drone.pos.copy()
        with viewer.lock():
            drone.advance(cmd, DT)
            if race:
                race.update(prev, drone.pos)
                game.draw(viewer.user_scn, race)
            if mission:
                mission.update(drone.pos, drone.vel, drone.tilt, drone.touching())
                mission.draw(viewer.user_scn)
        viewer.cam.azimuth = np.degrees(drone.yaw)  # chase camera follows heading
        viewer.sync()
        frame = blank if r.frame is None else r.frame.copy()
        cv2.putText(frame, "FLYING" if drone.flying else "LANDED: hold open palm to take off", (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0) if drone.flying else (0, 200, 255), 2)
        if ros:
            cv2.putText(frame, "ROS bridge: " + ("connected" if ros.alive else "WAITING (is ros2_bridge.py running?)"),
                        (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0) if ros.alive else (0, 0, 255), 2)
        for i, line in enumerate(game_on.hud() if game_on else ()):
            cv2.putText(frame, line, (10, 115 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)  # 0.55: ~55 chars fit 640 px
        for i, line in enumerate(tut.hud() if tut else ()):
            cv2.putText(frame, line, (10, 115 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
        cv2.putText(frame, "keys: t/y spin 360  f/b flip  a/d roll flip  r reset  q quit", (10, frame.shape[0] - 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
        cv2.imshow("hands", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("k") and tut and not tut.finished:  # skip the tutorial for good
            tutorial.mark_done()
            tut = None
        if key in FLIPS:
            with viewer.lock():
                drone.flip(*FLIPS[key])
        if key in (ord("t"), ord("y")):  # t = spin anticlockwise, y = clockwise
            with viewer.lock():
                drone.spin(1 if key == ord("t") else -1)
        if key == ord("r"):
            with viewer.lock():
                drone.reset()
            if game_on:
                game_on.reset()
        next_t += DT
        time.sleep(max(0.0, next_t - time.perf_counter()))
        next_t = max(next_t, time.perf_counter() - 0.1)  # don't spiral if a frame ran long
pilot.close()  # before cap.release(), so the worker is not mid-read
cap.release()
cv2.destroyAllWindows()
