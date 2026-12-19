# hand-drone

[![tests](https://github.com/jaswin-codes/hand-drone/actions/workflows/tests.yml/badge.svg)](https://github.com/jaswin-codes/hand-drone/actions/workflows/tests.yml)

Fly a simulated quadrotor with your bare hands: hold up an open palm in front of your webcam to take off,
then use each hand like an RC stick. Race through gates against your own ghost, or deliver food through a stylised New York.

Python · MuJoCo physics · MediaPipe hand tracking · OpenCV · optional ROS2 bridge · built with Claude Code

**Demo video (1 min 16 s): [youtu.be/Y1KR7LeaBXo](https://youtu.be/Y1KR7LeaBXo)**

| Fly and do tricks | Race your ghost | Deliver in New York |
|---|---|---|
| ![Front flip from a pointing hand](docs/showcase/1-flip.png) | ![Racing through gates](docs/showcase/2-race.png) | ![Carrying food to the green pad](docs/showcase/3-delivery.png) |

In the video and screenshots the hands are scripted: generated hand positions go through the real gesture code, which flies the real simulation. No webcam was used.

## How it was built
Jaswin Chinthala built it with Claude Code, starting in November 2026: first hands to drone, then the ROS2 bridge, tricks, courses, the delivery game and the tutorial.
Flying it with real hands shaped the controls. The pinch grip was awkward, so an open palm became the default, and tricks moved to free-hand gestures because both hands are busy steering.
The tests fly the race courses and the delivery route in the physics sim with a simple autopilot, and run on every push.

## Requirements
- Windows with Python 3.11 or 3.12 and a webcam (the sim and hand tracking are tested on Windows; ROS2 is optional, via WSL)
- Decent front lighting so MediaPipe can track your hands

## Run
```
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python main.py
```
The hand model (7.5 MB) downloads to `models/` on first run. Python 3.11 or 3.12 needed (MediaPipe wheels).
Camera window: `q` quits, `r` resets the drone.

**First run**: a plain `main.py` starts a short tutorial (8 steps: take off, forward, back, sideways, climb, turn, hold still, land).
Each step shows on the camera window and waits until you have actually done it; holding a gesture shows a % charging in the middle of the frame.
`k` skips it; once finished or skipped it does not come back (delete `.tutorial_done` or run `main.py --tutorial` to repeat it).
The tutorial logic is tested (`test_tutorial.py`) but has not been flown with a real hand yet.

## Privacy
The webcam is processed on your computer only. No video or images are recorded, saved or sent anywhere. The one network request is the first-run download of Google's public MediaPipe hand model into `models/`.

## Feedback and bugs
Tried flying it? Tell me what felt off (controls, gestures, courses): [open an issue](https://github.com/jaswin-codes/hand-drone/issues/new/choose) with your OS, webcam and Python version for bugs. Pull requests are welcome, see [CONTRIBUTING.md](CONTRIBUTING.md).

## Controls (the image is mirrored, like RC sticks)
**Show an open hand to grab a stick**; its neutral is where it appeared, so rest your hand anywhere. **Close it to a fist** (or lower it out of view) to let go = stick centred.
(Heads-up: an open hand in view steers, so make a fist when you want the drone to hold still. `--pinch` grabs with a thumb-index pinch instead.)
| Hand | Move up / down | Move left / right |
|------|----------------|-------------------|
| Left half of image | climb / descend | yaw |
| Right half of image | forward / back | strafe |

**Tricks** (drone must be flying, 0.8 m+ up). Use a hand that is **not steering** (make a fist first, wait a moment):
| Gesture (hold 0.5 s; an orange "SPIN LEFT 40%" shows it charging) | Trick |
|---|---|
| Thumbs-up, left-half hand / right-half hand | spin 360 anticlockwise / clockwise |
| Point one finger up / down | front flip / back flip |
| Point one finger left / right | roll flip left / right |

Each gesture fires once; drop it and repeat for another trick. A hand that is steering never does tricks, and diagonal points do nothing.
Keys also work in the camera window: `t`/`y` spin, `f`/`b` flip, `a`/`d` roll flip.
A flip first brakes to a level hover, then climbs, flips and recovers (about 1 m of height used).

The drone starts landed. **Open palm held 1.5 s** = take off (sticks do nothing while landed). **Thumbs-down held 0.8 s** (while flying) = land.
Fist, peace sign and other shapes do nothing. If the camera stalls the sticks centre and the drone hovers.
`--tilt`: control by tilting the hand instead of moving it. Wrist roll (turn the hand clockwise/anticlockwise on screen) = strafe right/left
(right hand) or yaw right/left (left hand). Pitch (tip the fingers toward the camera) = forward (right hand) or climb (left hand);
away = back / descend. The camera window shows the measured roll/pitch in degrees while you grab. Pitch comes from MediaPipe's
estimated depth, so it is noisier than roll (smoothed by the filter) and its sign is untested on a real hand:
if it feels reversed, set `PITCH_SIGN = -1` in `hands.py`.

## Test
From the project folder in PowerShell: `.venv\Scripts\python test_drone.py` (headless flight checks), `.venv\Scripts\python test_hands.py` (clutch, gestures, filter, camera safety), `.venv\Scripts\python test_rosio.py` (wire format and link), `.venv\Scripts\python test_game.py` (gate crossing, laps, timer, best/ghost, and a pilot that flies the classic and loop courses), `.venv\Scripts\python test_courses.py`, `test_city.py`, `test_delivery.py` (zones, food damage, rating, delivery flights in the sim), `test_shift.py` (delivery shift logic, no sim needed), `test_tutorial.py` (first-flight steps) and `test_editor.py`, and `test_step_response.py` (controller step response). ROS2 end to end, in WSL: `bash test_ros.sh`.

**Windows Smart App Control** blocks the unsigned `mujoco.dll` (`OSError: [WinError 4551] An Application Control policy has blocked this file`), so the sim, the app and every test that imports MuJoCo fail on Windows while it is On. It can't exempt one file: either turn it off yourself (Windows Security > App & browser control > Smart App Control; on most Windows 11 builds it can't be turned back on without a reset), or run the tests in WSL, which it does not check. One-time WSL setup (same versions as the Windows venv), then any test:
```bash
wsl -d Ubuntu-24.04 -- bash -c "python3 -m venv ~/venvs/hand-drone && ~/venvs/hand-drone/bin/pip install mujoco==4.0.0 numpy==2.4.6 mediapipe==1.2.2 opencv-python-headless==5.0.0.93"
wsl -d Ubuntu-24.04 -- bash -c "cd /mnt/c/path/to/hand-drone && ~/venvs/hand-drone/bin/python test_shift.py"
```
The app itself (webcam + viewer) still needs Windows with Smart App Control off.

## Step response
`.venv\Scripts\python step_response.py` commands a step on each stick axis from hover in an empty field (headless, about a second) and prints rise time (10-90 %), overshoot, settling time (2 % band) and steady-state error. Measured here (MuJoCo 4.1.0, Linux; the sim is deterministic but this was not run on Windows):

| axis | step | rise | overshoot | settle | steady-state error |
|---|---|---|---|---|---|
| forward | 1 m/s | 0.87 s | 0 % | 1.65 s | < 0.001 m/s |
| strafe | 1 m/s | 0.87 s | 0 % | 1.65 s | < 0.001 m/s |
| climb | 0.5 m/s | 0.32 s | 17.6 % | 2.07 s | < 0.001 m/s |
| yaw rate | 1 rad/s | 0.68 s | 0 % | 1.18 s | < 0.001 rad/s |

Forward and strafe are the acceleration-limited (0.3 g) tilt response; climb overshoots because the height target keeps moving while the thrust loop catches up. `test_step_response.py` checks the metric maths and loose bounds on these numbers.

## Files
`drone.py` MuJoCo model + velocity controller, `hands.py` webcam to commands (camera thread), `main.py` the loop, `rosio.py` + `ros2_bridge.py` the ROS2 link, `game.py` race gates/laps/timer/ghost, `courses.py` + `courses/*.json` course files and the New York generator, `delivery.py` delivery mode, `editor.py` course editor.

## Game modes
Pick a course with `.venv\Scripts\python main.py --course NAME` (`--game` alone = `classic`). Works together with `--ros`, `--tilt`, `--pinch`.
Courses live in `courses/NAME.json`; `r` resets the drone and the game.

| Course | What it is |
|---|---|
| `classic` | 5 gates among 4 pillars, point to point |
| `loop` | 6-gate circuit, 3 laps (gate 1 is the lap line; the HUD shows lap and gate, laps are timed) |
| `newyork` | delivery mode in a stylised New York: 64 skyscrapers (10-30 m) on a street grid, flight ceiling 6 m, so you fly the street canyons |

**Races** (`classic`, `loop`): passing gate 1 starts the clock, the last gate (or the last lap) stops it. The next gate is green, passed ones grey.
Your best run per course is saved to `best_<course>_<hash>.json` (git-ignored; an old `best_run.json` is no longer used; changing a course's gates starts a fresh best) and replays as a white ghost ball.
At every gate the HUD shows your time against your best run at that gate (`-0.42` = ahead), so you see where you lose time. Best runs saved before splits existed show no deltas until you set a new best.
**Medals**: `classic` and `loop` have gold / silver / bronze times (shown before the start, and your medal at the finish). Add your own to a course with `"medals": [gold, silver, bronze]` in seconds, rising.
The shipped medal times are set from the test autopilot (`classic` 16.6 s and `loop` 78.6 s = silver), not from human runs, so they may need tuning once people fly them. Moving gates in the editor keeps the old medal times; edit them in the JSON.

**Delivery** (`newyork`): fly to the orange pad and hover on it (under 1.5 m high, nearly still) for 1 s to pick the food up; the clock starts there.
Then hover on the green pad for 1 s within the time limit (par 45 s, limit 90 s). A tall beam marks the active pad. The ball above the drone is the food (green to red).
Food (100 %) is lost to tilting more than ~12 degrees (hard turns, sudden stops, flips) and to hitting a building (15 points plus 10 per m/s of speed, charged once per contact, so scraping along a wall is cheap). 0 % = ruined, over the limit = failed.
Rating (1-3 stars, 0 if failed): 40 % time against par, 35 % food left, 25 % smoothness (mean jerk of the flight; gentle steering scores high). Flying a flip while carrying costs about 40 % of the food.
![New York course from above](docs/newyork.png)

**Delivery shift**: `.venv\Scripts\python main.py --course newyork --shift`. Back-to-back orders between street intersections for a 5-minute shift; the clock starts at your first pickup, and the order in progress when it ends does not count.
Each delivered order adds its stars and a tip of $5 x its score (a failed order gives 0 stars and no tip), then the next order starts. `r` = new shift.
Not flown with a real hand yet: `test_shift.py` checks the rules, and `main.py --shift` has only been run with a blank camera.

## Course editor
`.venv\Scripts\python editor.py NAME` opens a top-down map (10 px per metre, +y up) of `courses/NAME.json`, or a new course if it does not exist yet. Then `main.py --course NAME` flies it.
Keys: `g` gates (left click adds, z = current height), `b` buildings (two clicks = opposite corners), `s` start, `r` restaurant, `c` customer pad (both pads = delivery course), `+`/`-` height of the current thing,
`l` toggle lap mode (0 or 3 laps), `u` undo, right click deletes the nearest item, `w` saves (refuses an invalid course and says why), `q` quits.
A gate faces the next gate; with laps the last gate faces gate 1. A course with a `"city": {"seed": N}` key (like `newyork`) is expanded into buildings when loaded; saving it from the editor writes the buildings out.

## ROS2 (WSL)
Physics and the webcam stay on Windows; a ROS2 Jazzy node in WSL is the ROS face of the sim, linked over UDP.
```
# WSL (from /mnt/c/path/to/hand-drone):  source /opt/ros/jazzy/setup.bash && python3 ros2_bridge.py
# Windows:                                                      .venv\Scripts\python main.py --ros
# WSL, another terminal:                                        ros2 topic echo /odom      (also /tf, /cmd_vel)
```
- `/odom` (`nav_msgs/Odometry`, body-frame twist) and the `odom -> base_link` TF come from the sim.
- The sim **flies on `/cmd_vel`**: your hands publish a `Twist` there while a stick is grabbed (one zero Twist on release),
  and anything else can fly it when your hands are idle, e.g. `ros2 run teleop_twist_keyboard teleop_twist_keyboard`
  or `ros2 topic pub -r 10 /cmd_vel geometry_msgs/msg/Twist "{linear: {x: 1.0}}"`. If `/cmd_vel` goes quiet for 0.5 s the drone hovers.
- Takeoff/land gestures act locally, not through ROS.
- `--ros` finds WSL's IP itself (WSL2 does not forward UDP via localhost). Windows always initiates, and the node replies to the
  sender's address, so no firewall rule is needed. Run `bash test_ros.sh` in WSL to check the whole loop.

## Live test checklist (needs your webcam)
1. `.venv\Scripts\python main.py`: camera window shows two halves and "LANDED". Hold an open palm 1.5 s: drone takes off, status says FLYING.
2. Hold an open hand in the right half and move it up: drone flies forward. Right: strafes right. Left half: up = climb, left = yaw anticlockwise.
3. Make a fist: drone hovers (a peace sign does nothing either). Thumbs-down 0.8 s: it lands.
4. `.venv\Scripts\python main.py --tilt`: open your hand, then roll/tip the hand without moving it. Check the on-screen degrees move the right way
   (clockwise roll = positive degrees = strafe right; fingers toward camera = positive pitch = forward). Flip `PITCH_SIGN` if reversed.
5. `.venv\Scripts\python main.py --game`: fly through the green gate; clock starts. Finish all 5; run again to see the ghost. `r` resets. `--course loop`: 3 timed laps. `--course newyork`: pick up at the orange pad, deliver to the green one; check the food and rating feel fair (see `TILT_OK`, `TILT_RATE`, `JERK_BAD`, `par`/`limit` in `delivery.py` / `courses/newyork.json`).
6. ROS2: start `ros2_bridge.py` in WSL, then `.venv\Scripts\python main.py --ros`; the camera window says "ROS bridge: connected". Then
   `ros2 topic echo /odom` and fly; try `ros2 topic pub -r 10 /cmd_vel geometry_msgs/msg/Twist "{linear: {x: 1.0}}"` with hands idle.
7. Tricks: take off, make a fist with one hand, then thumbs-up for 0.5 s (spin). Point a finger up (front flip). Check the other hand keeps steering.
8. Tutorial: delete `.tutorial_done`, run `.venv\Scripts\python main.py`; do each step as shown and check none passes by itself or gets stuck (`k` skips).
Knobs if it feels off (all in `hands.py`; `RELEASE_DELAY` = how long a grab survives a fist or dropout, `MAX_YAW` = turn speed): `GRAB_RANGE` (palm sizes of hand travel per full stick) and `MAX_RANGE` (cap on that travel, as a fraction of the image; lower = more sensitive), `TILT_RANGE` (radians per full stick; 0.6 is about 35 degrees),
`DEADZONE`, `MAX_SPEED`/`MAX_CLIMB`/`MAX_YAW`, `PINCH_ON`/`PINCH_OFF` (--pinch only), `TAKEOFF_HOLD`/`LAND_HOLD`/`TRICK_HOLD`.

## License
MIT, see [LICENSE](LICENSE). Hand tracking uses Google's MediaPipe hand landmarker model (Apache 2.0); physics is MuJoCo (Apache 2.0).
