# hand-drone

Fly a simulated quadrotor (MuJoCo) with your hands through the webcam (OpenCV + MediaPipe).
Plain Python on Windows; ROS2 is optional, through WSL (see below).

## Run
```
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python main.py
```
The hand model (7.5 MB) downloads to `models/` on first run. Python 3.11 or 3.12 needed (MediaPipe wheels).
Camera window: `q` quits, `r` resets the drone.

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
From the project folder in PowerShell: `.venv\Scripts\python test_drone.py` (headless flight checks), `.venv\Scripts\python test_hands.py` (clutch, gestures, filter, camera safety), `.venv\Scripts\python test_rosio.py` (wire format and link), `.venv\Scripts\python test_game.py` (gate crossing, timer, best/ghost, and a pilot that flies the whole course). ROS2 end to end, in WSL: `bash test_ros.sh`.

## Files
`drone.py` MuJoCo model + velocity controller, `hands.py` webcam to commands (camera thread), `main.py` the loop, `rosio.py` + `ros2_bridge.py` the ROS2 link, `game.py` race gates/timer/ghost.

## Race mode
`.venv\Scripts\python main.py --game` puts 5 gates in the sim. Fly through them in order: passing gate 1 starts the clock,
the last gate stops it. The next gate is green, passed ones grey. Your best run is saved to `best_run.json` (git-ignored) and
replays as a white ghost ball on later runs. `r` resets the drone and the race. The timer and gate count show in the camera window.
Works together with `--ros`.

## ROS2 (WSL)
Physics and the webcam stay on Windows; a ROS2 Jazzy node in WSL is the ROS face of the sim, linked over UDP.
```
# WSL (from /mnt/c/Users/jaswi/Downloads/Projects/hand-drone):  source /opt/ros/jazzy/setup.bash && python3 ros2_bridge.py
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
5. `.venv\Scripts\python main.py --game`: fly through the green gate; clock starts. Finish all 5; run again to see the ghost. `r` resets.
6. ROS2: start `ros2_bridge.py` in WSL, then `.venv\Scripts\python main.py --ros`; the camera window says "ROS bridge: connected". Then
   `ros2 topic echo /odom` and fly; try `ros2 topic pub -r 10 /cmd_vel geometry_msgs/msg/Twist "{linear: {x: 1.0}}"` with hands idle.
7. Tricks: take off, make a fist with one hand, then thumbs-up for 0.5 s (spin). Point a finger up (front flip). Check the other hand keeps steering.
Knobs if it feels off (all in `hands.py`; `RELEASE_DELAY` = how long a grab survives a fist or dropout, `MAX_YAW` = turn speed): `GRAB_RANGE` (palm sizes of hand travel per full stick) and `MAX_RANGE` (cap on that travel, as a fraction of the image; lower = more sensitive), `TILT_RANGE` (radians per full stick; 0.6 is about 35 degrees),
`DEADZONE`, `MAX_SPEED`/`MAX_CLIMB`/`MAX_YAW`, `PINCH_ON`/`PINCH_OFF` (--pinch only), `TAKEOFF_HOLD`/`LAND_HOLD`/`TRICK_HOLD`.
