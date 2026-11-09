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
Pinch thumb and index to **grab** a stick; its neutral is where you pinched, so rest your hand anywhere. Release = stick centred.
| Hand | Move up / down | Move left / right |
|------|----------------|-------------------|
| Left half of image | climb / descend | yaw |
| Right half of image | forward / back | strafe |

The drone starts landed. **Open palm held 1.5 s** = take off. **Thumbs-down held 0.8 s** (while flying) = land.
Fist, peace sign and other shapes do nothing. If the camera stalls the sticks centre and the drone hovers.
`--tilt`: twist your wrist (roll the hand clockwise/anticlockwise on screen) instead of sliding left/right: clockwise = strafe right / yaw right.
Not built: forward/back pitch tilt (needs MediaPipe depth, which is noisy and can't be checked without a real hand).

## Test
`python test_drone.py` (headless flight checks), `python test_hands.py` (clutch, gestures, filter, camera safety), `python test_rosio.py` (wire format and link), `python test_game.py` (gate crossing, timer, best/ghost, and a pilot that flies the whole course). ROS2 end to end, in WSL: `bash test_ros.sh`.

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
