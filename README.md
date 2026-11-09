# hand-drone

Fly a simulated quadrotor (MuJoCo) with your hands through the webcam (OpenCV + MediaPipe).
Plain Python on Windows; no ROS2 (see note below).

## Run
```
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python main.py
```
The hand model (7.5 MB) downloads to `models/` on first run. Python 3.11 or 3.12 needed (MediaPipe wheels).
Camera window: `q` quits, `r` resets the drone. The drone auto-takes-off to 1 m.

## Controls (the image is mirrored, like RC sticks)
Pinch thumb and index to **grab** a stick; its neutral is where you pinched, so rest your hand anywhere. Release = stick centred.
| Hand | Move up / down | Move left / right |
|------|----------------|-------------------|
| Left half of image | climb / descend | yaw |
| Right half of image | forward / back | strafe |

The drone starts landed. **Open palm held 1.5 s** = take off. **Thumbs-down held 0.8 s** (while flying) = land.
Fist, peace sign and other shapes do nothing. If the camera stalls the sticks centre and the drone hovers.
Not built: palm-tilt control (needs MediaPipe depth, which is noisy and can't be checked without a real hand).

## Test
`python test_drone.py` (headless flight checks), `python test_hands.py` (clutch, gestures, filter, camera safety).

## Files
`drone.py` MuJoCo model + velocity controller, `hands.py` webcam to commands (camera thread), `main.py` the loop.

## ROS2 bridge (WSL)
The webcam stays on Windows; the commands are streamed over UDP to a ROS2 Jazzy node in WSL that publishes `geometry_msgs/Twist` on `/cmd_vel`
(`linear.x/y/z` = forward/left/up m/s, `angular.z` = yaw rad/s).
```
# WSL:     source /opt/ros/jazzy/setup.bash && python3 ros2_bridge.py
# Windows: .venv\Scripts\python main.py --ros
# WSL:     ros2 topic echo /cmd_vel
```
`--ros` finds WSL's IP itself (WSL2 does not forward UDP via localhost). The bridge publishes zeros if packets stop for 0.5 s.
ROS2 on native Windows is unsupported, hence the split.
