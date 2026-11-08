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
| Hand | Up / down | Left / right |
|------|-----------|--------------|
| Left half of image | climb / descend | yaw |
| Right half of image | forward / back | strafe |

Hand in the centre circle, a closed fist, or no hand = that stick centred (drone hovers).

## Test
`python test_drone.py` (headless flight checks), `python test_hands.py` (gesture mapping).

## Files
`drone.py` MuJoCo model + velocity controller, `hands.py` webcam to commands, `main.py` the loop.

## Why not ROS2
ROS2 + Gazebo on native Windows is unsupported/painful and WSL has no easy webcam/GUI path.
`hands.py` outputs a plain `(vx, vy, vz, yaw_rate)` vector, so it can publish a `geometry_msgs/Twist`
later (e.g. in WSL or on a Linux machine) without changing the tracking code.
