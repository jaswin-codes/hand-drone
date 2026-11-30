# hand-drone

Fly a simulated quadrotor (MuJoCo, Windows) with webcam hand gestures (OpenCV + MediaPipe). Optional ROS2 face in WSL (Jazzy).

## Layout
- `drone.py` MuJoCo quadrotor + velocity controller, plus `spin()` and open-loop `flip()` (triggered by free-hand gestures, or keys t/y/f/b/a/d in main.py). Commands are `(vx, vy, vz, yaw_rate)` in the heading frame.
- `hands.py` landmarks -> commands: open-hand (or `--pinch`) clutch, relative sticks, one-euro filter, takeoff/land and trick gestures, `--tilt` (wrist roll + pitch), camera thread.
- `main.py` fixed-rate sim loop; flags `--ros`, `--game`, `--tilt`, `--pinch`, `--tutorial` (auto on the first plain run).
- `tutorial.py` first-flight steps; `.tutorial_done` marks it done.
- `rosio.py` UDP packet format shared with `ros2_bridge.py` (runs in WSL, publishes `/odom`, TF, `/cmd_vel`).
- `game.py` race gates, laps, timer, ghost. `courses.py` + `courses/*.json` course files (validated on load) and the seeded New York generator. `delivery.py` delivery mode (zones, food, rating). `editor.py` top-down course editor.
- Tests: `test_*.py` (drone, hands, rosio, game, courses, city, delivery, shift, tutorial, editor) are plain asserts; `test_ros.sh` is the WSL end-to-end ROS2 check.

## Run / test (Windows PowerShell, project venv)
- `.venv\Scripts\python test_drone.py`, `test_hands.py`, `test_rosio.py`, `test_game.py`, `test_courses.py`, `test_city.py`, `test_delivery.py`, `test_shift.py`, `test_tutorial.py`, `test_editor.py`
- ROS2 end to end, from WSL: `bash test_ros.sh`
- App: `.venv\Scripts\python main.py [--ros] [--game | --course NAME] [--tilt] [--pinch]`; editor: `.venv\Scripts\python editor.py NAME`

## Rules
- Smallest change that fully works; no speculative options. Shortcuts with a known limit get a `shortcut:` comment.
- New logic gets an assert-based test. Gesture misfires are the main risk: test the negative cases too.
- Commit locally per task with Conventional Commits (`feat(hands): ...`), only when all tests pass. Never push unless asked.
- Never commit `.venv/`, `models/`, `best_*.json`, `__pycache__/`, secrets.
- README commands must have been run. Behaviour that needs a real hand or a real webcam and was not tested must be said so, not claimed.
- Keep `imshow` and the MuJoCo viewer on the main thread.
