#!/bin/bash
# End-to-end ROS2 check, run from WSL:  bash test_ros.sh
# Starts the bridge node, runs the Windows sim (no webcam) through it, and checks /cmd_vel, /odom and /tf.
source /opt/ros/jazzy/setup.bash
cd "$(dirname "$(readlink -f "$0")")"
PY=./.venv/Scripts/python.exe   # Windows venv, started through WSL interop
HOST=$(hostname -I | awk '{print $1}')
fail=0

for mode in external hand; do
  python3 ros2_bridge.py >/dev/null 2>&1 & NODE=$!
  sleep 2
  if [ "$mode" = external ]; then
    ros2 topic pub -r 10 /cmd_vel geometry_msgs/msg/Twist "{linear: {x: 1.0}}" >/dev/null 2>&1 & PUB=$!
  fi
  python3 test_ros_odom.py $mode & CHECK=$!
  sleep 0.5
  $PY test_ros_loop.py "$HOST" $mode || fail=1
  wait $CHECK || fail=1
  kill $NODE $PUB 2>/dev/null; wait $NODE $PUB 2>/dev/null; PUB=
done
[ $fail = 0 ] && echo "ROS2 END-TO-END: PASS" || echo "ROS2 END-TO-END: FAIL"
exit $fail
