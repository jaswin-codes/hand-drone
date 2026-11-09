"""WSL half of the ROS2 end-to-end test (driven by test_ros.sh): watches /cmd_vel, /odom and /tf.
    python3 test_ros_odom.py external|hand"""
import sys
import time

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from tf2_msgs.msg import TFMessage

mode = sys.argv[1]
rclpy.init()
n = Node("ros_test_checker")
cmds, odom, tfs = [], [], []
n.create_subscription(Twist, "cmd_vel", lambda m: cmds.append((m.linear.x, m.linear.y)), 50)
n.create_subscription(Odometry, "odom", odom.append, 50)
n.create_subscription(TFMessage, "tf", lambda m: tfs.extend(m.transforms), 50)
end = time.time() + 8
while time.time() < end:
    rclpy.spin_once(n, timeout_sec=0.1)

assert len(odom) > 100, f"too few /odom messages: {len(odom)}"
o = odom[-1]
assert (o.header.frame_id, o.child_frame_id) == ("odom", "base_link")
q = o.pose.pose.orientation
assert abs(q.x ** 2 + q.y ** 2 + q.z ** 2 + q.w ** 2 - 1) < 1e-3, "orientation is not a unit quaternion"
assert any(t.header.frame_id == "odom" and t.child_frame_id == "base_link" for t in tfs), "no odom->base_link TF"
if mode == "external":
    assert len(cmds) > 20 and all(c == (1.0, 0.0) for c in cmds), \
        f"the bridge must not publish /cmd_vel while no hand is grabbed: {sorted(set(cmds))}"
    assert o.pose.pose.position.x > 1.5, f"odom x={o.pose.pose.position.x:.2f}"
    assert max(m.twist.twist.linear.x for m in odom) > 0.5, "body-frame forward velocity never showed up"
else:
    assert (0.0, 0.5) in cmds, f"hand command never reached /cmd_vel: {sorted(set(cmds))}"
    assert cmds[-1] == (0.0, 0.0), "no zero Twist after the stick was released"
    assert o.pose.pose.position.y > 0.8, f"odom y={o.pose.pose.position.y:.2f}"
print("ok", mode, "odom msgs:", len(odom), "cmd msgs:", len(cmds))
