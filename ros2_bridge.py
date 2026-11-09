"""ROS2 face of the simulator (run in WSL; physics stays in main.py --ros on Windows):
    source /opt/ros/jazzy/setup.bash && python3 ros2_bridge.py
- publishes /odom (nav_msgs/Odometry, body-frame twist) and the odom -> base_link TF from the sim state
- publishes the hand command on /cmd_vel only while a stick is grabbed (plus one zero Twist on release),
  so teleop_twist_keyboard or any other publisher can fly when your hands are idle
- sends the latest /cmd_vel (from anyone) back to the sim, zeros if older than 0.5 s
"""
import socket
import time

import rclpy
from geometry_msgs.msg import Twist, TransformStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from tf2_ros import TransformBroadcaster

from rosio import PORT, REPLY, STALE, body_velocity, unpack_state


class Bridge(Node):
    def __init__(self):
        super().__init__("hand_drone_bridge")
        self.pub_cmd = self.create_publisher(Twist, "cmd_vel", 10)
        self.pub_odom = self.create_publisher(Odometry, "odom", 10)
        self.tf = TransformBroadcaster(self)
        self.create_subscription(Twist, "cmd_vel", self.on_cmd, 10)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("0.0.0.0", PORT))
        self.sock.setblocking(False)
        self.cmd, self.cmd_t, self.was_engaged = (0.0,) * 4, 0.0, False
        self.create_timer(1 / 100, self.tick)

    def on_cmd(self, m):
        self.cmd, self.cmd_t = (m.linear.x, m.linear.y, m.linear.z, m.angular.z), time.monotonic()

    def tick(self):
        peer = None
        try:
            while True:  # drain the socket
                data, addr = self.sock.recvfrom(256)
                s = unpack_state(data)
                if s:
                    peer = addr
                    self.on_state(s)
        except (BlockingIOError, ConnectionResetError):
            pass
        if peer:  # reply to whoever sent the state; Windows initiated, so its firewall lets this through
            fresh = time.monotonic() - self.cmd_t < STALE
            self.sock.sendto(REPLY.pack(*(self.cmd if fresh else (0.0,) * 4)), peer)

    def on_state(self, s):
        now = self.get_clock().now().to_msg()
        px, py, pz = s["pos"]
        qw, qx, qy, qz = s["quat"]  # MuJoCo wxyz -> ROS xyzw
        o = Odometry()
        o.header.stamp, o.header.frame_id, o.child_frame_id = now, "odom", "base_link"
        o.pose.pose.position.x, o.pose.pose.position.y, o.pose.pose.position.z = px, py, pz
        o.pose.pose.orientation.x, o.pose.pose.orientation.y, o.pose.pose.orientation.z, o.pose.pose.orientation.w = qx, qy, qz, qw
        o.twist.twist.linear.x, o.twist.twist.linear.y, o.twist.twist.linear.z = map(float, body_velocity(s["quat"], s["vel"]))
        o.twist.twist.angular.x, o.twist.twist.angular.y, o.twist.twist.angular.z = s["omega"]
        self.pub_odom.publish(o)
        t = TransformStamped()
        t.header.stamp, t.header.frame_id, t.child_frame_id = now, "odom", "base_link"
        t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = px, py, pz
        t.transform.rotation = o.pose.pose.orientation
        self.tf.sendTransform(t)
        if s["engaged"] or self.was_engaged:  # grabbed: stream the hand; just released: one zero
            m = Twist()
            if s["engaged"]:
                m.linear.x, m.linear.y, m.linear.z, m.angular.z = s["hand"]
            self.pub_cmd.publish(m)
        self.was_engaged = s["engaged"]


if __name__ == "__main__":
    rclpy.init()
    rclpy.spin(Bridge())
