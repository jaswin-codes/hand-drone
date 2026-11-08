"""ROS2 node (run in WSL): UDP (vx, vy, vz, yaw_rate) from main.py --ros -> geometry_msgs/Twist on /cmd_vel.
    source /opt/ros/jazzy/setup.bash && python3 ros2_bridge.py
Publishes zeros if no packet arrives for 0.5 s, so a crashed or closed hand tracker stops the drone."""
import socket
import struct
import time

import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node

PORT, TIMEOUT = 9870, 0.5


class Bridge(Node):
    def __init__(self):
        super().__init__("hand_drone_bridge")
        self.pub = self.create_publisher(Twist, "cmd_vel", 10)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("0.0.0.0", PORT))
        self.sock.setblocking(False)
        self.cmd, self.last = (0.0,) * 4, 0.0
        self.create_timer(1 / 30, self.tick)

    def tick(self):
        try:
            while True:  # drain the socket, keep the newest packet
                self.cmd, self.last = struct.unpack("4f", self.sock.recv(16)), time.monotonic()
        except BlockingIOError:
            pass
        vx, vy, vz, wz = self.cmd if time.monotonic() - self.last < TIMEOUT else (0.0,) * 4
        msg = Twist()
        msg.linear.x, msg.linear.y, msg.linear.z, msg.angular.z = vx, vy, vz, wz
        self.pub.publish(msg)


if __name__ == "__main__":
    rclpy.init()
    rclpy.spin(Bridge())
