"""UDP link between main.py (Windows, owns the physics) and ros2_bridge.py (WSL, the ROS2 face).

Windows -> WSL, every tick (18 floats): hand cmd (4), hand engaged (1), pos (3), quat wxyz (4),
                                        world velocity (3), body angular velocity (3)
WSL -> Windows, as a reply to that packet's source address (so no inbound Windows firewall rule is needed):
                                        the latest /cmd_vel as (vx, vy, vz, yaw_rate), zeros if older than STALE.
"""
import socket
import struct
import time

import numpy as np

PORT, STALE = 9870, 0.5
LIMIT = np.array([5.0, 5.0, 3.0, 3.0])  # |vx|,|vy|,|vz| m/s and |yaw rate| rad/s a /cmd_vel publisher may ask for
STATE, REPLY = struct.Struct("18f"), struct.Struct("4f")


def pack_state(hand_cmd, engaged, pos, quat, vel, omega):
    return STATE.pack(*hand_cmd, float(engaged), *pos, *quat, *vel, *omega)


def unpack_state(data):
    """Returns dict, or None if the packet is not exactly one state (trust boundary: ignore anything else)."""
    if len(data) != STATE.size:
        return None
    v = STATE.unpack(data)
    return dict(hand=v[0:4], engaged=v[4] > 0.5, pos=v[5:8], quat=v[8:12], vel=v[12:15], omega=v[15:18])


def body_velocity(quat_wxyz, v_world):
    """Rotate a world-frame vector into the body frame (ROS odom twists are body-frame)."""
    w, x, y, z = quat_wxyz
    r = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                  [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                  [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    return r.T @ np.asarray(v_world, dtype=float)


class RosLink:
    def __init__(self, host, port=PORT):
        self.addr = (host, port)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setblocking(False)
        self.cmd, self.last = np.zeros(4), 0.0

    @property
    def alive(self):
        return time.monotonic() - self.last < STALE

    def exchange(self, hand_cmd, engaged, data):
        """Send the sim state (MjData) + hand command; return the latest /cmd_vel (zeros if the bridge is silent)."""
        self.sock.sendto(pack_state(hand_cmd, engaged, data.qpos[:3], data.qpos[3:7], data.qvel[:3], data.qvel[3:6]), self.addr)
        try:
            while True:  # keep the newest reply
                reply = self.sock.recv(65535)  # a short buffer makes Windows raise on bigger datagrams
                cmd = np.array(REPLY.unpack(reply)) if len(reply) == REPLY.size else None
                if cmd is not None and np.isfinite(cmd).all():  # NaN or inf from a /cmd_vel publisher must not reach the physics
                    self.cmd, self.last = np.clip(cmd, -LIMIT, LIMIT), time.monotonic()
        except (BlockingIOError, ConnectionResetError):  # reset = nothing listening yet
            pass
        return self.cmd if self.alive else np.zeros(4)
