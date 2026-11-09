"""Wire format and link checks (no ROS needed): python test_rosio.py"""
import socket
import threading
import time
from types import SimpleNamespace as P

import numpy as np

import rosio

s = rosio.unpack_state(rosio.pack_state((1, 2, 3, 4), True, (5, 6, 7), (1, 0, 0, 0), (.1, .2, .3), (.4, .5, .6)))
assert s["engaged"] and np.allclose(s["hand"], (1, 2, 3, 4)) and np.allclose(s["pos"], (5, 6, 7))
assert np.allclose(s["quat"], (1, 0, 0, 0)) and np.allclose(s["vel"], (.1, .2, .3)) and np.allclose(s["omega"], (.4, .5, .6))
assert rosio.unpack_state(b"junk") is None and rosio.unpack_state(b"\0" * 100) is None, "wrong-size packets are ignored"

c = np.cos(np.pi / 4)  # yaw 90 deg: world +y is the drone's forward
assert np.allclose(rosio.body_velocity((c, 0, 0, c), (0, 1, 0)), (1, 0, 0), atol=1e-9)
assert np.allclose(rosio.body_velocity((1, 0, 0, 0), (1, 2, 3)), (1, 2, 3))

# fake bridge: replies to the sender's address with a fixed command, like ros2_bridge.py
srv = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
srv.bind(("127.0.0.1", 0))
answer = [True]


def serve():
    srv.settimeout(0.2)
    while True:
        try:
            data, addr = srv.recvfrom(256)
        except socket.timeout:
            continue
        except OSError:
            return
        if answer[0] and rosio.unpack_state(data):
            srv.sendto(rosio.REPLY.pack(1, 2, 3, 4), addr)


threading.Thread(target=serve, daemon=True).start()
data = P(qpos=np.array([0, 0, 1, 1, 0, 0, 0.0]), qvel=np.zeros(6))
link = rosio.RosLink("127.0.0.1", srv.getsockname()[1])
assert not link.exchange(np.zeros(4), False, data).any() and not link.alive, "no reply yet = hover"
time.sleep(0.1)
assert np.allclose(link.exchange(np.zeros(4), False, data), (1, 2, 3, 4)) and link.alive
answer[0] = False
time.sleep(rosio.STALE + 0.2)
assert not link.exchange(np.zeros(4), False, data).any() and not link.alive, "silent bridge = hover"
srv.close()
print("ok")
