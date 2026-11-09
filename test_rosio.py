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

# fake bridge: replies to the sender's address with `reply[0]` (None = silent), like ros2_bridge.py
srv = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
srv.bind(("127.0.0.1", 0))
reply = [None]  # silent until a check turns it on
running = [True]


def serve():
    srv.settimeout(0.1)
    while running[0]:
        try:
            data, addr = srv.recvfrom(256)
        except socket.timeout:
            continue
        except OSError:
            return
        if reply[0] and rosio.unpack_state(data):
            srv.sendto(reply[0], addr)


server = threading.Thread(target=serve, daemon=True)  # daemon: a failing assert must not hang the run
server.start()
data = P(qpos=np.array([0, 0, 1, 1, 0, 0, 0.0]), qvel=np.zeros(6))
link = rosio.RosLink("127.0.0.1", srv.getsockname()[1])


def ask(link):
    link.exchange(np.zeros(4), False, data)
    time.sleep(0.15)
    return link.exchange(np.zeros(4), False, data)


assert not link.exchange(np.zeros(4), False, data).any() and not link.alive, "no reply yet = hover"
reply[0] = rosio.REPLY.pack(1, 2, 3, 4)
link.exchange(np.zeros(4), False, data)
time.sleep(0.15)
assert np.allclose(link.exchange(np.zeros(4), False, data), (1, 2, 3, 3)) and link.alive  # yaw 4 is clamped to the 3 rad/s limit
reply[0] = None
time.sleep(0.3)
link.exchange(np.zeros(4), False, data)  # drains any reply still in flight from before the bridge went silent
time.sleep(rosio.STALE + 0.2)
assert not link.exchange(np.zeros(4), False, data).any() and not link.alive, "silent bridge = hover"

# hostile replies: NaN/inf must never reach the physics, huge values are clamped, big datagrams must not crash
fresh = rosio.RosLink("127.0.0.1", srv.getsockname()[1])
for bad in ((float("nan"), 0, 0, 0), (0, float("inf"), 0, 0)):
    reply[0] = rosio.REPLY.pack(*bad)
    assert not ask(fresh).any() and not fresh.alive, f"non-finite command {bad} accepted"
reply[0] = rosio.REPLY.pack(100, -100, 100, -100)
assert np.allclose(ask(fresh), (5, -5, 3, -3)), "huge command must be clamped"
reply[0] = b"x" * 300  # bigger than the old recv buffer: Windows raised OSError 10040
ask(fresh)
running[0] = False
server.join()  # stop the server thread before exit (a daemon thread in recvfrom crashed interpreter shutdown)
srv.close()
print("ok")
