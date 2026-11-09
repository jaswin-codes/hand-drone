"""Headless flight checks: python test_drone.py"""
import math

import numpy as np

from drone import Drone, wrap

d = Drone(hover_height=1.0)

d.advance((0, 0, 0, 0), 6)
assert abs(d.pos[2] - 1.0) < 0.05, f"takeoff/hover z={d.pos[2]:.3f}"
assert np.linalg.norm(d.pos[:2]) < 0.1, f"drift {d.pos[:2]}"

d.advance((1, 0, 0, 0), 3)
assert d.pos[0] > 1.5 and abs(d.pos[1]) < 0.3, f"forward flight {d.pos}"
assert abs(d.pos[2] - 1.0) < 0.15, f"altitude lost in forward flight z={d.pos[2]:.3f}"

d.advance((0, 0, 0, 0), 3)
assert np.linalg.norm(d.data.qvel[:3]) < 0.1, f"did not stop, v={d.data.qvel[:3]}"

d.advance((0, 0, 0, 1), 1.5)
d.advance((0, 0, 0, 0), 2)
assert abs(wrap(d.yaw - 1.5)) < 0.2, f"yaw={d.yaw:.2f}"

x0, y0 = d.pos[:2].copy()
d.advance((1, 0, 0, 0), 2)  # must follow the new heading, not world +x
heading = math.atan2(d.pos[1] - y0, d.pos[0] - x0)
assert abs(wrap(heading - d.yaw)) < 0.3, f"moved {heading:.2f} rad, heading {d.yaw:.2f}"

d.advance((0, 0, 0, 0), 3)
x0, y0 = d.pos[:2].copy()
d.advance((0, 1, 0, 0), 2)  # strafe left = 90 deg CCW of heading
strafe = math.atan2(d.pos[1] - y0, d.pos[0] - x0)
assert abs(wrap(strafe - d.yaw - math.pi / 2)) < 0.3, f"strafe {strafe:.2f}, heading {d.yaw:.2f}"
d2 = Drone(); d2.advance((0, 0, 1, 0), 2)
assert d2.pos[2] > 1.8, f"climb z={d2.pos[2]:.2f}"
print("ok", d.pos.round(2), round(d.yaw, 2))

g = Drone(landed=True)  # starts on the ground and ignores sticks until takeoff
g.advance((1, 0, 1, 1), 2)
assert g.pos[2] < 0.1 and np.linalg.norm(g.pos[:2]) < 0.05 and not g.flying, f"moved while landed {g.pos}"
g.takeoff()
g.advance((0, 0, 0, 0), 5)
assert abs(g.pos[2] - 1.0) < 0.05 and g.flying, f"takeoff z={g.pos[2]:.2f}"
g.land()
g.advance((1, 0, 1, 0), 5)  # sticks ignored while landing
assert g.pos[2] < 0.1 and not g.flying and np.linalg.norm(g.pos[:2]) < 0.3, f"landing z={g.pos[2]:.2f} {g.pos}"
print("ok landed/takeoff/land")
