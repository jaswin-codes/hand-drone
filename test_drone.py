"""Headless flight checks: python test_drone.py"""
import math

import numpy as np

from drone import Drone, euler, wrap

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

# ---- 360 spin and flips: one full turn, back to level hover, never hit the floor
def turn_tracker(d, axis, sign, seconds=4.0):
    """Fly `seconds`, return (total angle turned about the body axis, min z, max |tilt| at the end)."""
    total, zmin = 0.0, 9.0
    for _ in range(int(seconds / 0.016)):
        before = d.yaw
        d.advance((0, 0, 0, 0), 0.016)
        total += wrap(d.yaw - before) if axis == 2 else sign * d.data.qvel[3 + axis] * 0.016
        zmin = min(zmin, d.pos[2])
    return total, zmin

s = Drone(); s.advance((0, 0, 0, 0), 4)
s.spin()
total, zmin = turn_tracker(s, 2, 1, 5)
assert abs(total - 2 * math.pi) < 0.3 and abs(wrap(s.yaw)) < 0.05, f"spin turned {total:.2f} rad, ended at yaw {s.yaw:.2f}"
assert abs(s.pos[2] - 1.0) < 0.05 and np.linalg.norm(s.pos[:2]) < 0.1, f"spin drifted {s.pos}"
s.spin(-1)
total, _ = turn_tracker(s, 2, -1, 5)
assert abs(total + 2 * math.pi) < 0.3, f"clockwise spin turned {total:.2f} rad"

for name, axis, sign in (("front", 1, 1), ("back", 1, -1), ("left", 0, -1), ("right", 0, 1)):
    f = Drone(); f.advance((0, 0, 0, 0), 4)
    f.flip(axis, sign)
    assert f.busy, f"{name} flip did not start"
    total, zmin = turn_tracker(f, axis, sign)
    roll, pitch, _ = euler(f.data.qpos[3:7])
    assert abs(total - 2 * math.pi) < 0.8, f"{name} flip turned {total:.2f} rad"
    assert abs(roll) < 0.05 and abs(pitch) < 0.05 and not f.busy, f"{name} flip did not end level: roll {roll:.2f} pitch {pitch:.2f}"
    assert zmin > 0.5 and abs(f.pos[2] - 1.0) < 0.1, f"{name} flip lost height: min z {zmin:.2f}, end {f.pos[2]:.2f}"
    assert np.linalg.norm(f.pos[:2]) < 1.5 and np.linalg.norm(f.data.qvel[:3]) < 0.1, f"{name} flip drifted {f.pos}"

g = Drone(landed=True)  # not while grounded, not too low, not twice at once
g.flip(1, 1); g.spin()
assert not g.busy, "flip/spin must be ignored while landed"
g.takeoff(); g.advance((0, 0, 0, 0), 5)
low = Drone(hover_height=0.4); low.advance((0, 0, 0, 0), 4); low.flip(1, 1)
assert not low.busy, "flip needs FLIP_MIN_Z of height"
g.flip(1, 1); first = list(g.maneuver); g.flip(0, 1); g.spin()
assert g.maneuver == first and g.spin_left == 0, "a second maneuver must not start mid-flip"
print("ok spin and flips")

for name, axis, sign in (("front", 1, 1), ("left", 0, -1)):  # flipping out of 1.5 m/s flight brakes to level first
    m = Drone(); m.advance((0, 0, 0, 0), 3); m.advance((1.5, 0, 0, 0), 1.0)
    m.flip(axis, sign)
    zmin = 9.0
    for _ in range(int(7 / 0.016)):
        m.advance((0, 0, 0, 0), 0.016)
        zmin = min(zmin, m.pos[2])
    roll, pitch, _ = euler(m.data.qpos[3:7])
    assert not m.busy and abs(roll) < 0.05 and abs(pitch) < 0.05 and zmin > 0.4 and abs(m.pos[2] - 1.0) < 0.1, \
        f"{name} flip from speed: zmin {zmin:.2f} z {m.pos[2]:.2f} roll {roll:.2f} pitch {pitch:.2f} busy {m.busy}"
    assert np.linalg.norm(m.data.qvel[:3]) < 0.1, f"{name} flip from speed did not settle: {m.data.qvel[:3]}"
print("ok flips from speed")
