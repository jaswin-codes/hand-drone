"""Procedural New York course and a delivery-route flight through its streets: python test_city.py"""
import math

import numpy as np

import courses
from courses import PITCH, STREET
from drone import Drone, wrap

DT = 4 * 0.004

# ---- the generator
a = courses.city(7)
assert a == courses.city(7), "deterministic per seed"
assert [b[4] for b in a] != [b[4] for b in courses.city(8)], "another seed gives other heights"
assert len(a) == 4 * 4 * 4
assert all(10 <= b[4] <= 30 and b[4] * 2 == round(b[4] * 2) for b in a), "heights 10..30 in 0.5 steps"
assert all(b[2] == b[3] == 6.5 for b in a)
for cx, cy, w, d, h in a:  # no footprint reaches into a street corridor
    for k in range(-2, 3):
        assert abs(cx - PITCH * k) - w / 2 >= STREET / 2 - 1e-9, (cx, k)
        assert abs(cy - PITCH * k) - d / 2 >= STREET / 2 - 1e-9, (cy, k)
for i, p in enumerate(a):  # lots in a block are separated by a 1 m alley, never overlapping
    for q in a[i + 1:]:
        assert abs(p[0] - q[0]) >= p[2] + 1 - 1e-9 or abs(p[1] - q[1]) >= p[3] + 1 - 1e-9 or math.hypot(p[0] - q[0], p[1] - q[1]) > 14


def in_open(x, y, margin=2.0):
    return all(abs(x - cx) > w / 2 + margin or abs(y - cy) > d / 2 + margin for cx, cy, w, d, h in a)


# ---- the course file
c = courses.load("newyork")
assert "city" in c and len(c["buildings"]) == 64 and c["buildings"] == a and c["gates"] == []
assert in_open(*c["start"]) and in_open(*c["pads"]["restaurant"]) and in_open(*c["pads"]["customer"])
assert "buildings" not in courses.load("loop"), "courses without a city are untouched"
Drone(course=c)  # the scene loads in MuJoCo

# ---- flight: start -> restaurant -> customer along street centrelines, never touching a building
drone, hit, t = Drone(course=c, hover_height=1.5), False, 0.0
route = [c["pads"]["restaurant"], [-20, 20], c["pads"]["customer"]]
leg = 0
while t < 150 and leg < len(route):
    d = np.array(route[leg]) - drone.pos[:2]
    err = wrap(math.atan2(d[1], d[0]) - drone.yaw)
    cmd = (1.2 if abs(err) < 0.4 else 0.2, 0, float(np.clip(1.5 - drone.pos[2], -0.5, 0.5)), float(np.clip(2 * err, -1.5, 1.5)))
    drone.advance(cmd, DT)
    t += DT
    hit = hit or drone.touching()
    if np.hypot(*d) < (1.5 if leg == 1 else 0.8):  # pads count within 0.8 m (< 1 m); the street corner is cut at 1.5 m
        leg += 1
assert not hit, "drone touched a building"
assert leg == len(route), f"stuck at waypoint {leg}, pos {drone.pos.round(2)}"
print("ok city: delivery route flown in %.1f s" % t)
