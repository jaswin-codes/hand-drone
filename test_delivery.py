"""Delivery mode: pure rules (zones, damage, rating, hud, draw) and flights through the New York course: python test_delivery.py"""
import math

import mujoco
import numpy as np

import courses
import delivery
from delivery import Delivery, damage, rate, HOLD, JERK_BAD, TILT_OK, ZONE_R
from drone import Drone, wrap

DT = 4 * 0.004
C = {"pads": {"restaurant": [0, 0], "customer": [20, 0]}, "par": 30, "limit": 60}
FAST, SLOW = (3.0, 0, 0), (0.1, 0, 0)


def run(d, n, pos, vel=SLOW, tilt=0.0, hit=False):
    """Feed n identical frames; returns the events seen."""
    return [e for e in (d.update(pos, vel, tilt, hit) for _ in range(n)) if e]


d0 = Delivery(0.1, C)
assert run(d0, 12, (0, 0, 1.0)) == ["pickup"], "hovering at the default hover height (1 m) must pick up"
# ---- zone rule at the restaurant
d = Delivery(0.1, C)
assert d.state == "pickup" and d.t is None and d.result is None and not d.finished and d.food == 100
assert run(d, 50, (0, 0, 0.5), FAST) == [] and d.state == "pickup", "a fast fly-over must not pick up"
assert run(d, 50, (0, 0, 2.0)) == [] and d.state == "pickup", "too high"
assert run(d, 50, (0, 0, 1.5)) == [] and d.state == "pickup", "z must be below 1.5 m"
assert run(d, 50, (1.6, 0, 0.5)) == [] and d.state == "pickup", "outside the radius"
assert run(d, 50, (0, 0, 0.5), (0.5, 0, 0)) == [] and d.state == "pickup", "speed must be below 0.5 m/s"
assert run(d, 50, (20, 0, 0.5)) == [] and d.state == "pickup", "the customer pad does nothing before pickup"
assert run(d, 9, (1.4, 0, 0.5)) == [] and d.hold > 0.85
assert run(d, 1, (1.6, 0, 0.5)) == [] and d.hold == 0, "leaving the zone resets the hold"
assert run(d, 9, (0, 0, 0.5)) == []
assert run(d, 1, (0, 0, 0.5), FAST) == [] and d.hold == 0, "speeding up resets the hold"
assert run(d, 9, (0, 0, 0.5)) == [] and d.t is None
assert run(d, 1, (0, 0, 0.5)) == ["pickup"] and d.state == "carry" and d.t == 0.0, "exactly 1 s of hover picks up; the clock starts"
assert run(d, 10, (0, 0, 0.5)) == [] and d.state == "carry" and abs(d.t - 1.0) < 1e-9, "the restaurant pad no longer counts"
assert run(d, 50, (20, 0, 0.5), FAST) == [] and d.state == "carry", "fast fly-over of the customer"
assert run(d, 50, (20, 0, 2.0)) == [] and d.state == "carry", "high over the customer"
assert run(d, 9, (20, 0, 0.5)) == [] and run(d, 1, (20, 0, 0.5)) == ["delivered"]
assert d.state == "delivered" and d.finished and d.result["stars"] >= 1 and d.result["reason"] == "delivered"
assert run(d, 20, (0, 0, 0.5), tilt=2.0, hit=True) == [] and d.state == "delivered", "finished stays finished"
d.reset()
assert d.state == "pickup" and d.t is None and d.result is None and d.food == 100 and d.hold == 0 and not d.finished

# ---- fail: out of time, food ruined
d = Delivery(0.1, C)
run(d, 10, (0, 0, 0.5))
assert d.state == "carry"
run(d, 598, (10, 0, 2))
assert d.state == "carry"  # t = 59.8
assert run(d, 5, (10, 0, 2)) == ["failed"] and d.result["reason"] == "too slow" and d.result["stars"] == 0 and d.result["score"] == 0
d = Delivery(0.1, C)
run(d, 10, (0, 0, 0.5))
assert run(d, 3, (10, 0, 2), hit=False, tilt=3.0) == [] and d.food < 100 and d.state == "carry"
assert "failed" in run(d, 20, (10, 0, 2), tilt=3.0) and d.result["reason"] == "food ruined" and d.food == 0 and d.result["stars"] == 0
d = Delivery(0.1, C)  # damage is only taken while carrying
run(d, 50, (10, 0, 2), tilt=3.0, hit=True)
assert d.food == 100 and d.state == "pickup"

# ---- damage()
assert damage(0.0, 0.0, False, 0.1) == 0 and damage(TILT_OK, 5, False, 0.1) == 0, "tilt up to TILT_OK is free"
assert abs(damage(TILT_OK + 0.1, 0, False, 0.1) - 0.6) < 1e-9, "60 per rad per second above TILT_OK"
assert damage(0.3, 0, False, 1 / 62) * 62 < 5, "hand-limit tilt costs a few points per second"
assert damage(0.0, 0.0, True, 0.1) == 15 and abs(damage(0.0, 1.0, True, 0.1) - 25) < 1e-9
assert damage(0.0, 3.0, True, 0.1) == 40 and damage(0.0, 50.0, True, 0.1) == 40, "a hit is capped at 40"
assert abs(damage(TILT_OK + 0.1, 1.0, True, 0.1) - 25.6) < 1e-9

# ---- a held contact is one hit; a new contact is another
d = Delivery(0.1, C)
run(d, 10, (0, 0, 0.5))
run(d, 5, (10, 0, 2), (1, 0, 0))
run(d, 1, (10, 0, 2), (1, 0, 0), hit=True)
assert abs(d.food - 75) < 1e-9, d.food  # 15 + 10 * 1 m/s
run(d, 10, (10, 0, 2), (0, 0, 0), hit=True)
assert abs(d.food - 75) < 1e-9, "a held contact counts once"
run(d, 1, (10, 0, 2), hit=False)
run(d, 1, (10, 0, 2), hit=True)
assert abs(d.food - 59) < 1e-9, "touching again is a new hit (15 + 10 * 0.1 m/s)"
d = Delivery(0.1, C)  # touching when the food is picked up is the same, still one hit
run(d, 9, (0, 0, 0.5), hit=True)
run(d, 1, (0, 0, 0.5), hit=True)
assert d.state == "carry" and d.food == 100, "a contact that began before pickup is not a new hit"

# ---- rate()
r = rate(30, 30, 60, 100, 0)
assert r["time_score"] == 1 and r["food_score"] == 1 and r["smooth_score"] == 1 and r["score"] == 1 and r["stars"] == 3
assert rate(10, 30, 60, 100, 0)["time_score"] == 1, "faster than par is no better"
assert rate(60, 30, 60, 100, 0)["time_score"] == 0 and rate(90, 30, 60, 100, 0)["time_score"] == 0
assert abs(rate(45, 30, 60, 100, 0)["time_score"] - 0.5) < 1e-9
assert rate(30, 30, 60, 0, 0)["food_score"] == 0 and rate(30, 30, 60, 100, 0)["food_score"] == 1
assert rate(30, 30, 60, 100, JERK_BAD)["smooth_score"] == 0 and rate(30, 30, 60, 100, 5 * JERK_BAD)["smooth_score"] == 0
assert abs(rate(30, 30, 60, 100, JERK_BAD / 2)["smooth_score"] - 0.5) < 1e-9
r = rate(60, 30, 60, 0, JERK_BAD)
assert r["score"] == 0 and r["stars"] == 1, "a delivered order is at least one star"
assert abs(rate(30, 30, 60, 100, JERK_BAD)["score"] - 0.75) < 1e-9 and rate(30, 30, 60, 100, JERK_BAD)["stars"] == 2
assert rate(30, 30, 60, 100, 0.2 * JERK_BAD)["stars"] == 3
assert rate(60, 30, 60, 100, JERK_BAD)["stars"] == 1 and rate(52, 30, 60, 100, 0)["stars"] == 2 and rate(60, 30, 60, 50, 0)["stars"] == 1

# ---- hud and draw
d = Delivery(0.1, C)
assert "orange pad" in d.hud()[0] and "hold" in d.hud()[0]
run(d, 4, (0, 0, 0.5))
assert "0.4 / 1.0" in d.hud()[0]
run(d, 6, (0, 0, 0.5))
assert "GREEN PAD" in d.hud()[0] and "0.0 / 60 s" in d.hud()[0] and "FOOD 100%" in d.hud()[0], d.hud()
run(d, 100, (10, 0, 2), (1, 0, 0), tilt=0.3)
assert "FOOD" in d.hud()[0] and "FOOD 100%" not in d.hud()[0]
run(d, 10, (20, 0, 0.5))
h = d.hud()[0]
assert h.startswith("DELIVERED ") and h.count("*") == d.result["stars"] >= 1 and "(r = retry)" in h and "smooth" in h and "food" in h, h
f = Delivery(0.1, C)
run(f, 10, (0, 0, 0.5))
run(f, 700, (10, 0, 2))
assert f.hud() == ["FAILED: too slow (r = retry)"], f.hud()


class Scn:
    ngeom = 99

    def __init__(self):
        self.geoms = [mujoco.MjvGeom() for _ in range(20)]


for setup, n in ((lambda d: None, 3), (lambda d: run(d, 10, (0, 0, 0.5)), 4), (lambda d: (run(d, 10, (0, 0, 0.5)), run(d, 10, (20, 0, 0.5))), 2)):
    d, s = Delivery(0.1, C), Scn()
    setup(d)
    d.draw(s)
    assert s.ngeom == n < 10, (d.state, s.ngeom)  # pad + grey pad + beam [+ food ball]; none lit once finished
d = Delivery(0.1, C)
s = Scn()
d.draw(s)
assert s.geoms[0].size[0] == ZONE_R and np.allclose(s.geoms[0].rgba[:3], (1, 0.55, 0.1)), "the restaurant pad is orange before pickup"

# ---- flights through New York with a waypoint-pursuit pilot
c = courses.load("newyork")
REST, CUST, CORNER = c["pads"]["restaurant"], c["pads"]["customer"], [-20, 20]


def cmd_to(drone, target, vmax, pad):
    """Velocity command towards target at up to vmax; on a pad leg slow down and come down below the zone ceiling."""
    d = np.array(target) - drone.pos[:2]
    dist = float(np.hypot(*d))
    err = wrap(math.atan2(d[1], d[0]) - drone.yaw)
    v = min(vmax, 0.5 * dist) if pad else vmax
    z = 0.6 if pad and dist < 5 else 1.5
    return (v if abs(err) < 0.4 else 0.2, 0, float(np.clip(z - drone.pos[2], -0.5, 0.5)), float(np.clip(2 * err, -1.5, 1.5)))


def deliver(vmax=2.0, hook=None, jitter=False, legs=(REST, CORNER, CUST), crash=False, limit=200):
    """Fly start -> restaurant (pickup) -> street corner -> customer. Returns (mission, drone, seconds, touched)."""
    drone, m, touched, t, picked = Drone(course=c, hover_height=1.5), Delivery(DT, c), False, 0.0, False
    leg, i = legs, 0
    while t < limit and not m.finished and not (crash and touched and m.state == "carry"):
        pad = i != 1
        cmd = cmd_to(drone, leg[i], vmax, pad)
        if jitter and m.state == "carry":
            cmd = (2.0 if int(m.t / 0.3) % 2 == 0 else -2.0, *cmd[1:])
        drone.advance(cmd, DT)
        t += DT
        touched = touched or drone.touching()
        ev = m.update(drone.pos, drone.vel, drone.tilt, drone.touching())
        if ev == "pickup":
            i = 1
        if i == 1 and math.hypot(*(np.array(CORNER) - drone.pos[:2])) < 1.5:
            i = 2
        if hook:
            hook(drone, m)
    return m, drone, t, touched


m, drone, t, touched = deliver()
print("clean flight: delivered in %.1f s, mission clock %.1f s, food %.1f, jerk %.1f, smooth %.2f, stars %s"
      % (t, m.t, m.food, m.jerk, m.result["smooth"], m.result["stars"]))
assert m.state == "delivered" and not touched and m.food >= 85 and m.result["stars"] >= 2, m.result
assert m.result["smooth"] >= 0.8 and m.result["time"] < c["par"], m.result
clean = m.food

# a flip while carrying shakes the food
flipped = []
m, drone, t, touched = deliver(hook=lambda dr, mi: (mi.state == "carry" and mi.t > 10 and not flipped and not dr.busy) and (flipped.append(1), dr.flip(1, 1)))
print("flip: food %.1f (clean %.1f)" % (m.food, clean))
assert flipped and m.food < clean - 15, (m.food, clean)

# steering the carried food into a building face is a hit
bx, by = min(c["buildings"], key=lambda b: math.hypot(b[0] - REST[0], b[1] - REST[1]))[:2]
m, drone, t, touched = deliver(legs=(REST, [bx, by], CUST), crash=True)
print("wall: food %.1f after %.1f s" % (m.food, m.t))
assert touched and m.state == "carry" and m.food < clean - 15 and m.food > 0, (touched, m.state, m.food)

# a jittery pilot (forward command flipping +-2 m/s every 0.3 s) is rough even if the food does not survive it
m, drone, t, touched = deliver(jitter=True)
print("jitter: jerk %.1f, smooth %.2f" % (m.jerk, rate(m.t, c["par"], c["limit"], m.food, m.jerk)["smooth_score"]))
assert rate(m.t, c["par"], c["limit"], m.food, m.jerk)["smooth_score"] <= 0.4, m.jerk
print("ok delivery")
