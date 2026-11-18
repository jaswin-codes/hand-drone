"""Delivery shift: spots, order generation, pacing, clock, scoring (synthetic frames, no physics): python test_shift.py"""
import courses
from courses import PITCH
from delivery import Shift, SHIFT, ZONE_R, TIP

DT = 0.1
SLOW, FAST = (0.1, 0, 0), (3.0, 0, 0)
c = courses.load("newyork")
REST, CUST = c["pads"]["restaurant"], c["pads"]["customer"]


def run(s, n, pos, vel=SLOW, tilt=0.0, hit=False):
    return [e for e in (s.update(pos, vel, tilt, hit) for _ in range(n)) if e]


def at(p, z=0.5):
    return (p[0], p[1], z)


def dist(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


# ---- spots
s = Shift(DT, c, seed=1)
assert s.spots == Shift(DT, c, seed=2).spots and len(s.spots) > 5
for x, y in s.spots:
    for cx, cy, w, d, _ in c["buildings"]:
        assert abs(x - cx) > w / 2 + ZONE_R or abs(y - cy) > d / 2 + ZONE_R, (x, y)

# ---- orders: first = course pads and pace; deterministic; constraints
d0 = dist(REST, CUST)
assert list(s.order.pads["restaurant"]) == REST and s.order.par == c["par"] and abs(s.order.limit - c["limit"]) < 1e-9


def orders(seed, n=30):
    s, out = Shift(DT, c, seed=seed), []
    for _ in range(n):
        p = s.order.pads
        out.append((list(p["restaurant"]), list(p["customer"]), s.order.par, s.order.limit))
        run(s, 10, at(p["restaurant"]))
        run(s, 10, at(p["customer"]))
    return out, s


a, sa = orders(5)
assert a == orders(5)[0] and a != orders(6)[0], "deterministic per seed"
assert sa.orders == 30
for i, (r, cu, par, lim) in enumerate(a):
    assert r != cu and dist(r, cu) >= 2 * PITCH or i == 0
    assert abs(par - c["par"] / d0 * dist(r, cu)) < 1e-9 and abs(lim - c["limit"] / d0 * dist(r, cu)) < 1e-9
    if i:
        assert r != a[i - 1][1], "next restaurant is not the last customer"

# ---- negatives and the clock
s = Shift(DT, c, seed=1)
assert run(s, 50, at(CUST)) == [] and s.order.state == "pickup", "customer pad does nothing during pickup"
assert run(s, 50, at(REST), FAST) == [] and s.order.state == "pickup", "too fast over the pad"
assert s.left is None and "5:00" in s.hud()[0], "clock not running before first pickup"
assert run(s, 10, at(REST)) == ["pickup"] and s.left == SHIFT
run(s, 10, (10, 0, 2))
assert abs(s.left - (SHIFT - 1.0)) < 1e-6

# ---- delivered order adds stars and tips, starts a new one
first = s.order
assert run(s, 10, at(CUST)) == ["delivered"] and s.order is not first and s.orders == 1
assert s.stars >= 1 and s.tips == round(TIP * s.last["score"], 2) > 0
assert s.order.state == "pickup" and any("Last order" in h for h in s.hud())
run(s, 50, (10, 0, 2))
assert not any("Last order" in h for h in s.hud()), "last-order line expires"

# ---- failed order: 0 stars, no tip, next order
s = Shift(DT, c, seed=1)
run(s, 10, at(REST))
stars, tips, first = s.stars, s.tips, s.order
assert "failed" in run(s, 30, (10, 0, 2), tilt=3.0)
assert s.stars == stars and s.tips == tips == 0 and s.orders == 0 and s.order is not first and s.order.state == "pickup"
assert any("FAILED" in h for h in s.hud())

# ---- shift end
s = Shift(DT, c, seed=1)
run(s, 10, at(REST))
evs = run(s, int(SHIFT / DT) - 1, (10, 0, 2))
assert "over" not in evs and not s.finished
assert run(s, 5, (10, 0, 2)) == ["over"] and s.finished, "'over' once"
assert run(s, 20, at(CUST)) == [] and s.orders == 0 and s.stars == 0, "abandoned order is not counted"
assert s.hud()[0].startswith("SHIFT OVER") and "r = new shift" in s.hud()[0]

# ---- reset
s.reset()
assert not s.finished and s.left is None and s.orders == s.stars == 0 and s.tips == 0 and s.last is None
assert list(s.order.pads["restaurant"]) == REST and s.order.state == "pickup"
for _ in range(3):
    assert "retry" not in " ".join(s.hud())
run(s, 10, at(REST))
run(s, 10, at(CUST))
assert "retry" not in " ".join(s.hud())
print("ok shift")
