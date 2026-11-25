"""Course files (courses/<name>.json): load, validate, save. JSON is user-edited, so validate() is the trust boundary.
Schema: gates [[x,y,z],..], laps (0 = point to point, N = circuit flown N times), optional buildings [[cx,cy,w,d,h],..],
start [x,y], ceiling, pads {restaurant,customer} (= delivery course), par, limit, city {seed}."""
import hashlib
import json
import math
import os
import random
import re

HERE = os.path.dirname(os.path.abspath(__file__))
DIR = os.path.join(HERE, "courses")
NAME = re.compile(r"[a-z0-9_-]{1,32}")


def _num(v, what, positive=False):
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ValueError(f"{what} must be a number")
    try:
        v = float(v)
    except OverflowError:
        raise ValueError(f"{what} is too large") from None
    if not math.isfinite(v) or (positive and v <= 0):
        raise ValueError(f"{what} must be a finite number" + (" > 0" if positive else ""))
    return v


def _vec(v, n, what, positive=()):
    if not isinstance(v, (list, tuple)) or len(v) != n:
        raise ValueError(f"{what} must be a list of {n} numbers")
    return [_num(x, what, i in positive) for i, x in enumerate(v)]


def validate(c):
    """Return a normalised copy of course dict c, or raise ValueError."""
    if not isinstance(c, dict):
        raise ValueError("course must be an object")
    laps = c.get("laps", 0)
    if isinstance(laps, bool) or not isinstance(laps, int) or laps < 0 or laps > 99:
        raise ValueError("laps must be an integer from 0 to 99")
    # shortcut: start, pads and gates are not checked against the buildings; the editor lets you place them inside one
    gates = c.get("gates", [])
    if not isinstance(gates, (list, tuple)):
        raise ValueError("gates must be a list")
    out = {"gates": [_vec(g, 3, "gate", positive=(2,)) for g in gates], "laps": laps}
    if len(out["gates"]) < 2 and ("pads" not in c or laps):
        raise ValueError("a course needs at least 2 gates")
    if "buildings" in c:
        if not isinstance(c["buildings"], (list, tuple)):
            raise ValueError("buildings must be a list")
        out["buildings"] = [_vec(b, 5, "building", positive=(2, 3, 4)) for b in c["buildings"]]
    if "start" in c:
        out["start"] = _vec(c["start"], 2, "start")
    if "medals" in c:
        m = c["medals"]
        if not isinstance(m, (list, tuple)) or len(m) != 3:
            raise ValueError("medals must be [gold, silver, bronze] seconds")
        m = [_num(v, "medal time", positive=True) for v in m]
        if not m[0] < m[1] < m[2]:
            raise ValueError("medal times must rise: gold < silver < bronze")
        out["medals"] = m
    for k in ("ceiling", "par", "limit"):
        if k in c:
            out[k] = _num(c[k], k, positive=True)
    if "pads" in c:
        p = c["pads"]
        if not isinstance(p, dict):
            raise ValueError("pads must be an object")
        out["pads"] = {k: _vec(p.get(k), 2, "pad " + k) for k in ("restaurant", "customer")}
    if "city" in c:
        s = c["city"].get("seed") if isinstance(c["city"], dict) else None
        if isinstance(s, bool) or not isinstance(s, int):
            raise ValueError("city must be {\"seed\": int}")
        out["city"] = {"seed": s}
    return out


def _path(name):
    if not isinstance(name, str) or not NAME.fullmatch(name):
        raise ValueError("course name must be 1-32 chars of a-z 0-9 _ -")
    return os.path.join(DIR, name + ".json")


PITCH, STREET, BLOCK, LOT = 20.0, 6.0, 14.0, 6.5  # street spacing, street width, block side, lot side (m); 2 lots + 1 m alley = a block


def city(seed):
    """Stylised Manhattan: 4x4 blocks (centres (i+.5)*PITCH, i in -2..1) of 2x2 lots, random heights; streets stay clear."""
    rng = random.Random(seed)
    off = (BLOCK - LOT) / 2
    return [[(i + .5) * PITCH + sx * off, (j + .5) * PITCH + sy * off, LOT, LOT, round(rng.uniform(10, 30) * 2) / 2]
            for i in range(-2, 2) for j in range(-2, 2) for sx in (-1, 1) for sy in (-1, 1)]


def load(name):
    with open(_path(name)) as f:
        c = validate(json.load(f))
    if "city" in c:
        c["buildings"] = city(c["city"]["seed"]) + c.get("buildings", [])
    c["name"] = name
    return c


def names():
    return sorted(f[:-5] for f in os.listdir(DIR) if f.endswith(".json") and NAME.fullmatch(f[:-5]))


def save(name, course):
    c, path = validate(course), _path(name)
    os.makedirs(DIR, exist_ok=True)
    with open(path, "w") as f:
        json.dump(c, f, indent=1)


def best_file(course):
    """Best run / ghost file for this course; editing the gates or laps gives a fresh one."""
    h = hashlib.md5(json.dumps([course["gates"], course["laps"]]).encode()).hexdigest()[:8]
    return os.path.join(HERE, "best_%s_%s.json" % (course.get("name", "course"), h))
