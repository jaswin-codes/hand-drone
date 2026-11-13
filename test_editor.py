"""Course editor logic and rendering: python test_editor.py"""
import json
import os
import shutil
import tempfile

import numpy as np

import courses
import editor
from editor import Editor, to_px, to_world

# ---- coordinates
assert to_px(0, 0) == (400, 400)
assert to_px(0, 10)[1] < to_px(0, 0)[1], "higher y is smaller pixel y"
assert to_px(10, 0)[0] > to_px(0, 0)[0]
for x in (-20, -3.5, 0, 0.5, 7, 39.5):
    for y in (-39.5, -1, 0, 2.5, 20):
        assert to_world(*to_px(x, y)) == (x, y)
assert to_world(403, 397) == (0.5, 0.5), "rounds to 0.5 m"


def new():
    return Editor({"gates": [], "laps": 0}, "t")


def at(x, y):
    return to_px(x, y)


# ---- gates, height
e = new()
e.click(*at(5, 5))
e.height = 2.0
e.click(*at(10, 5))
assert e.course["gates"] == [[5, 5, 1.2], [10, 5, 2.0]]
e = new()
for _ in range(20):
    e.bump(1)
assert e.height == 3
for _ in range(20):
    e.bump(-1)
assert e.height == 0.6 and e.bheight == 12
e.mode = "building"
for _ in range(30):
    e.bump(1)
assert e.bheight == 40 and e.height == 0.6
for _ in range(30):
    e.bump(-1)
assert e.bheight == 2

# ---- buildings
e = new()
e.mode = "building"
e.click(*at(0, 0))
assert e.course.get("buildings", []) == [] and e.corner == (0, 0)
e.click(*at(6, 4))
assert e.course["buildings"] == [[3, 2, 6, 4, 12]] and e.corner is None
e.click(*at(10, 10))
e.click(*at(10, 15))  # zero width
assert len(e.course["buildings"]) == 1 and e.corner is None
e.click(*at(10, 10))
e.click(*at(10.5, 12))  # thin but real: widened to 1
assert e.course["buildings"][1][2:4] == [1, 2]

# ---- start, pads
e = new()
e.mode = "start"
e.click(*at(1, 2))
assert e.course["start"] == [1, 2]
e.mode = "restaurant"
e.click(*at(-5, 0))
assert e.course["pads"] == {"restaurant": [-5, 0]} and e.course["par"] == 60 and e.course["limit"] == 120
e.course["par"] = 30
e.mode = "customer"
e.click(*at(5, 0))
assert e.course["pads"]["customer"] == [5, 0] and e.course["par"] == 30, "existing par kept"

# ---- right click
e = new()
e.click(*at(0, 0))
e.click(*at(20, 0))
e.mode = "building"
e.click(*at(-10, -10))
e.click(*at(-6, -6))  # centre (-8, -8)
e.mode = "customer"
e.click(*at(0, 20))
e.right_click(*at(10, 10))  # far from everything
assert len(e.course["gates"]) == 2 and len(e.course["buildings"]) == 1 and "customer" in e.course["pads"]
e.right_click(*at(21, 1))
assert e.course["gates"] == [[0, 0, 1.2]]
e.right_click(*at(-8, -9))
assert e.course["buildings"] == []
e.right_click(*at(0, 19))
assert "pads" not in e.course
e.right_click(*at(0, 0))
e.right_click(*at(0, 0))  # nothing left: no-op
assert e.course["gates"] == []

# ---- undo
e = new()
e.undo()  # empty history
assert e.course == {"gates": [], "laps": 0}
e.click(*at(0, 0))
e.mode = "building"
e.click(*at(0, 0))
e.undo()  # cancels the pending corner only
assert e.corner is None and len(e.course["gates"]) == 1
e.click(*at(0, 0))
e.click(*at(4, 4))
e.mode = "start"
e.click(*at(1, 1))
e.mode = "restaurant"
e.click(*at(2, 2))
for key in ("pads", "start", "buildings"):
    assert key in e.course
    e.undo()
    assert not e.course.get(key), key
assert len(e.course["gates"]) == 1
e.undo()
assert e.course["gates"] == []
e.undo()
assert e.course["gates"] == []

# ---- laps
e = new()
e.toggle_laps()
assert e.course["laps"] == 3
e.toggle_laps()
assert e.course["laps"] == 0

# ---- save (never into the real courses/ folder)
real = courses.DIR
courses.DIR = tmp = tempfile.mkdtemp()
try:
    e = new()
    ok, msg = e.save()
    assert not ok and msg and courses.names() == []
    e.click(*at(0, 0))
    ok, msg = e.save()
    assert not ok and "2 gates" in msg and courses.names() == []
    e.click(*at(10, 0))
    e.click(*at(10, 10))
    e.toggle_laps()
    e.mode = "building"
    e.click(*at(-10, -10))
    e.click(*at(-5, -5))
    ok, msg = e.save()
    assert ok and courses.names() == ["t"], msg
    c = courses.load("t")
    assert c["gates"] == e.course["gates"] and c["laps"] == 3 and c["buildings"] == [[-7.5, -7.5, 5, 5, 12]]

    d = Editor({"gates": [], "laps": 0}, "d")  # delivery course
    d.mode = "restaurant"
    d.click(*at(0, 0))
    ok, msg = d.save()
    assert not ok and "customer" in msg and "d" not in courses.names()
    d.mode = "customer"
    d.click(*at(10, 10))
    ok, msg = d.save()
    assert ok and courses.load("d")["pads"] == {"restaurant": [0, 0], "customer": [10, 10]}

    json.dump({"gates": [[0, 0, 1], [5, 0, 1]], "city": {"seed": 3}, "buildings": [[1, 1, 2, 2, 5]]},
              open(os.path.join(tmp, "cty.json"), "w"))
    loaded = courses.load("cty")
    n = len(loaded["buildings"])
    assert n == 65
    e = Editor(loaded, "cty")
    assert "city" not in e.course
    assert e.save()[0]
    saved = json.load(open(os.path.join(tmp, "cty.json")))
    assert "city" not in saved and len(saved["buildings"]) == n
    assert len(courses.load("cty")["buildings"]) == n, "no duplicated buildings"
finally:
    courses.DIR = real
    shutil.rmtree(tmp, ignore_errors=True)
assert "t" not in courses.names()

# ---- render
e = new()
blank = e.render()
assert blank.shape == (800, 800, 3) and blank.dtype == np.uint8
e.click(*at(7.5, 3))
e.mode = "building"
e.click(*at(-20, -20))
e.click(*at(-10, -10))
img = e.render()
assert img.shape == (800, 800, 3) and img.dtype == np.uint8 and (img != blank).any()
gx, gy = at(7.5, 3)
assert (img[gy - 2:gy + 3, gx - 2:gx + 3] != blank[gy - 2:gy + 3, gx - 2:gx + 3]).any(), "gate drawn at its px"
bx, by = at(-15, -15)
assert (img[by, bx] != blank[by, bx]).any(), "building filled"
fx, fy = at(30, 30)
assert (img[fy - 2:fy + 3, fx - 2:fx + 3] == blank[fy - 2:fy + 3, fx - 2:fx + 3]).all(), "far away untouched"
e.toggle_laps()
e.mode = "gate"
e.click(*at(20, 20))
e.mode = "restaurant"
e.click(*at(-30, 30))
e.render()  # closed loop and pads render without error
print("ok editor")
