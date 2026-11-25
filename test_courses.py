"""Course file loading and validation: python test_courses.py"""
import copy
import json
import os
import shutil
import tempfile

import courses

good = {"gates": [[0, 0, 1], [3, 0, 1.2]], "laps": 2, "buildings": [[1, 1, 0.5, 0.5, 2]], "start": [0, 1], "ceiling": 5,
        "par": 20, "limit": 60, "city": {"seed": 7}, "extra": "ignored"}
v = courses.validate(good)
assert v["gates"] == [[0, 0, 1], [3, 0, 1.2]] and v["laps"] == 2 and v["city"] == {"seed": 7} and "extra" not in v
assert courses.validate({"gates": [[0, 0, 1], [1, 0, 1]]})["laps"] == 0, "laps defaults to 0"
assert "buildings" not in courses.validate({"gates": [[0, 0, 1], [1, 0, 1]]})
pads = {"pads": {"restaurant": [0, 0], "customer": [5, 5]}}
assert courses.validate(pads)["gates"] == [] and courses.validate({**pads, "gates": []})["pads"]["customer"] == [5, 5], "delivery needs no gates"
good_before = copy.deepcopy(good)
assert good == good_before, "validate must not mutate its input"


def bad(**kw):
    c = {**good, **kw}
    for k in [k for k, x in c.items() if x is ...]:
        del c[k]
    try:
        courses.validate(c)
    except ValueError:
        return
    raise AssertionError(f"accepted {kw}")


for junk in (None, [], "x", 5, [[0, 0, 1], [1, 0, 1]]):
    try:
        courses.validate(junk)
        raise AssertionError(f"accepted {junk!r}")
    except ValueError:
        pass
nan, inf = float("nan"), float("inf")
bad(gates=...)  # no gates, no pads
# medals: [gold, silver, bronze] seconds, strictly rising, all > 0
assert courses.validate({**good, "medals": [10, 15, 20.5]})["medals"] == [10, 15, 20.5]
assert "medals" not in courses.validate(good), "medals are optional"
for m in ([10, 15], [10, 15, 20, 25], [15, 10, 20], [10, 10, 20], [0, 5, 9], [-1, 5, 9], [10, nan, 20], [10, 15, inf], ["10", 15, 20], [True, 15, 20], 10, None):
    bad(medals=m)
assert courses.load("classic")["medals"] and courses.load("loop")["medals"], "the race courses ship with medal times"
bad(gates=[])
bad(gates=[[0, 0, 1]])  # one gate
bad(gates="abc")
bad(gates=[[0, 0], [1, 0, 1]])
bad(gates=[[0, 0, 1, 2], [1, 0, 1]])
bad(gates=[[0, 0, "1"], [1, 0, 1]])
bad(gates=[[0, 0, True], [1, 0, 1]])
bad(gates=[[0, 0, nan], [1, 0, 1]])
bad(gates=[[inf, 0, 1], [1, 0, 1]])
bad(gates=[[0, 0, -1], [1, 0, 1]])
bad(gates=[[0, 10 ** 400, 1], [1, 0, 1]])
bad(gates=[5, 6])
bad(laps=-1)
bad(laps=True)
bad(laps=100)
bad(laps=1.5)
bad(laps="3")
bad(buildings=[[0, 0, 1, 1]])
bad(buildings=[[0, 0, 0, 1, 1]])
bad(buildings=[[0, 0, 1, 1, -2]])
bad(buildings=[[0, nan, 1, 1, 1]])
bad(buildings="x")
bad(start=[0])
bad(start=[0, inf])
bad(ceiling=0)
bad(ceiling=True)
bad(ceiling=nan)
bad(par=-3)
bad(limit="60")
bad(city={"seed": 1.5})
bad(city={"seed": True})
bad(city=3)
bad(city={})
bad(pads=[1, 2])
bad(pads={"restaurant": [0, 0]})
bad(pads={"restaurant": [0, 0], "customer": [nan, 1]})
bad(pads={"restaurant": [0, 0, 0], "customer": [1, 1]})
bad(gates=[[0, 0, 1]], pads=pads["pads"], laps=2)  # a circuit still needs 2 gates

# ---- names and files
for name in ("../x", "..", "A b", "a/b", "a\\b", "", "x" * 33, "classic.json", None):
    try:
        courses.load(name)
        raise AssertionError(f"accepted name {name!r}")
    except ValueError:
        pass
try:
    courses.load("no-such-course")
    raise AssertionError("missing file")
except FileNotFoundError:
    pass
classic, loop = courses.load("classic"), courses.load("loop")
assert classic["name"] == "classic" and len(classic["gates"]) == 5 and classic["laps"] == 0 and len(classic["buildings"]) == 4
assert loop["laps"] == 3 and len(loop["gates"]) == 6 and "buildings" not in loop
assert {"classic", "loop"} <= set(courses.names())

real = courses.DIR
courses.DIR = tmp = tempfile.mkdtemp()  # never write into the real courses/ folder
try:
    courses.save("mine", good)
    assert courses.names() == ["mine"]
    m = courses.load("mine")  # a city is expanded on load, ahead of the explicit buildings
    assert m["buildings"] == courses.city(7) + [[1, 1, 0.5, 0.5, 2]] and len(m["buildings"]) == 65
    assert {**m, "buildings": None} == {**courses.validate(good), "name": "mine", "buildings": None}
    assert json.load(open(os.path.join(tmp, "mine.json")))["laps"] == 2
    try:
        courses.save("mine2", {"gates": []})
        raise AssertionError("saved an invalid course")
    except ValueError:
        assert courses.names() == ["mine"]
    try:
        courses.save("../evil", good)
        raise AssertionError("saved outside the folder")
    except ValueError:
        pass
    open(os.path.join(tmp, "broken.json"), "w").write("{not json")
    try:
        courses.load("broken")
        raise AssertionError("loaded broken json")
    except ValueError:
        pass
    open(os.path.join(tmp, "nan.json"), "w").write('{"gates": [[0, 0, NaN], [1, 0, 1]]}')
    try:
        courses.load("nan")
        raise AssertionError("loaded NaN")
    except ValueError:
        pass
finally:
    courses.DIR = real
    shutil.rmtree(tmp, ignore_errors=True)
assert os.path.isdir(real) and "mine" not in courses.names()

# ---- best file follows the gates and laps
a = courses.best_file(classic)
assert os.path.dirname(a) == courses.HERE and os.path.basename(a).startswith("best_classic_") and a.endswith(".json")
assert a == courses.best_file(courses.load("classic")), "stable for the same course"
moved = {**classic, "gates": [[3.5] + classic["gates"][0][1:]] + classic["gates"][1:]}
assert courses.best_file(moved) != a, "editing a gate starts a fresh best"
assert courses.best_file({**classic, "laps": 1}) != a, "changing laps starts a fresh best"
assert courses.best_file({**classic, "buildings": []}) == a, "scenery does not affect the best"
print("ok courses")
