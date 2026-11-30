"""Race logic, rendering and course-flyability checks: python test_game.py"""
import json
import math
import os
import tempfile

import mujoco
import numpy as np

import courses
import game
from drone import Drone, wrap
from game import Race, crossed

DT = 4 * 0.004
G, YAW = np.array([3.0, 0, 1.2]), 0.0

# ---- crossing: right way, inside the opening, even if one step skips right over the plane
assert crossed((2.9, 0, 1.2), (3.1, 0, 1.2), G, YAW)
assert crossed((2.0, 0.3, 1.2), (4.0, -0.3, 1.3), G, YAW), "fast step through the plane"
assert not crossed((3.1, 0, 1.2), (2.9, 0, 1.2), G, YAW), "backwards through the gate"
assert not crossed((2.9, 1.0, 1.2), (3.1, 1.0, 1.2), G, YAW), "beside the gate"
assert not crossed((2.9, 0, 2.1), (3.1, 0, 2.1), G, YAW), "above the gate"
assert not crossed((2.9, 0, 0.3), (3.1, 0, 0.3), G, YAW), "below the gate"
assert not crossed((2.0, 0, 1.2), (2.9, 0, 1.2), G, YAW), "short of the gate"
g90 = (0.0, 3.0, 1.2)  # a gate facing +y
assert crossed((0, 2.9, 1.2), (0, 3.1, 1.2), g90, math.pi / 2) and not crossed((2.9, 3, 1.2), (3.1, 3, 1.2), g90, math.pi / 2)

# ---- race sequencing, timing, best run, ghost
tmp = os.path.join(tempfile.mkdtemp(), "best.json")
course = [(3, 0, 1.2), (6, 0, 1.2), (9, 0, 1.2)]


def through(race, i):
    x = course[i][0]
    return race.update((x - 0.05, 0, 1.2), (x + 0.05, 0, 1.2))


def idle(race, n):
    for _ in range(n):
        race.update((1, 0, 1.2), (1, 0, 1.2))


r = Race(DT, course, tmp)
assert r.best is None and r.ghost() is None and "gate 1" in r.hud()[0]
assert through(r, 1) is None and r.next == 0 and r.t is None, "gates out of order must not count"
assert through(r, 0) == "start" and r.t == 0 and r.next == 1
idle(r, 100)
assert through(r, 2) is None and r.next == 1, "skipping a gate must not count"
assert through(r, 1) == "gate" and r.next == 2
idle(r, 50)
assert through(r, 2) == "finish" and r.finished and r.new_best
assert abs(r.t - DT * 153) < 1e-6, f"timer {r.t}"  # frames after start: 100 idle + 1 skipped + 1 gate + 50 idle + 1 finish
assert json.load(open(tmp))["time"] == r.t, "best run saved"
assert through(r, 0) is None, "finished race ignores everything until reset"

r2 = Race(DT, course, tmp)  # new session loads the saved best and replays it as a ghost
assert abs(r2.best["time"] - r.t) < 1e-9 and r2.ghost() is None
through(r2, 0)
idle(r2, 10)
assert np.allclose(r2.ghost(), r2.best["traj"][10]), "ghost follows the best run"
idle(r2, 400)
through(r2, 1), through(r2, 2)
assert r2.finished and not r2.new_best and "NEW BEST" not in r2.hud()[0], "slower run keeps the old best"
assert abs(Race(DT, course, tmp).best["time"] - r.t) < 1e-9, "slower run must not overwrite the best file"

r2.reset()
through(r2, 0)
assert through(r2, 1) == "gate" and through(r2, 2) == "finish" and r2.new_best and r2.t < r.t, "faster run replaces best"

bad_traj = '{"time": 5, "dt": %s, "traj": %%s}' % DT
for junk in ("not json", '{"time": 1}', '{"time": "x", "dt": 0.016, "traj": []}', "[]",
             bad_traj % '"abcdef"', bad_traj % "[[0,0],[1,1]]", bad_traj % "[[0,0,0],[1,1]]", bad_traj % "[[0,0,0],[1,1,\"x\"]]",
             bad_traj % "[[0,0,0],[1,1,1e999]]", bad_traj % "[[0,0,0]]", bad_traj % "5"):
    open(tmp, "w").write(junk)
    assert Race(DT, course, tmp).best is None, f"corrupt best file must be ignored: {junk!r}"
assert Race(DT, course, tmp + ".missing").best is None
open(tmp, "w").write(bad_traj % "[[0,0,0],[1,1,1]]")
r3 = Race(DT, course, tmp)  # a well-formed file loads
assert r3.best is not None and r3.best["traj"] == [[0, 0, 0], [1, 1, 1]]
unwritable = Race(DT, course, os.path.dirname(tmp))  # a directory can't be opened for writing
through(unwritable, 0), through(unwritable, 1)
assert through(unwritable, 2) == "finish" and unwritable.new_best, "finish must survive a save failure"
open(tmp, "w").write(json.dumps({"time": 5, "dt": 0.5, "traj": [[0, 0, 0]] * 5}))
assert Race(DT, course, tmp).best is None, "best recorded at another tick rate is not replayable"

# ---- drawing: gates + ghost land in a viewer scene
model = Drone().model
scn = mujoco.MjvScene(model, maxgeom=100)
race = Race(DT, game.COURSE, tmp + ".none")
game.draw(scn, race)
assert scn.ngeom == 4 * len(game.COURSE)
race.best = {"time": 9.0, "dt": DT, "traj": [[1, 1, 1], [2, 2, 2]]}
race.t = 0.0
game.draw(scn, race)
assert scn.ngeom == 4 * len(game.COURSE) + 1, "ghost drawn"
# ---- lap mode: gate 0 is the lap line; start, 1, 2, 0 (lap 1), 1, 2, 0 (lap 2 = finish)
assert game.gate_yaws([(0, 0, 1), (1, 0, 1), (1, 1, 1)]) == game.gate_yaws([(0, 0, 1), (1, 0, 1), (1, 1, 1)], closed=False)
assert abs(game.gate_yaws([(0, 0, 1), (1, 0, 1), (1, 1, 1)], True)[2] - math.atan2(-1, -1)) < 1e-9, "last gate faces gate 0"
tmp2 = os.path.join(tempfile.mkdtemp(), "lap.json")
tri = [(3, 0, 1.2), (6, 0, 1.2), (4.5, 3, 1.2)]  # a circuit: the last gate faces gate 0, so no collinear gates


def cross(race, i):  # cross gate i along its own facing direction
    c, y = race.course[i], race.yaws[i]
    d = 0.05 * np.array([math.cos(y), math.sin(y), 0])
    return race.update(c - d, c + d)


lr = Race(DT, tri, tmp2, 2)
assert lr.seq == [0, 1, 2, 0, 1, 2, 0] and "gate 1" in lr.hud()[0] and lr.gate == 0
assert cross(lr, 1) is None and cross(lr, 2) is None and lr.t is None, "only gate 0 starts a lap race"
assert cross(lr, 0) == "start" and lr.t == 0 and lr.next == 1 and lr.gate == 1 and lr.laps_t == []
idle(lr, 20)
assert cross(lr, 0) is None and lr.next == 1 and lr.laps_t == [], "gate 0 again before gate 1 is not a lap"
assert cross(lr, 2) is None and lr.next == 1, "wrong order ignored"
assert cross(lr, 1) == "gate" and lr.next == 2
assert cross(lr, 0) is None and lr.laps_t == [], "gate 0 before finishing gate 2 is not a lap"
assert cross(lr, 2) == "gate" and lr.next == 3 and lr.gate == 0
assert lr.hud()[0].startswith("LAP 1/2  GATE 3/3  "), lr.hud()
idle(lr, 30)
assert cross(lr, 0) == "lap" and not lr.finished and len(lr.laps_t) == 1 and lr.next == 4 and lr.gate == 1
assert lr.hud()[0].startswith("LAP 2/2  GATE 1/3  "), lr.hud()
assert cross(lr, 1) == "gate" and cross(lr, 2) == "gate"
idle(lr, 30)
assert cross(lr, 0) == "finish" and lr.finished and lr.new_best and len(lr.laps_t) == 2
assert lr.laps_t[0] < lr.laps_t[1] == lr.t, "lap times are elapsed at each lap completion"
assert abs(lr.t - DT * 89) < 1e-6, lr.t  # frames after start: 20 + 5 + 30 + lap + 2 + 30 + finish
assert json.load(open(tmp2))["time"] == lr.t, "best run saved"
assert lr.hud()[0].startswith("FINISHED %.2f s " % lr.t) and lr.hud()[1].startswith("laps %.1f %.1f" % (lr.laps_t[0], lr.laps_t[1] - lr.laps_t[0])), lr.hud()
assert cross(lr, 0) is None, "finished race ignores everything until reset"
total = lr.t
lr.reset()
assert lr.next == 0 and lr.laps_t == [] and lr.t is None
lr2 = Race(DT, tri, tmp2, 2)  # best file loads and the ghost follows the total time
assert abs(lr2.best["time"] - total) < 1e-9 and lr2.ghost() is None
cross(lr2, 0)
idle(lr2, 5)
assert np.allclose(lr2.ghost(), lr2.best["traj"][5])
assert Race(DT, tri, tmp2, 0).seq == [0, 1, 2], "laps=0 is the plain point-to-point race"

# ---- splits: race time at each gate, saved with the best; later runs show the difference at every gate
sp = os.path.join(tempfile.mkdtemp(), "best.json")
r = Race(DT, course, sp)
through(r, 0)
idle(r, 50)
assert through(r, 1) == "gate" and r.delta is None, "no best yet: no split delta"
idle(r, 50)
through(r, 2)
assert len(r.splits) == 2 and r.splits[-1] == r.t and json.load(open(sp))["splits"] == r.splits, "splits saved with the best"
r = Race(DT, course, sp)
through(r, 0)
idle(r, 40)
through(r, 1)
assert abs(r.delta - -10 * DT) < 1e-9 and "-0.16" in r.hud()[0], (r.delta, r.hud())  # 10 frames ahead of the best at gate 2
idle(r, 70)
through(r, 2)
assert abs(r.delta - 10 * DT) < 1e-9 and not r.new_best, "behind at the finish: positive delta, best kept"
b = json.load(open(sp))
for junk in (None, [1.0], [1.0, "x"], [1.0, float("nan")], "12", [1.0, 2.0, 3.0]):  # old or broken splits: ghost stays, deltas off
    json.dump({**b, "splits": junk}, open(sp, "w"))
    r = Race(DT, course, sp)
    assert r.best is not None and "splits" not in r.best, junk
    through(r, 0), through(r, 1)
    assert r.delta is None and "+" not in r.hud()[0] and "-0" not in r.hud()[0], r.hud()
r.reset()
assert r.splits == [] and r.delta is None, "reset clears the splits"

# ---- medals: under a time = that medal; over bronze or no medal times = none
m = Race(DT, course, tmp + ".none", medals=[10, 15, 20])
assert [m.medal(t) for t in (5, 10, 10.01, 15, 19.9, 20, 20.01)] == ["GOLD", "GOLD", "SILVER", "SILVER", "BRONZE", "BRONZE", None]
assert "gold 10 s" in m.hud()[1], "targets shown before the start"
through(m, 0), through(m, 1), through(m, 2)
assert "GOLD" in m.hud()[0] and "gold 10 s" in m.hud()[-1], m.hud()
assert Race(DT, course, tmp + ".none").medal(1) is None, "no medal times: no medal"
nm = Race(DT, course, tmp + ".none")
through(nm, 0), through(nm, 1), through(nm, 2)
assert "medal" not in " ".join(nm.hud()).lower(), nm.hud()
m = Race(DT, course, tmp + ".none", medals=[0.01, 0.02, 0.03])
through(m, 0)
idle(m, 10)
through(m, 1), through(m, 2)
assert "no medal" in m.hud()[0], m.hud()

# ---- the real courses are flyable: a simple pursuit pilot gets through every gate in the physics sim
def fly(race, course, limit=150):
    """Pursuit pilot: steer at the next gate in the physics sim until the race finishes or limit seconds pass."""
    drone, hit = Drone(course=course), False
    for _ in range(int(limit / DT)):
        target = race.course[race.seq[min(race.next, len(race.seq) - 1)]]
        d = target - drone.pos
        err = wrap(math.atan2(d[1], d[0]) - drone.yaw)
        cmd = (1.2 if abs(err) < 0.4 else 0.2, 0, float(np.clip(d[2], -0.5, 0.5)), float(np.clip(2 * err, -1.5, 1.5)))
        prev = drone.pos.copy()
        drone.advance(cmd, DT)
        race.update(prev, drone.pos)
        hit = hit or drone.touching()
        if race.finished:
            break
    assert not hit, "pilot hit a building"
    assert race.finished, f"pursuit pilot got stuck at {race.next}/{len(race.seq)} (gate {race.gate + 1}), pos {drone.pos.round(2)}"


classic = courses.load("classic")
race = Race(DT, game.COURSE, tmp + ".none", medals=classic["medals"])
fly(race, classic)
assert race.medal(race.t), "the cautious test pilot earns at least bronze"  # shortcut: medal times are set from this pilot, not from human runs
print("ok race finished in %.1f s, %s" % (race.t, race.medal(race.t)))
loop = courses.load("loop")
race = Race(DT, loop["gates"], tmp + ".none", loop["laps"], loop["medals"])
fly(race, loop)
assert race.medal(race.t), "loop: the test pilot earns at least bronze"
assert len(race.laps_t) == loop["laps"] and race.laps_t[-1] == race.t
print("ok loop:", race.hud()[0])
