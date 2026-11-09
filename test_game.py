"""Race logic, rendering and course-flyability checks: python test_game.py"""
import json
import math
import os
import tempfile

import mujoco
import numpy as np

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

# ---- the real course is flyable: a simple pursuit pilot gets through every gate in the physics sim
race = Race(DT, game.COURSE, tmp + ".none")
drone = Drone()
for _ in range(int(90 / DT)):
    target = race.course[min(race.next, len(race.course) - 1)]
    d = target - drone.pos
    err = wrap(math.atan2(d[1], d[0]) - drone.yaw)
    cmd = (1.2 if abs(err) < 0.4 else 0.2, 0, float(np.clip(d[2], -0.5, 0.5)), float(np.clip(2 * err, -1.5, 1.5)))
    prev = drone.pos.copy()
    drone.advance(cmd, DT)
    race.update(prev, drone.pos)
    if race.finished:
        break
assert race.finished, f"pursuit pilot got stuck at gate {race.next + 1}/{len(game.COURSE)}, pos {drone.pos.round(2)}"
print("ok race finished in %.1f s" % race.t)
