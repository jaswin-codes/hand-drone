"""Race mode (main.py --game / --course NAME): fly through the gates in order. Passing gate 1 starts the clock,
passing the last one stops it. With laps >= 1 the gates form a circuit: gate 1 is the lap line and the race ends on
its last crossing. Your best run is saved and replayed as a ghost, with your time against it at every gate (splits).
A course can set medal times: finishing under one earns gold, silver or bronze."""
import json
import math
import os

import mujoco
import numpy as np

import courses

W, H = 1.4, 1.2  # gate opening: width, height (m)
COURSE = courses.load("classic")["gates"]  # gate centres; each faces the next gate
BEST_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "best_run.json")
MEDALS = ("GOLD", "SILVER", "BRONZE")
GREEN, ORANGE, GREY = (0.2, 1, 0.3, 1), (1, 0.55, 0.1, 1), (0.5, 0.55, 0.6, 0.6)


def gate_yaws(course, closed=False):
    """Each gate faces the next; the last one repeats its heading, or faces gate 0 if closed (a circuit)."""
    yaws = [math.atan2(b[1] - a[1], b[0] - a[0]) for a, b in zip(course, list(course[1:]) + list(course[:1]) * closed)]
    return yaws if closed else yaws + [yaws[-1]]


def crossed(prev, pos, centre, yaw):
    """True if the segment prev->pos goes through the gate opening in the gate's facing direction."""
    c, s = math.cos(yaw), math.sin(yaw)

    def local(p):
        d = np.asarray(p, dtype=float) - centre
        return np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1], d[2]])

    a, b = local(prev), local(pos)
    if not (a[0] < 0 <= b[0]):
        return False
    hit = a + (b - a) * (-a[0] / (b[0] - a[0]))  # where the segment meets the gate plane
    return abs(hit[1]) < W / 2 and abs(hit[2]) < H / 2


class Race:
    def __init__(self, dt, course=COURSE, best_file=BEST_FILE, laps=0, medals=None):
        self.medals = medals  # (gold, silver, bronze) seconds or None
        self.dt, self.course, self.yaws, self.best_file = dt, [np.array(g, dtype=float) for g in course], gate_yaws(course, laps >= 1), best_file
        n = len(course)
        # gate indices in crossing order; self.next is the position in it (laps >= 1: gate 0 opens and closes every lap)
        self.laps, self.seq = laps, list(range(n)) if laps < 1 else [0] + (list(range(1, n)) + [0]) * laps
        self.best = None
        try:
            with open(best_file) as f:
                b = json.load(f)
            traj = np.asarray(b["traj"], dtype=float)  # raises on ragged or non-numeric data
            if b["dt"] == dt and float(b["time"]) > 0 and traj.ndim == 2 and traj.shape[1] == 3 and len(traj) > 1 and np.isfinite(traj).all():
                self.best = {"time": float(b["time"]), "dt": dt, "traj": traj.tolist()}
                s = b.get("splits")  # older best files have none: no split deltas until a new best
                if isinstance(s, list) and len(s) == len(self.seq) - 1 and all(isinstance(v, (int, float)) and math.isfinite(v) for v in s):
                    self.best["splits"] = [float(v) for v in s]
        except (OSError, ValueError, KeyError, TypeError):
            pass  # missing or corrupt best file = no ghost
        self.reset()

    def reset(self):
        self.next, self.t, self.traj, self.finished, self.new_best, self.laps_t = 0, None, [], False, False, []
        self.splits, self.delta = [], None  # race time at each crossing after the start; last split minus best's

    def update(self, prev, pos):
        """Call once per physics frame (self.dt apart). Returns 'start' | 'gate' | 'lap' | 'finish' | None."""
        if self.finished:
            return None
        if self.t is not None:
            self.t += self.dt
            self.traj.append([round(float(v), 3) for v in pos])
        g = self.seq[self.next]
        if not crossed(prev, pos, self.course[g], self.yaws[g]):
            return None
        self.next += 1
        if self.t is None:
            self.t, self.traj = 0.0, [[round(float(v), 3) for v in pos]]
            return "start"
        self.splits.append(self.t)
        bs = self.best.get("splits") if self.best else None
        self.delta = self.t - bs[len(self.splits) - 1] if bs else None
        if self.laps >= 1 and g == 0:
            self.laps_t.append(self.t)
        if self.next == len(self.seq):
            self.finished = True
            if self.best is None or self.t < self.best["time"]:
                self.best, self.new_best = {"time": self.t, "dt": self.dt, "traj": self.traj, "splits": self.splits}, True
                try:
                    with open(self.best_file, "w") as f:
                        json.dump(self.best, f)
                except OSError as e:  # read-only folder etc.: keep racing, just don't persist
                    print("could not save best run:", e)
            return "finish"
        return "lap" if self.laps >= 1 and g == 0 else "gate"

    @property
    def gate(self):
        """Index of the gate to fly through next (len(course) once finished)."""
        return self.seq[self.next] if self.next < len(self.seq) else len(self.course)

    def ghost(self):
        """Best run's position at the current race time, or None."""
        if self.best is None or self.t is None or self.finished:
            return None
        return self.best["traj"][min(round(self.t / self.dt), len(self.best["traj"]) - 1)]

    def medal(self, t):
        """'GOLD' / 'SILVER' / 'BRONZE' for a finish time t, or None (no medal, or the course has no medal times)."""
        return next((name for name, m in zip(MEDALS, self.medals or ()) if t <= m), None)

    def hud(self):
        n = len(self.course)
        best = "" if self.best is None else "   best %.2f s" % self.best["time"]
        targets = "medals: " + "  ".join("%s %g s" % (k.lower(), m) for k, m in zip(MEDALS, self.medals)) if self.medals else ""
        if self.finished:
            laps = "".join(" %.1f" % (b - a) for a, b in zip([0] + self.laps_t, self.laps_t))
            m = self.medal(self.t) or ("no medal" if self.medals else "")
            lines = ["FINISHED %.2f s %s%s   (r = retry)" % (self.t, m, "  NEW BEST!" if self.new_best else ""), ("laps" + laps + best).strip() if laps else best.strip()]
            return lines + ([targets] if targets else [])
        if self.t is None:
            return ["Fly through gate 1 to start the clock" + best] + ([targets] if targets else [])
        lap = "LAP %d/%d  " % ((self.next - 1) // n + 1, self.laps) if self.laps >= 1 else ""
        delta = "   %+.2f" % self.delta if self.delta is not None else ""
        return ["%sGATE %d/%d   %.2f s%s%s" % (lap, (self.next - 1) % n + 1 if lap else self.next, n, self.t, delta, best)]


def _box(scn, centre, yaw, local, size, rgba):
    c, s = math.cos(yaw), math.sin(yaw)
    pos = np.asarray(centre) + np.array([c * local[0] - s * local[1], s * local[0] + c * local[1], local[2]])
    mat = np.array([c, -s, 0, s, c, 0, 0, 0, 1.0])
    mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_BOX, np.array(size), pos, mat, np.array(rgba, dtype=np.float32))
    scn.ngeom += 1


def draw(scn, race):
    """Redraw gates (next one green, passed ones grey) and the ghost into a viewer's user_scn."""
    scn.ngeom = 0
    t = 0.03
    for i, (c, yaw) in enumerate(zip(race.course, race.yaws)):
        rgba = GREY if i < race.gate else GREEN if i == race.gate else ORANGE
        for y in (-W / 2, W / 2):
            _box(scn, c, yaw, (0, y, 0), (t, t, H / 2 + t), rgba)
        for z in (-H / 2, H / 2):
            _box(scn, c, yaw, (0, 0, z), (t, W / 2 + t, t), rgba)
    g = race.ghost()
    if g is not None:
        mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.1, 0, 0]),
                            np.array(g), np.eye(3).flatten(), np.array([1, 1, 1, 0.35], dtype=np.float32))
        scn.ngeom += 1
