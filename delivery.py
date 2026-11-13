"""Delivery mode (main.py --course newyork): hover at the restaurant pad to pick the food up, fly it to the customer pad
and hover there within the time limit. Tilt and knocks damage the food, jerky flying costs smoothness; 1-3 stars."""
import math

import mujoco
import numpy as np

ZONE_R, ZONE_Z, ZONE_V, HOLD = 1.5, 1.5, 0.5, 1.0  # pad radius (m), max height (m), max speed (m/s), hover time (s)
TILT_OK, TILT_RATE = 0.22, 60.0  # food is safe up to this tilt (rad); above it it loses 60 points per rad per second
JERK_BAD = 30.0  # mean jerk (m/s^3) that scores zero smoothness
ORANGE, GREEN, GREY = (1, 0.55, 0.1, 0.9), (0.2, 1, 0.3, 0.9), (0.5, 0.55, 0.6, 0.6)


def damage(tilt, speed_before_hit, hit_now, dt):
    """Food points lost in one frame: tilting past TILT_OK, plus a knock when a collision starts (15 + 10 per m/s, max 40)."""
    return TILT_RATE * max(0.0, tilt - TILT_OK) * dt + (min(15 + 10 * speed_before_hit, 40) if hit_now else 0.0)


def rate(time, par, limit, food, jerk):
    """Score the delivery: time (0.4), food (0.35), smoothness (0.25). Stars: 3 at >= 0.8, 2 at >= 0.55, else 1."""
    t = 1.0 if time <= par else max(0.0, 1 - (time - par) / max(limit - par, 1e-9))
    f, s = food / 100, min(1.0, max(0.0, 1 - jerk / JERK_BAD))
    score = 0.4 * t + 0.35 * f + 0.25 * s
    return {"score": score, "stars": 3 if score >= 0.8 else 2 if score >= 0.55 else 1, "time_score": t, "food_score": f, "smooth_score": s}


class Delivery:
    def __init__(self, dt, course):
        self.dt, self.par, self.limit = dt, course["par"], course["limit"]
        self.pads = {k: np.array(v, dtype=float) for k, v in course["pads"].items()}
        self.reset()

    def reset(self):
        self.state, self.t, self.food, self.result = "pickup", None, 100.0, None
        self.hold, self._hit, self._speed, self._v, self._a, self._jerk, self._n = 0.0, False, 0.0, None, None, 0.0, 0
        self.pos = np.zeros(3)

    @property
    def finished(self):
        return self.state in ("delivered", "failed")

    @property
    def jerk(self):
        return self._jerk / self._n if self._n else 0.0

    def _finish(self, state, reason):
        r, ok = rate(self.t, self.par, self.limit, self.food, self.jerk), state == "delivered"
        self.state = state
        self.result = {"stars": r["stars"] if ok else 0, "score": r["score"] if ok else 0.0, "time": self.t, "food": self.food,
                       "smooth": r["smooth_score"], "reason": reason}
        return state

    def update(self, pos, vel, tilt, hit):
        """Call once per physics frame (self.dt apart; hit = drone.touching()). Returns 'pickup' | 'delivered' | 'failed' | None."""
        self.pos, vel = np.array(pos, dtype=float), np.array(vel, dtype=float)
        # shortcut: a hit is charged once per contact, so scraping along a wall only costs tilt damage; charge per second of contact if it gets exploited
        speed, new_hit = float(np.linalg.norm(vel)), bool(hit) and not self._hit
        before, self._hit, self._speed = self._speed, bool(hit), speed
        if self.finished:
            return None
        if self.state == "carry":
            self.t += self.dt
            if self._v is not None:  # jerk needs two velocity differences
                a = (vel - self._v) / self.dt
                if self._a is not None:
                    self._jerk, self._n = self._jerk + float(np.linalg.norm(a - self._a)) / self.dt, self._n + 1
                self._a = a
            self._v = vel
            self.food -= damage(tilt, before, new_hit, self.dt)
            if self.food <= 0:
                self.food = 0.0
                return self._finish("failed", "food ruined")
            if self.t > self.limit:
                return self._finish("failed", "too slow")
        pad = self.pads["restaurant" if self.state == "pickup" else "customer"]
        if math.hypot(*(self.pos[:2] - pad)) < ZONE_R and self.pos[2] < ZONE_Z and speed < ZONE_V:
            self.hold += self.dt
        else:
            self.hold = 0.0
        if self.hold < HOLD - 1e-9:
            return None
        self.hold = 0.0
        if self.state == "pickup":
            self.state, self.t = "carry", 0.0
            return "pickup"
        return self._finish("delivered", "delivered")

    def hud(self):
        hold = "  hold %.1f / %.1f s" % (self.hold, HOLD) if self.hold > 0 else ""
        if self.state == "pickup":
            return ["Fly to the orange pad and hover there (hold %.1f s)%s" % (HOLD, hold)]
        if self.state == "carry":
            return ["DELIVER TO THE GREEN PAD   %.1f / %g s   FOOD %d%%%s" % (self.t, self.limit, self.food, hold)]
        r = self.result
        if self.state == "delivered":
            return ["DELIVERED %s  %.1f s  food %d%%  smooth %d%%  (r = retry)" % ("*" * r["stars"], r["time"], r["food"], r["smooth"] * 100)]
        return ["FAILED: %s (r = retry)" % r["reason"]]

    def draw(self, scn):
        """Pad discs (target bright, other grey), a beam over the target and a food ball above the drone, into a viewer's user_scn."""
        scn.ngeom = 0

        def add(kind, size, pos, rgba):
            mujoco.mjv_initGeom(scn.geoms[scn.ngeom], kind, np.array(size, dtype=float), np.array(pos, dtype=float),
                                np.eye(3).flatten(), np.array(rgba, dtype=np.float32))
            scn.ngeom += 1

        target = {"pickup": "restaurant", "carry": "customer"}.get(self.state)
        for name, p in self.pads.items():
            on = name == target
            add(mujoco.mjtGeom.mjGEOM_CYLINDER, (ZONE_R, 0.02, 0), (p[0], p[1], 0.02), (ORANGE if name == "restaurant" else GREEN) if on else GREY)
            if on:
                add(mujoco.mjtGeom.mjGEOM_CYLINDER, (0.15, 15, 0), (p[0], p[1], 15), (*(ORANGE if name == "restaurant" else GREEN)[:3], 0.25))
        if self.state == "carry":
            f = self.food / 100
            add(mujoco.mjtGeom.mjGEOM_SPHERE, (0.08, 0, 0), self.pos + [0, 0, 0.25], (1 - f, f, 0.1, 1))
