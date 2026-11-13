"""Quadrotor in MuJoCo with a velocity-command flight controller.

Commands are (vx, vy, vz, yaw_rate) in the drone's heading frame:
vx forward, vy left, vz up (m/s), yaw_rate CCW (rad/s). Zero = hover in place.
"""
import math

import mujoco
import numpy as np

L, K_YAW = 0.1, 0.02  # motor offset from centre (m), yaw torque per newton of thrust
SPIN = np.array([1, -1, 1, -1])  # adjacent rotors spin opposite ways
XY = np.array([[L, L], [-L, L], [-L, -L], [L, -L]])
G = 9.81
MASS = 0.5
F_MAX = 4.0  # per-motor thrust limit (N); hover needs ~1.2
SPIN_RATE = 3.0  # rad/s during a 360 spin
FLIP_MIN_Z = 0.8  # flips need this much height to recover
PUNCH_T, PUNCH_FRAC = 0.2, 0.8  # flip: climb burst (s, fraction of max total thrust) before rotating
FLIP_RATE, FLIP_THRUST, FLIP_EXIT = 18.0, 0.7, 0.7  # rad/s, collective (x weight) while rotating, rad short of 2*pi to hand back


def scene_xml(course=None):
    """MJCF for the world: the default four pillars, or one box per building in the course dict."""
    bs = course.get("buildings", []) if course else []
    half = max([30] + [1.5 * max(abs(cx) + w / 2, abs(cy) + d / 2) + 10 for cx, cy, w, d, h in bs])  # plane half-size
    rep = 10 * half / 30  # keep checker tiles the same size on a bigger plane
    if course:  # a course brings its own scenery (none = empty field); only course=None gets the pillars
        walls = "".join(f'<geom name="bld{i}" type="box" pos="{cx} {cy} {h / 2}" size="{w / 2} {d / 2} {h / 2}" '
                        f'rgba="{.35 + .05 * (i % 5):.2f} {.37 + .05 * (i % 5):.2f} {.42 + .05 * (i % 5):.2f} 1"/>'
                        for i, (cx, cy, w, d, h) in enumerate(bs))
    else:
        walls = """<geom name="bld0" type="box" pos="4 0 .5" size=".3 .3 .5" rgba="1 .3 .3 1"/>
    <geom name="bld1" type="box" pos="0 4 1" size=".3 .3 1" rgba=".3 1 .3 1"/>
    <geom name="bld2" type="box" pos="-4 0 1.5" size=".3 .3 1.5" rgba=".3 .3 1 1"/>
    <geom name="bld3" type="box" pos="0 -4 .75" size=".3 .3 .75" rgba="1 1 .3 1"/>"""
    return f"""
<mujoco model="quad">
  <option timestep="0.004"/>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1=".5 .7 .9" rgb2=".1 .1 .2" width="512" height="512"/>
    <texture name="grid" type="2d" builtin="checker" rgb1=".25 .35 .45" rgb2=".15 .25 .35" width="300" height="300"/>
    <material name="grid" texture="grid" texrepeat="{rep:g} {rep:g}" reflectance=".1"/>
  </asset>
  <worldbody>
    <light pos="0 0 6" dir="0 0 -1" directional="true"/>
    <geom type="plane" size="{half:g} {half:g} .1" material="grid"/>
    {walls}
    <body name="quad" pos="0 0 0.05">
      <freejoint/>
      <inertial pos="0 0 0" mass="{MASS}" diaginertia="0.003 0.003 0.006"/>
      <geom type="box" size=".05 .05 .015" rgba=".2 .2 .2 1"/>
      <geom type="box" pos=".07 0 0" size=".03 .015 .01" rgba="1 .2 .2 1" contype="0" conaffinity="0"/>
      <geom type="capsule" fromto="-.1 -.1 0 .1 .1 0" size=".008" rgba=".5 .5 .5 1" contype="0" conaffinity="0"/>
      <geom type="capsule" fromto="-.1 .1 0 .1 -.1 0" size=".008" rgba=".5 .5 .5 1" contype="0" conaffinity="0"/>
      {"".join(f'<geom type="cylinder" pos="{x} {y} .01" size=".05 .004" rgba=".9 .9 .9 .5" contype="0" conaffinity="0"/><site name="m{i}" pos="{x} {y} 0"/>' for i, (x, y) in enumerate(XY))}
    </body>
  </worldbody>
  <actuator>
    {"".join(f'<motor name="m{i}" site="m{i}" gear="0 0 1 0 0 {K_YAW * SPIN[i]}" ctrlrange="0 {F_MAX}"/>' for i in range(4))}
  </actuator>
</mujoco>
"""


XML = scene_xml()

# wrench [thrust, roll torque, pitch torque, yaw torque] = A @ motor thrusts
_A = np.array([np.ones(4), XY[:, 1], -XY[:, 0], K_YAW * SPIN])
_A_INV = np.linalg.inv(_A)


def euler(q):
    w, x, y, z = q
    return (math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)),
            math.asin(max(-1, min(1, 2 * (w * y - z * x)))),
            math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class Drone:
    def __init__(self, hover_height=1.0, landed=False, course=None):
        self.landed_at_start = landed
        course = course or {}
        self.start, self.ceiling = course.get("start", (0.0, 0.0)), course.get("ceiling", math.inf)
        self.model = mujoco.MjModel.from_xml_string(scene_xml(course or None))
        self.data = mujoco.MjData(self.model)
        self.body = self.model.body("quad").id
        self.hover_height = min(hover_height, self.ceiling)
        self._quad_geoms = {g for g in range(self.model.ngeom) if self.model.geom_bodyid[g] == self.body}
        self._bld_geoms = {g for g in range(self.model.ngeom) if self.model.geom(g).name.startswith("bld")}
        self.reset()

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:3] = [*self.start, 0.05]
        self.data.qpos[3] = 1  # identity quaternion
        # unless landed, auto-takeoff to hover_height
        self.z_des, self.yaw_des, self.landing = (0.0 if self.landed_at_start else self.hover_height), 0.0, False
        self.spin_left, self.spin_dir, self.maneuver = 0.0, 1, None  # maneuver = [phase, axis, sign, progress, seconds in maneuver]
        mujoco.mj_forward(self.model, self.data)

    @property
    def flying(self):
        return self.z_des > 0

    def takeoff(self):
        self.z_des, self.landing = self.hover_height, False

    def land(self):
        self.landing = True

    @property
    def busy(self):
        return self.spin_left > 0 or self.maneuver is not None

    def spin(self, direction=1):
        """One full yaw turn (+1 anticlockwise, -1 clockwise); ignored unless flying and idle."""
        if self.flying and not self.landing and not self.busy:
            self.spin_left, self.spin_dir = 2 * math.pi, direction

    def flip(self, axis, sign):
        """Aerobatic flip about the body x (axis 0: +1 rolls right) or y axis (axis 1: +1 = front flip).
        Ignored unless flying, idle and high enough to recover."""
        if self.flying and not self.landing and not self.busy and self.pos[2] > FLIP_MIN_Z:
            self.maneuver = ["brake", axis, sign, 0.0, 0.0]

    @property
    def pos(self):
        return self.data.qpos[:3]

    @property
    def vel(self):
        return self.data.qvel[:3]

    @property
    def tilt(self):
        """Angle (rad) between the body z axis and world up."""
        x, y = self.data.qpos[4:6]
        return math.acos(max(-1.0, min(1.0, 1 - 2 * (x * x + y * y))))

    def touching(self):
        """True if the quad is in contact with a building (the floor does not count)."""
        c = self.data.contact
        return any((a in self._quad_geoms and b in self._bld_geoms) or (b in self._quad_geoms and a in self._bld_geoms)
                   for a, b in zip(c.geom1[:self.data.ncon], c.geom2[:self.data.ncon]))

    @property
    def yaw(self):
        return euler(self.data.qpos[3:7])[2]

    def advance(self, cmd, seconds):
        for _ in range(max(1, round(seconds / self.model.opt.timestep))):
            self._control(cmd)
            mujoco.mj_step(self.model, self.data)

    def _control(self, cmd):
        dt = self.model.opt.timestep
        d = self.data
        if self.landing:  # descend 0.5 m/s, sticks ignored
            self.z_des = max(0.0, self.z_des - 0.5 * dt)
            self.landing = self.z_des > 0
        vx, vy, vz, wz = cmd if self.flying and not self.landing else (0, 0, 0, 0)
        if self.spin_left > 0 and self.flying and not self.landing:
            wz, self.spin_left = self.spin_dir * SPIN_RATE, self.spin_left - SPIN_RATE * dt
        roll, pitch, yaw = euler(d.qpos[3:7])
        v, omega = d.qvel[:3], d.qvel[3:6]  # world-frame velocity, body-frame rates
        if self.maneuver:
            m = self.maneuver
            m[4] += dt
            if m[0] == "brake":  # settle to a level hover first: flipping out of fast flight could hit the floor
                vx = vy = vz = wz = 0
                if m[4] > 2.0 or (math.hypot(v[0], v[1]) < 0.4 and abs(roll) < 0.12 and abs(pitch) < 0.12):
                    m[0], m[3] = "punch", 0.0
            elif m[4] > 4.0:  # never stay in open loop forever: hand back to the normal controller
                self.maneuver = None
            else:
                d.ctrl[:] = np.clip(_A_INV @ self._flip_wrench(roll, pitch, yaw, omega, dt), 0, F_MAX)
                return

        # altitude hold: stick moves the target height
        self.z_des = min(max(0.0, self.z_des + vz * dt), self.ceiling)
        vz = min(vz, 0) if self.z_des >= self.ceiling else vz  # at the ceiling the climb feed-forward would overshoot it
        az = 6.0 * (self.z_des - d.qpos[2]) + 4.0 * (vz - v[2])
        thrust = MASS * (G + az) / max(math.cos(roll) * math.cos(pitch), 0.5)

        # heading-frame velocity command -> world, then -> desired acceleration
        c, s = math.cos(yaw), math.sin(yaw)
        v_des = np.array([c * vx - s * vy, s * vx + c * vy])
        a = np.clip(2.0 * (v_des - v[:2]), -0.3 * G, 0.3 * G)
        a_fwd, a_left = c * a[0] + s * a[1], -s * a[0] + c * a[1]
        pitch_des, roll_des = a_fwd / G, -a_left / G  # small-angle tilt

        self.yaw_des = wrap(self.yaw_des + wz * dt)
        wrench = np.array([
            thrust,
            0.7 * (roll_des - roll) - 0.063 * omega[0],
            0.7 * (pitch_des - pitch) - 0.063 * omega[1],
            0.15 * wrap(self.yaw_des - yaw) - 0.06 * omega[2],
        ])
        d.ctrl[:] = np.clip(_A_INV @ wrench, 0, F_MAX)

    def _flip_wrench(self, roll, pitch, yaw, omega, dt):
        """Open-loop flip: a climb burst, then spin at FLIP_RATE about one axis, then hand back to the normal controller."""
        phase, axis, sign = self.maneuver[:3]
        hold = [0.7 * (0 - roll) - 0.063 * omega[0], 0.7 * (0 - pitch) - 0.063 * omega[1]]  # level-attitude PD
        yaw_t = 0.15 * wrap(self.yaw_des - yaw) - 0.06 * omega[2]
        if phase == "punch":
            self.maneuver[3] += dt
            if self.maneuver[3] >= PUNCH_T:
                self.maneuver[0], self.maneuver[3] = "rotate", 0.0
            return np.array([PUNCH_FRAC * 4 * F_MAX, *hold, yaw_t])
        self.maneuver[3] += sign * omega[axis] * dt  # angle turned so far, from the body rate
        if self.maneuver[3] >= 2 * math.pi - FLIP_EXIT:
            self.maneuver = None
        torque = [-0.063 * omega[0], -0.063 * omega[1]]
        torque[axis] = 0.02 * (sign * FLIP_RATE - omega[axis])
        return np.array([FLIP_THRUST * MASS * G, *torque, yaw_t])
