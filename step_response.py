"""Step response of the velocity controller in drone.py, headless: python step_response.py

Hovers, commands a step on one axis (heading frame), and prints rise time (10-90 %), overshoot,
settling time (2 % band) and steady-state error per axis.
"""
import numpy as np

from drone import Drone

AXES = [("forward", 0, 1.0, "m/s"), ("strafe", 1, 1.0, "m/s"), ("climb", 2, 0.5, "m/s"), ("yaw rate", 3, 1.0, "rad/s")]
SETTLE_BAND = 0.02  # fraction of the step
HOVER_S, STEP_S = 5.0, 6.0


def response(axis, size, step_s=STEP_S):
    """Fly a step of `size` on command index `axis` from hover; return (times, measured rate) after the step."""
    d = Drone(course={"buildings": []})  # empty field: the default scene has pillars in the way
    d.advance((0, 0, 0, 0), HOVER_S)
    cmd = [0.0] * 4
    cmd[axis] = size
    t, y = [], []
    for i in range(round(step_s / d.model.opt.timestep)):
        d.advance(cmd, d.model.opt.timestep)
        t.append((i + 1) * d.model.opt.timestep)
        v, w = d.data.qvel[:3], d.data.qvel[3:6]
        c, s = np.cos(d.yaw), np.sin(d.yaw)
        # shortcut: yaw rate is the body z rate, which equals the world yaw rate only while the tilt is small
        y.append([c * v[0] + s * v[1], -s * v[0] + c * v[1], v[2], w[2]][axis])
    return np.array(t), np.array(y)


def metrics(t, y, size):
    """Rise time, overshoot (fraction of the step), settling time (s) and steady-state error (same unit as the step)."""
    r = y / size
    rise = t[np.argmax(r >= 0.9)] - t[np.argmax(r >= 0.1)]
    out = np.flatnonzero(np.abs(r - 1) > SETTLE_BAND)
    settle = t[out[-1] + 1] if len(out) and out[-1] + 1 < len(t) else (np.nan if len(out) else 0.0)
    return rise, max(0.0, r.max() - 1), settle, size - y[t > t[-1] - 1.0].mean()


def main():
    print(f"{'axis':9} {'step':>9} {'rise 10-90 %':>13} {'overshoot':>10} {'settle 2 %':>11} {'ss error':>12}")
    for name, axis, size, unit in AXES:
        rise, over, settle, err = metrics(*response(axis, size), size)
        print(f"{name:9} {size:5g} {unit:>4} {rise:11.3f} s {over:9.1%} {settle:9.3f} s {err:8.4f} {unit}")


if __name__ == "__main__":
    main()
