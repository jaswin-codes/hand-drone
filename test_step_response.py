"""Step response metrics and the controller's measured response: python test_step_response.py"""
import math

import numpy as np

from step_response import AXES, metrics, response

# ---- metrics on synthetic curves with known answers
t = np.arange(1, 601) * 0.01
rise, over, settle, err = metrics(t, 1 - np.exp(-t / 0.5), 1.0)  # first order, tau 0.5 s
assert abs(rise - 0.5 * math.log(9)) < 0.02, f"rise {rise:.3f}"  # 10-90 % = tau * ln 9
assert over == 0 and abs(settle - 0.5 * math.log(50)) < 0.02, f"overshoot {over}, settle {settle:.3f}"
assert abs(err) < 0.01, f"ss error {err}"

_, over, _, _ = metrics(t, 1 - np.exp(-t / 0.3) * np.cos(8 * t), 1.0)
assert 0.2 < over < 0.3, f"overshoot {over}"  # a ringing curve must report its peak (~27 %)

_, _, settle, err = metrics(t, np.full_like(t, 0.5), 1.0)  # stuck at half the command
assert math.isnan(settle) and abs(err - 0.5) < 1e-9, f"never settles: {settle}, {err}"

_, _, settle, _ = metrics(t, np.ones_like(t), 1.0)  # already there
assert settle == 0.0, f"settle {settle}"
print("ok metrics")

# ---- the real controller in the sim: every axis reaches its command, settles and does not ring wildly
for name, axis, size, unit in AXES:
    rise, over, settle, err = metrics(*response(axis, size, step_s=4.0), size)
    assert 0 < rise < 2.0, f"{name} rise {rise:.3f}"
    assert over < 0.3, f"{name} overshoot {over:.2f}"
    assert settle < 3.0, f"{name} settle {settle:.3f}"
    assert abs(err) < 0.02 * size, f"{name} steady-state error {err:.4f} {unit}"
    print("ok", name, round(rise, 2), round(over, 2), round(settle, 2))
