"""First-flight tutorial steps (no sim, no camera): python test_tutorial.py"""
import os
import tempfile

import numpy as np

import tutorial
from tutorial import FRAC, MAX, STEPS, Tutorial

DT = 0.016
done = os.path.join(tempfile.mkdtemp(), ".tutorial_done")
assert tutorial.first_run(done), "no marker yet = first run"
t = Tutorial(DT, done)
Z = np.zeros(4)


def push(axis, frac):
    c = np.zeros(4)
    c[axis] = frac * MAX[axis]
    return c


def run(cmd, engaged, flying, secs):
    for _ in range(round(secs / DT)):
        t.update(cmd, engaged, flying)


# step 1 takeoff: nothing advances while landed, whatever the sticks say
run(push(0, 1), True, False, 3)
assert t.step == 0 and t.hud()[0].startswith("STEP 1/%d" % len(STEPS)), t.hud()
run(Z, False, True, DT)
assert t.step == 1, "taking off completes step 1"

# step 2 forward: needs a grabbed stick, flying, past FRAC, forwards, for HOLD seconds in total
run(push(0, -1), True, True, 2)
assert t.step == 1, "back is not forward"
run(push(0, FRAC * 0.9), True, True, 2)
assert t.step == 1, "a nudge under FRAC does not count"
run(push(0, 1), False, True, 2)
assert t.step == 1, "not engaged (fist) does not count"
run(push(0, 1), True, False, 2)
assert t.step == 1, "landed (after r) does not count"
run(push(2, 1), True, True, 2)
assert t.step == 1, "climbing is not the forward step"
run(push(0, 1), True, True, 0.5)
assert t.step == 1 and "%" in t.hud()[0], "half held shows progress, not done"
run(Z, True, True, 1)
run(push(0, 1), True, True, 0.6)  # 31 + 38 frames > HOLD
assert t.step == 2, "held time adds up across tries"

# the rest in order; either direction counts for sideways and turn
for axis, frac in ((0, -1), (1, -1), (2, 1), (3, 1)):
    run(push(axis, frac), True, True, tutorial.HOLD + DT)
assert t.step == 6, t.step
run(Z, True, True, 3)
assert t.step == 6, "still holding a stick: not the fist step"
run(Z, False, True, 1.0)
assert t.step == 6, "the fist step needs 1.5 s"
run(Z, False, True, 0.5 + DT)
assert t.step == 7
run(Z, False, True, 3)
assert t.step == 7 and not os.path.exists(done), "still flying: not landed, nothing saved"
assert t.update(Z, False, False) and t.finished, "landing finishes the tutorial"
assert not tutorial.first_run(done), "finishing marks it done"
assert "DONE" in t.hud()[0] and not t.update(Z, False, False), "finished stays finished"
t.reset()
assert t.step == 0 and not t.finished

# skip writes the marker; an unwritable marker path is reported, not fatal
done2 = os.path.join(tempfile.mkdtemp(), ".tutorial_done")
tutorial.mark_done(done2)
assert not tutorial.first_run(done2)
tutorial.mark_done(tempfile.mkdtemp())  # a directory: prints, does not raise

# text fits the 640 px camera window at main.py's 0.55 scale (~11 px/char)
for i in range(len(STEPS)):
    t.step, t.held = i, 0.5
    assert all(len(line) * 11 < 630 for line in t.hud()), t.hud()

# main.py wiring: flag, first-run check, skip key
src = open("main.py").read()
assert "tutorial.first_run()" in src and '"--tutorial"' in src and 'ord("k")' in src
print("ok")
