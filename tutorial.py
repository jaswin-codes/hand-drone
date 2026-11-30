"""First-flight tutorial (main.py --tutorial, and automatically on the very first plain run): one instruction at a time,
each step waits until you have actually done it, then the next one appears. It only reads the pilot's output and
draws text; the drone flies normally the whole time."""
import os

import numpy as np

from hands import MAX_CLIMB, MAX_SPEED, MAX_YAW

DONE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".tutorial_done")
HOLD = 1.0  # seconds a stick step must be held (in total, not necessarily in one go) so a twitch doesn't count
FRAC = 0.3  # fraction of full stick that counts as "moving"
MAX = np.array([MAX_SPEED, MAX_SPEED, MAX_CLIMB, MAX_YAW])


def _stick(axis, sign=0):
    """Flying with a grabbed stick pushed past FRAC on axis (sign 0 = either way)."""
    return lambda cmd, engaged, flying: flying and engaged and (abs(cmd[axis]) if sign == 0 else sign * cmd[axis]) > FRAC * MAX[axis]


# (instruction, test on (cmd, engaged, flying), seconds it must hold). Axis order is the pilot's (fwd, left, up, yaw).
STEPS = [
    ("Hold an OPEN PALM 1.5 s to take off", lambda c, e, f: f, 0.0),
    ("RIGHT side: open hand, move UP = forward", _stick(0, 1), HOLD),
    ("RIGHT hand DOWN = back", _stick(0, -1), HOLD),
    ("RIGHT hand LEFT/RIGHT = slide sideways", _stick(1), HOLD),
    ("LEFT side: open hand, move UP = climb", _stick(2, 1), HOLD),
    ("LEFT hand LEFT/RIGHT = turn", _stick(3), HOLD),
    ("Make FISTS: the drone holds still", lambda c, e, f: f and not e, 1.5),
    ("THUMBS-DOWN 0.8 s to land", lambda c, e, f: not f, 0.0),
]


class Tutorial:
    def __init__(self, dt, done_file=DONE_FILE):
        self.dt, self.done_file, self.step, self.held = dt, done_file, 0, 0.0

    @property
    def finished(self):
        return self.step >= len(STEPS)

    def reset(self):
        self.step, self.held = 0, 0.0

    def update(self, cmd, engaged, flying):
        """Call once per frame. Returns True on the frame the tutorial completes (and marks it done on disk)."""
        if self.finished:
            return False
        _, test, need = STEPS[self.step]
        if not test(cmd, engaged, flying):
            return False
        self.held += self.dt
        if self.held + 1e-9 < need:
            return False
        self.step, self.held = self.step + 1, 0.0
        if self.finished:
            mark_done(self.done_file)
            return True
        return False

    def hud(self):
        if self.finished:
            return ["TUTORIAL DONE! Next: main.py --game (race)", "or --course newyork (delivery)   q = quit"]
        text, _, need = STEPS[self.step]
        bar = " %d%%" % min(99, 100 * self.held / need) if need and self.held else ""
        return ["STEP %d/%d: %s%s" % (self.step + 1, len(STEPS), text, bar), "k = skip tutorial"]


def first_run(done_file=DONE_FILE):
    return not os.path.exists(done_file)


def mark_done(done_file=DONE_FILE):
    try:
        open(done_file, "w").close()
    except OSError as e:  # read-only folder: the tutorial just shows again next time
        print("could not save tutorial progress:", e)
