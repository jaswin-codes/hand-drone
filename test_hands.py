"""Gesture mapping checks: python test_hands.py"""
from types import SimpleNamespace as P

import numpy as np

from hands import HandPilot, hands_to_cmd

def hand(x, y, fist=False):
    lm = [P(x=x, y=y) for _ in range(21)]
    lm[0] = P(x=x, y=y + 0.2)  # wrist below palm
    for tip, pip in ((8, 6), (12, 10), (16, 14), (20, 18)):
        lm[pip] = P(x=x, y=y + 0.05)
        lm[tip] = P(x=x, y=y + 0.1 if fist else y - 0.15)  # curled tips sit nearer the wrist
    return lm

c, _ = hands_to_cmd([])
assert not c.any(), "no hands = hover"
c, _ = hands_to_cmd([hand(0.25, 0.5), hand(0.75, 0.5)])
assert not c.any(), "centred sticks = hover"
c, _ = hands_to_cmd([hand(0.75, 0.2)])
assert c[0] > 1.5 and c[1] == 0, f"right hand up = forward: {c}"
c, _ = hands_to_cmd([hand(0.95, 0.5)])
assert c[1] < -1.4, f"right hand to screen-right = strafe right (vy<0): {c}"
c, _ = hands_to_cmd([hand(0.25, 0.2)])
assert c[2] > 0.8 and c[0] == 0, f"left hand up = climb: {c}"
c, _ = hands_to_cmd([hand(0.05, 0.5)])
assert c[3] > 1.0, f"left hand to screen-left = yaw CCW: {c}"
c, s = hands_to_cmd([hand(0.75, 0.2, fist=True)])
assert not c.any() and s[True][2], "fist = stick centred"

HandPilot().process(np.zeros((480, 640, 3), np.uint8), 1)  # model loads and runs on a blank frame
print("ok")
