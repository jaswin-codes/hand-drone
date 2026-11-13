"""Top-down course editor: python editor.py NAME  (loads courses/NAME.json or starts empty; w saves)."""
import copy
import math
import sys

import cv2
import numpy as np

import courses
import game

SIZE, SCALE = 800, 10  # window px, px per metre; world origin at the centre, +y up
LEGEND = "g gate  b building  s start  r restaurant  c customer  u undo  +/- height  l laps  w save  q quit | RMB delete"
HELP = "keys: " + LEGEND


def to_px(x, y):
    return round(SIZE / 2 + x * SCALE), round(SIZE / 2 - y * SCALE)


def to_world(px, py):
    return round((px - SIZE / 2) / SCALE * 2) / 2, round((SIZE / 2 - py) / SCALE * 2) / 2


class Editor:
    def __init__(self, course, name):
        self.course = copy.deepcopy(course)
        self.course.pop("city", None)  # load() already expanded it into buildings; keeping it would duplicate them on save
        self.course.pop("name", None)
        self.name, self.mode, self.height, self.bheight = name, "gate", 1.2, 12.0
        self.corner, self.msg, self.history = None, "", []

    def _edit(self):
        self.history = (self.history + [copy.deepcopy(self.course)])[-50:]  # call just before mutating

    def click(self, px, py):
        x, y = to_world(px, py)
        c = self.course
        if self.mode == "gate":
            self._edit()
            c["gates"].append([x, y, self.height])
        elif self.mode == "building":
            if self.corner is None:
                self.corner = (x, y)
                return
            (x0, y0), self.corner = self.corner, None
            w, d = abs(x - x0), abs(y - y0)
            if w == 0 or d == 0:
                self.msg = "building ignored: zero size"
                return
            self._edit()
            c.setdefault("buildings", []).append([(x + x0) / 2, (y + y0) / 2, max(w, 1), max(d, 1), self.bheight])
        elif self.mode == "start":
            self._edit()
            c["start"] = [x, y]
        else:  # restaurant / customer pad
            self._edit()
            c.setdefault("pads", {})[self.mode] = [x, y]
            c.setdefault("par", 60)
            c.setdefault("limit", 120)

    def right_click(self, px, py):
        x, y = to_world(px, py)
        c = self.course
        cands = [(g[0], g[1], c["gates"], i) for i, g in enumerate(c["gates"])]
        cands += [(b[0], b[1], c["buildings"], i) for i, b in enumerate(c.get("buildings", []))]
        cands += [(p[0], p[1], c["pads"], k) for k, p in c.get("pads", {}).items()]
        near = min(cands, key=lambda t: math.hypot(t[0] - x, t[1] - y), default=None)
        if near is None or math.hypot(near[0] - x, near[1] - y) > 2:
            return
        self._edit()
        del near[2][near[3]]
        if not c.get("pads", True):
            del c["pads"]

    def undo(self):
        if self.corner is not None:
            self.corner = None
        elif self.history:
            self.course = self.history.pop()

    def bump(self, sign):
        if self.mode == "building":
            self.bheight = min(40, max(2, self.bheight + 2 * sign))
        else:
            self.height = min(3, max(0.6, round(self.height + 0.2 * sign, 1)))

    def toggle_laps(self):
        self.course["laps"] = 0 if self.course["laps"] else 3

    def save(self):
        try:
            courses.save(self.name, self.course)
        except ValueError as e:
            self.msg = f"not saved: {e}"
            return False, self.msg
        self.msg = f"saved {self.name}.json"
        return True, self.msg

    def render(self):
        img = np.full((SIZE, SIZE, 3), 25, np.uint8)
        for i in range(0, SIZE + 1, 5 * SCALE):
            cv2.line(img, (i, 0), (i, SIZE), (50, 50, 50), 1)
            cv2.line(img, (0, i), (SIZE, i), (50, 50, 50), 1)
        c = self.course
        for cx, cy, w, d, h in c.get("buildings", []):
            a, b = to_px(cx - w / 2, cy + d / 2), to_px(cx + w / 2, cy - d / 2)
            v = int(70 + 150 * min(h, 40) / 40)
            cv2.rectangle(img, a, b, (v, v - 20, v - 40), -1)
        g = c["gates"]
        # shortcut: fewer than 2 gates have no direction; draw them facing +x
        yaws = game.gate_yaws(g, c["laps"] > 0) if len(g) > 1 else [0.0] * len(g)
        for i, ((x, y, _), yaw) in enumerate(zip(g, yaws)):
            ux, uy = math.cos(yaw), math.sin(yaw)
            cx, cy = to_px(x, y)
            cv2.line(img, (round(cx + 7 * uy), round(cy + 7 * ux)), (round(cx - 7 * uy), round(cy - 7 * ux)), (255, 200, 60), 3)
            cv2.arrowedLine(img, (cx, cy), (round(cx + 16 * ux), round(cy - 16 * uy)), (60, 255, 120), 1, tipLength=0.4)
            cv2.putText(img, str(i + 1), (cx + 6, cy - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        if "start" in c:
            sx, sy = to_px(*c["start"])
            cv2.drawMarker(img, (sx, sy), (255, 255, 255), cv2.MARKER_CROSS, 16, 2)
        for k, col, ch in (("restaurant", (30, 140, 255), "R"), ("customer", (80, 220, 80), "C")):
            if k in c.get("pads", {}):
                p = to_px(*c["pads"][k])
                cv2.circle(img, p, 12, col, -1)
                cv2.putText(img, ch, (p[0] - 6, p[1] + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
        if self.corner:
            cv2.circle(img, to_px(*self.corner), 4, (0, 0, 255), -1)
        h = self.bheight if self.mode == "building" else self.height
        status = f"{self.mode} h={h:g} laps={c['laps']} corner={self.corner} {self.msg}"
        cv2.putText(img, status, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        cv2.putText(img, LEGEND, (6, SIZE - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1)
        return img


KEYS = {ord("g"): "gate", ord("b"): "building", ord("s"): "start", ord("r"): "restaurant", ord("c"): "customer"}


def main(name):
    if not courses.NAME.fullmatch(name):
        sys.exit("course name must be 1-32 chars of a-z 0-9 _ -")
    try:
        course = courses.load(name)
    except FileNotFoundError:
        course = {"gates": [], "laps": 0}
    except ValueError as e:
        sys.exit(f"cannot load {name}: {e}")
    ed = Editor(course, name)
    win = "course editor: " + name
    cv2.namedWindow(win)

    def mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN:
            ed.click(x, y)
        elif event == cv2.EVENT_RBUTTONDOWN:
            ed.right_click(x, y)

    cv2.setMouseCallback(win, mouse)
    print(HELP)
    while cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) >= 1:
        cv2.imshow(win, ed.render())
        k = cv2.waitKey(30) & 0xFF
        if k in (ord("q"), 27):
            break
        if k in KEYS:
            ed.mode, ed.corner = KEYS[k], None
        elif k == ord("u"):
            ed.undo()
        elif k in (ord("+"), ord("=")):
            ed.bump(1)
        elif k in (ord("-"), ord("_")):
            ed.bump(-1)
        elif k == ord("l"):
            ed.toggle_laps()
        elif k == ord("w"):
            print(ed.save()[1])
    cv2.destroyAllWindows()


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python editor.py NAME")
    main(sys.argv[1])
