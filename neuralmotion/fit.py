"""A ready movement for another body and another place: the hips come down on this seat, the hand goes to this tap, the feet stay where they
stood, and arms stay out of the body. NumPy only and in small pieces, so that it can run in a page beside everything else.

    fitter = Fitter(character, ready, holds, later)
    fitter.load(wish)       a Motion, or `later` while it is worked on, or None if there is no such movement
    fitter.work(0.005)      goes on for so many seconds; in every moment of the page

    fit(motion, character, wish)      the same at once

A wish is what a home asks for (NeuralHome, movements.py): {"clip": "sofa_sit", "seat": [x, y, z], "touch": [x, y, z], "head": "right",
"up": 0.0, "reverse": True}. Places are metres from the spot between the feet: to the left, up, ahead.

The movement does not say by itself what a hand is doing. motions/holds.json does: which hand is at a thing, on the lap or at the head, and
when; and the measures of Sam, for whom the movements were made (`python -m neuralmotion index` writes it).

Every result is judged by the measures of check.py. What is not good is said in about["misses"], in metres, degrees and g; and if the ready
movement is less bad on this body, it is given instead."""

import hashlib
import json
import time
from types import SimpleNamespace

import numpy as np
from nce.motion import matrices
from nce.rig import Rig
from nce.roles import FINGERS

from .plain import (
    SIDES,
    WAY,
    X,
    Y,
    D,
    angles,
    arc,
    back,
    bend,
    beyond,
    by,
    dot,
    eased,
    fine,
    frame,
    quats,
    ramp,
    soft,
    table,
    turned,
    unit,
    vectors,
    widest,
)
from .wishes import backwards, like_it, mirrored, other

VERSION = 2  # another number makes everything anew that a page has kept
EVERY = 3  # what has to be found out is found out on every third picture
ROOM = 0.016  # metres between an arm and the body
GIVE, LOOSE = 0.012, 0.05  # what a hand at its place may give way; and one that holds something in the air, a broom
TOUCHES = 0.004  # an arm that was in the body in the ready movement may stay so far in it
FACE, NOD = 0.115, 0.45  # metres from a hand to the face, and by how much the head goes out of its way at most, in radians
FAR = 0.35, 0.65  # metres a seat may be from where the ready movement has it, for sitting and for lying
# what is good enough, as in check.py, a little less where it is only known roughly here: metres, degrees and g
MOST = dict(seat=0.015, hand=0.02, foot=0.01, sole=0.008, floor=0.01, arm=0.018, joint=15.0, jolt=3.8, face=0.10, trunk=0.15)
QUICK, PASSING, LEAST = 12.0, 0.5, ("face", "trunk")
UP_FROM = dict(spine="hips", chest="spine", neck="chest", head="neck")
for _s in SIDES:
    UP_FROM.update({f"collar_{_s}": "chest", f"upper_arm_{_s}": f"collar_{_s}", f"forearm_{_s}": f"upper_arm_{_s}", f"hand_{_s}": f"forearm_{_s}"})
    UP_FROM.update({f"thigh_{_s}": "hips", f"shin_{_s}": f"thigh_{_s}", f"foot_{_s}": f"shin_{_s}", f"toes_{_s}": f"foot_{_s}"})
MAIN = ["hips", *UP_FROM]
ROUND = dict(hips=("hips", "thigh_l", "thigh_r"), spine=("hips", "spine", "chest"), chest=("spine", "chest", "neck"), head=("neck", "head"))
for _s in SIDES:
    ROUND.update({f"thigh_{_s}": (f"thigh_{_s}", f"shin_{_s}"), f"shin_{_s}": (f"thigh_{_s}", f"shin_{_s}")})
PIECES = "upper_arm", "forearm", "hand"
HIGH, WIDE = 10, 24  # how finely the skin round a bone is known: along it, and round it
# how much of the weight of a body lies between which joints, as in puppet.py
WEIGHT = [("hips", "spine", 0.142), ("spine", "chest", 0.139), ("chest", "neck", 0.216), ("neck", "head", 0.03), ("head", "head", 0.051)]
WEIGHT += [(f"{a}_{s}", f"{b}_{s}", w) for s in SIDES for a, b, w in (("upper_arm", "forearm", 0.028), ("forearm", "hand", 0.022))]
WEIGHT += [(f"{a}_{s}", f"{b}_{s}", w) for s in SIDES for a, b, w in (("thigh", "shin", 0.1), ("shin", "foot", 0.047), ("foot", "foot", 0.014))]


# ---- a body ----
class Shape:
    """What has to be known of a body: its joints, its soles and palms, how thick it is round every bone, and some points of its skin"""

    @classmethod
    def of(cls, c):
        """measures a character of the engine. In pieces: s = yield from Shape.of(c)"""
        s = cls()
        s.lifts = dict.fromkeys(SIDES, 0.0)
        roles, x, J, s.tall = c.roles, np.asarray(c.points, float), c.joints, float(c.tall)
        s.at = {r: J[roles[r]].astype(float) for r in MAIN if r in roles}
        mine, near = {roles[r]: MAIN.index(r) for r in s.at}, []
        for j in range(len(c.parent)):  # fingers belong to the hand, a bone without a name to the one it hangs on
            while j >= 0 and j not in mine:
                j = c.parent[j]
            near.append(mine.get(j, 0))
        near = np.array(near)
        main = near[c.main()]
        yield
        on = lambda *names: np.flatnonzero(np.isin(main, [MAIN.index(r) for r in names if r in s.at]))
        s.sole, s.tread, s.flat, s.palm, s.arm, floors = {}, {}, {}, {}, {}, []
        for k in SIDES:
            ankle, hand = s.at[f"foot_{k}"], s.at[f"hand_{k}"]
            i = on(f"foot_{k}", f"toes_{k}")
            # Some files have feet that point down, as in shoes with heels. Here every foot is known with its sole flat on the floor, and only the
            # finished movement gets the turn of the file back
            s.flat[k] = turned(np.array([slope(x[i], ankle), 0.0, 0.0]))
            level, floor, skin = ankle + (x[i] - ankle) @ s.flat[k].T, 0.0, 0.0
            # near the ankle the skin hangs on the shin too
            own = (c.weights[i] * np.isin(near[c.bones[i]], [MAIN.index(f"{r}_{k}") for r in ("foot", "toes")])).sum(1)
            if len(i) and s.flat[k][1, 2]:  # the shin does not turn along: so the sole is a little higher than the foot alone says
                floor, skin = level[:, 1].min(), (level[:, 1] * own + x[i, 1] * (1 - own)).min()
            if len(i):  # and a shin that leans ahead lifts the skin of the heel: by how much, for the sine of its angle
                y, z = (level - ankle)[:, 1], (level - ankle)[:, 2]
                heel = z < z.min() + 0.3 * np.ptp(z)
                y, z, own = y[heel], z[heel], own[heel]
                s.lifts[k] = float((y * own + (0.8 * y - 0.6 * z) * (1 - own)).min() - y.min()) / 0.6
            toes = (c.weights[i] * (near[c.bones[i]] == MAIN.index(f"toes_{k}"))).sum(1)
            low = level[:, 1] - floor < 0.35 * max(ankle[1] - floor, 0.03)
            level, toes = level[low], toes[low]
            if len(level) > 2:
                front, heel, middle = level[:, 2].max(), level[:, 2].min(), np.median(level[:, 0])
            else:  # no skin there: a foot of a usual shape
                front, heel, middle = ankle[2] + 0.15 * s.tall, ankle[2] - 0.045 * s.tall, ankle[0]
            if f"toes_{k}" in s.at:
                s.at[f"toes_{k}"] = ankle + s.flat[k] @ (s.at[f"toes_{k}"] - ankle)
            ball = s.at[f"toes_{k}"][2] if f"toes_{k}" in s.at else heel + 0.68 * (front - heel)
            s.sole[k] = np.array([[middle, skin, heel], [middle, skin, ball], [middle, skin, front]]) - ankle
            on_ball = np.flatnonzero(np.abs((level[:, 2] - heel) / (front - heel) - 0.675) < 0.175)
            j = on_ball[np.argsort(level[on_ball, 1])[:200]]
            j = j[spread_out(level[j], np.arange(len(j)), 40)] if len(j) else j
            s.tread[k] = level[j] - ankle, level[j] - s.at.get(f"toes_{k}", ankle), toes[j, None]
            floors.append(floor)
            s.palm[k] = np.array([WAY[k] * 0.075 * s.tall, -0.012, 0])
            if f"middle_1_{k}" in roles:
                s.palm[k] = (J[roles[f"middle_1_{k}"]] - hand) * 0.75 + [0, -0.012, 0]
        s.stands = s.tall - max(0.0, float(np.mean(floors)))  # how high the hips are on flat soles
        yield
        y, hip = x[:, 1], s.at["thigh_l"][1]
        arms = np.isin(main, [MAIN.index(f"{r}_{k}") for k in SIDES for r in ("upper_arm", "forearm", "hand")])
        s.round = {}
        for name, own in ROUND.items():
            one, several = on(name), np.flatnonzero(np.isin(main, [MAIN.index(r) for r in own]) & ~arms)
            yield
            s.round[name] = s.around(x, name, one, several)
            yield
        # what one sits and lies on, with the bones it hangs on
        i = on("hips", "spine", "thigh_l", "thigh_r")
        i = i[(y[i] > 0.70 * hip) & (x[i, 2] < s.at["hips"][2] + 0.03)]
        s.under = {}
        for kind, low in (("seat", 0.93), ("ground", 0.70)):
            k = spread_out(x, i[y[i] > low * hip], 300)
            w = np.zeros((len(k), len(MAIN)))
            for b in range(c.bones.shape[1]):
                np.add.at(w, (np.arange(len(k)), near[c.bones[k, b]]), c.weights[k, b])
            top = np.argsort(-w, 1)[:, :3]
            much = np.take_along_axis(w, top, 1)
            s.under[kind] = x[k], top, much / much.sum(1, keepdims=True)
            yield
        s.fingers = {k: list(s.chains(c, x, k)) for k in SIDES}
        yield
        for k in SIDES:
            s.arm[k] = []
            for r, most in (("upper_arm", 28), ("forearm", 30), ("hand", 20)):
                i, j = on(f"{r}_{k}"), s.at[f"{r}_{k}"]
                if r == "upper_arm":  # its upper half always touches the trunk
                    i = i[np.abs(x[i, 0]) > abs(0.45 * j[0] + 0.55 * s.at[f"forearm_{k}"][0])]
                if r == "hand" and s.fingers[k]:  # without the fingers, which bend
                    i = i[np.abs(x[i, 0] - j[0]) < max(abs(f[0][0]) for f in s.fingers[k]) + 0.01]
                s.arm[k].append(x[spread_out(x, i, most)] - j)
            yield
        s.face = s.front(x[on("head")] - s.at["head"])
        return s

    @staticmethod
    def chains(c, x, k):
        """every finger as the steps from the wrist to its first joint, from there to the next one, and so on to its tip"""
        main = c.main()
        for f in FINGERS:
            j = [c.roles[r] for q in (1, 2, 3) if (r := f"{f}_{q}_{k}") in c.roles]
            if j:
                last = x[main == j[-1]] - c.joints[j[-1]]
                tip = last[np.argmax((last * last).sum(1))] if len(last) else np.array([WAY[k] * 0.02, 0, 0])
                yield [c.joints[a] - c.joints[b] for a, b in zip(j, [c.roles[f"hand_{k}"], *j])] + [tip]

    @staticmethod
    def front(x):
        """some points of the skin from the chin to the eyes, by the usual proportions of a head. x: its skin, from its joint"""
        if not len(x):
            return np.zeros((0, 3))
        wide = np.abs(x[:, 0]).max()
        y = x[:, 1].max() - 1.99 * wide  # the mouth
        near = x[(np.abs(x[:, 1] - y) < 0.24 * wide) & (np.abs(x[:, 0]) < 0.4 * wide), 2]
        d = x - [0, y + 0.03, near.max() if len(near) else 1.3 * wide]
        return x[spread_out(x, np.flatnonzero((np.sqrt((d * d).sum(1)) < 0.085) & (d[:, 2] > -0.05)), 40)]

    def around(self, x, name, own, i):
        """how far the skin is from the line in the middle of a bone, for so many heights and directions"""
        a, ends = self.at[name], {"thigh": "shin", "shin": "foot"}
        low, high = np.percentile(x[own, 1], [2, 98]) if len(own) > 9 else (a[1] - 0.05, a[1] + 0.05)
        if name[:-2] in ends:
            middle = (a + self.at[ends[name[:-2]] + name[-2:]]) / 2
        else:
            z = x[i[(np.abs(x[i, 0] - a[0]) < 0.10) & (x[i, 1] > low) & (x[i, 1] < high)], 2]
            middle = np.array([a[0], 0, (z.min() + z.max()) / 2 if len(z) else a[2]])
        i = i[(x[i, 1] > low - 0.03) & (x[i, 1] < high + 0.03)]
        i = i[:: 1 + len(i) // 3000]
        d = x[i] - middle
        row = (high - low) / (HIGH - 1)
        h = np.rint((x[i, 1] - low) / row).astype(int)
        g = np.rint((np.arctan2(d[:, 0], d[:, 2]) / (2 * np.pi) + 0.5) * WIDE).astype(int) % WIDE
        far = np.zeros((HIGH, WIDE))
        for more in range(-3, 4):  # a point counts for all heights within 2 cm; a coarse skin would leave holes
            at = (np.abs(low + (h + more) * row - x[i, 1]) < max(0.02, 0.51 * row)) & (h + more >= 0) & (h + more < HIGH)
            np.maximum.at(far, (h[at] + more, g[at]), np.hypot(d[at, 0], d[at, 2]))
        full = [k for k in range(HIGH) if (far[k] > 0).sum() > 3]
        for k in full:
            known = np.flatnonzero(far[k] > 0)
            far[k] = np.interp(np.arange(WIDE), known, far[k, known], period=WIDE)
        for k in range(HIGH):
            if k not in full and full:
                far[k] = far[min(full, key=lambda f: abs(f - k))]
        return np.array([middle[0] - a[0], middle[2] - a[2]]), low - a[1], high - a[1], far

    # ---- as a file ----
    def table(self):
        """what is needed of the body a movement was made for"""
        nice = lambda v: np.round(v, 4).tolist()
        known = dict(tall=round(self.tall, 4), stands=round(self.stands, 4), joints={r: nice(p) for r, p in self.at.items()})
        known.update(sole={k: nice(v) for k, v in self.sole.items()}, palm={k: nice(v) for k, v in self.palm.items()})
        known["arm"] = {k: [np.round(p, 3).tolist() for p in v] for k, v in self.arm.items()}
        known["fingers"] = {k: [nice(np.array(f)) for f in v] for k, v in self.fingers.items()}
        known["round"] = {r: [nice(m), round(low, 4), round(high, 4), np.round(far, 3).tolist()] for r, (m, low, high, far) in self.round.items()}
        return known

    @classmethod
    def known(cls, d):
        s = cls()
        s.lifts = dict.fromkeys(SIDES, 0.0)
        s.tall, s.stands, s.at = d["tall"], d["stands"], {r: np.array(p) for r, p in d["joints"].items()}
        s.sole, s.palm = ({k: np.array(v) for k, v in d[w].items()} for w in ("sole", "palm"))
        s.arm, s.fingers = ({k: [np.array(p) for p in v] for k, v in d[w].items()} for w in ("arm", "fingers"))
        s.round = {r: (np.array(m), low, high, np.array(far)) for r, (m, low, high, far) in d["round"].items()}
        return s

    # ---- what is asked of it ----
    def radius(self, name, u, g):
        """how far the skin is from the middle, u: 0 to 1 along the bone, g: direction in radians"""
        far = self.round[name][3]
        u, g = np.clip(u, 0, 1) * (HIGH - 1), (g / (2 * np.pi) + 0.5) * WIDE
        a, b = np.minimum(u.astype(int), HIGH - 2), np.floor(g).astype(int)
        p, q = u - a, g - b
        b, c = b % WIDE, (b + 1) % WIDE
        return (far[a, b] * (1 - q) + far[a, c] * q) * (1 - p) + (far[a + 1, b] * (1 - q) + far[a + 1, c] * q) * p

    def inside(self, name, d):
        """d: points as this bone sees them, any x 3. How deep they are in it, and the way out"""
        m, low, high, _ = self.round[name]
        x, z, y = d[..., 0] - m[0], d[..., 2] - m[1], d[..., 1]
        r = np.sqrt(x * x + z * z)
        over = np.maximum(np.maximum(low - y, y - high), 0)
        deep = self.radius(name, (y - low) / (high - low), np.arctan2(x, z)) - r - 3 * over
        r = np.maximum(r, 1e-6)
        return deep, np.stack((x / r, 0 * r, z / r), -1)

    def long(self, a, b):
        return float(np.linalg.norm(self.at[b] - self.at[a]))

    def before(self):
        """where somebody who stands holds a thing with both hands, as Body.before has it: how high, and how far the front of the trunk is"""
        low, front = self.at["thigh_l"][1], []
        for name in ("hips", "spine", "chest"):
            m, *_, far = self.round[name]
            front.append(self.at[name][2] + m[1] + far[:, WIDE // 2].max())
        return np.array([0, low + 0.33 * (self.at["neck"][1] - low) - self.tall + self.stands, max(front)])


def slope(foot, ankle):
    """how far this foot is tilted in its file: the engine's own rule, asked with the points of one foot. A whole Rig would take a third of a
    second at once"""
    one = SimpleNamespace(v=foot, main=np.zeros(len(foot), int), kids=lambda j: [0], rest=[ankle])
    return Rig.slope(one, [0, 0, 0, 0]) if len(foot) else 0.0


def spread_out(x, i, most):
    """so many of these points, as evenly over the skin as a grid can do it"""
    if len(i) <= most:
        return i
    i = i[:: 1 + len(i) // 3000]  # a fine skin is thinned first, for speed
    y = x[i] - x[i].min(0)
    low, high = 1e-4, float(y.max()) + 1e-6
    cells = lambda size: (np.floor(y / size).astype(np.int64) * [1, 1 << 20, 1 << 40]).sum(1)
    for _ in range(12):
        middle = (low + high) / 2
        low, high = (middle, high) if len(np.unique(cells(middle))) > most else (low, middle)
    return i[np.unique(cells(high), return_index=True)[1]]


def moved(old, new, name, d):
    """a place as a bone of the old body sees it, for the new body: as far from its skin as it was"""
    (m0, low0, high0, _), (m1, low1, high1, _) = old.round[name], new.round[name]
    x, z, y = d[:, 0] - m0[0], d[:, 2] - m0[1], d[:, 1]
    g, u = np.arctan2(x, z), (y - low0) / (high0 - low0)
    r = np.sqrt(x * x + z * z) + new.radius(name, u, g) - old.radius(name, u, g)
    y = np.where(u < 0, y - low0 + low1, np.where(u > 1, y - high0 + high1, low1 + u * (high1 - low1)))
    return np.stack((m1[0] + np.sin(g) * r, y, m1[1] + np.cos(g) * r), 1)


# ---- what the hands do ----
def curve(keys, n):
    if not keys:
        return np.zeros(n)
    at, value = np.array(keys, float).T
    return np.clip(soft(np.interp(np.arange(n), at, value), 1.5), 0, 1)


class Holds:
    """what the notes in holds.json say about one movement, picture by picture"""

    def __init__(self, d, n, mirror=False):
        side = lambda s: other(f"_{s}")[1] if mirror else s
        name = other if mirror else str
        self.on, self.lap, self.near, self.free = {}, {}, {}, {}
        for s in SIDES:
            own = dict(d.get(side(s), {}))
            self.on[s], self.lap[s] = curve(own.pop("on", 0), n), curve(own.pop("lap", 0), n)
            self.near[s] = [(name(r), curve(k, n)) for r, k in own.items()]
            self.free[s] = curve(d.get(f"free_{side(s)}", 0), n)
        self.rest, self.kind = curve(d.get("rest", 0), n), d.get("kind", "seat")

    def shares(self, s):
        """how much of a hand belongs to a place in the room, and to which parts of the body"""
        on, lap = self.on[s], self.lap[s]
        parts = [(r, w) for r, w in self.near[s] if w.any()]
        room = on * (1 - np.max([w for _, w in parts], 0)) if parts else on
        whole = np.maximum(room + sum(w for _, w in parts) + lap, 1.0)
        parts = [(r, w / whole) for r, w in parts]
        if lap.any():
            parts.append((f"thigh_{s}", lap / whole))
        return room / whole, parts


# ---- the fitting ----
class Fit:
    """One movement for one body and one wish. `run` is a generator: every step of it is a small piece, and its value is the new Motion.
    here: from this standing place. If not, only heights are fitted, and about["seat"] or about["touch"] says where the seat or the thing has
    to be, so that one can stand a little further on (NeuralHome does). A seat that is too far away is taken like that anyway"""

    def __init__(self, motion, old, new, holds, seat=None, touch=None, up=None, here=True):
        self.m, self.old, self.new, self.holds = motion, old, new, holds
        self.n, self.loop = len(motion.hips), motion.loop
        about = motion.about
        self.seat = np.array(about["seat"], float) if "seat" in about else None
        self.to_seat = np.subtract(seat, self.seat) if seat is not None and self.seat is not None else np.zeros(3)
        far = np.hypot(self.to_seat[0], self.to_seat[2])
        if not here or far > (0 if holds.kind == "ground" else FAR["lie" in about]):
            self.to_seat[[0, 2]] = 0
        self.thing = np.array(about["touch"][0]["at"], float) if about.get("touch") else None
        self.to_thing = np.subtract(touch, self.thing) if touch is not None and self.thing is not None else np.zeros(3)
        if not here and self.seat is None:
            self.to_thing[[0, 2]] = 0
        self.ends = about.get("ends", (0, 0, 0))[1]  # how high the floor is there, for a step up
        self.rise = 0.0 if up is None else up - self.ends
        self.names = [r for r in MAIN if r in motion.bones and r in new.at and r in old.at]
        self.k = {r: j for j, r in enumerate(self.names)}
        self.up = []
        for r in self.names:
            while r in UP_FROM and (r := UP_FROM[r]) not in self.k:
                pass
            self.up.append(self.k[r] if r != self.names[len(self.up)] else -1)
        self.size = new.stands / old.stands

    def places(self, body, R, hips):
        P = np.empty((len(R), len(self.names), 3))
        P[:, 0] = hips
        for j, r in enumerate(self.names[1:], 1):
            u = self.up[j]
            P[:, j] = P[:, u] + R[:, u] @ (body.at[r] - body.at[self.names[u]])
        return P

    def run(self):
        m, old, n = self.m, self.old, self.n
        self.R0, j = np.empty((n, len(self.names), 3, 3)), [m.bones.index(r) for r in self.names]
        for a in range(0, n, 150):
            self.R0[a : a + 150] = matrices(m.turns[a : a + 150][:, j])
            yield
        self.H0 = m.hips * old.tall
        self.P0 = self.places(old, self.R0, self.H0)
        yield
        self.bends = {}
        for body in (old, self.new):
            for s in SIDES:
                self.bends[body, s] = self.bent_fingers(body, s)
                yield
        self.shares = {s: self.holds.shares(s) for s in SIDES}
        self.stay = (self.seat is not None or self.thing is not None) or 0  # it happens at a place of the room, so nothing grows with the body
        self.lean, self.bent = np.zeros((n, 3)), np.zeros((n, 3))  # how much more the trunk leans, and how much of that is at the hips
        self.crouch()
        yield
        self.feet()
        yield
        self.stand()
        yield
        self.at = np.arange(0, n, EVERY) if self.loop else np.unique(np.r_[np.arange(0, n - 1, EVERY), n - 1])
        self.elbow, self.aside = {s: np.zeros(len(self.at)) for s in SIDES}, {s: np.zeros((len(self.at), 3)) for s in SIDES}
        self.away, self.nod = np.zeros((len(self.at), 3)), np.zeros((len(self.at), 3))
        yield from self.settle()
        yield from self.clear()
        R, P = yield from self.whole()
        more = yield from self.missed(R, P)
        if len(more):  # an arm that goes quickly past the body is in it between two of the pictures looked at
            was, self.at = self.at, np.unique(np.r_[self.at, more])
            known = lambda v: fine(v, was, n, self.loop)[self.at]
            self.elbow, self.aside = {s: known(v) for s, v in self.elbow.items()}, {s: known(v) for s, v in self.aside.items()}
            self.away, self.nod = known(self.away), known(self.nod)
            yield from self.clear()
            R, P = yield from self.whole(1.7)  # the pictures are close together there, so what was found is rougher
        self.stands = self.standing(R, P)
        self.faults = yield from self.judge(R, P)
        return (yield from self.motion(R))

    def whole(self, smooth=1.0):
        """what was found out at some pictures, for all of them"""
        every = lambda v: soft(fine(v, self.at, self.n, self.loop), smooth, self.loop)
        few = self.elbow, self.aside, self.away, self.nod
        self.elbow, self.aside = {s: every(v) for s, v in self.elbow.items()}, {s: every(v) for s, v in self.aside.items()}
        self.away, self.nod = every(self.away), every(self.nod)
        yield
        R, P = yield from self.pose(np.arange(self.n))
        self.elbow, self.aside, self.away, self.nod = few
        return R, P

    def missed(self, R, P):
        """the pictures between those of `at` where an arm is in the body, and the ones beside them"""
        i, out = self.at[:-1] + np.diff(self.at) // 2, []
        for s in SIDES:
            deep = (yield from self.deepest(s, i, R[i], P[i]))[0]
            was = (yield from self.deepest(s, i, self.R0[i], self.P0[i], self.old))[0]
            out.append(i[deep > np.maximum(was, 0) + 0.010])
        out = np.concatenate(out)
        return np.unique(np.clip(np.r_[out - 1, out, out + 1], 0, self.n - 1)) if len(out) else out

    def bent_fingers(self, body, s):
        """points of the fingers as the hand sees them, for every picture: they bend, and hang beside the thigh with their tips turned to it"""
        m, up, out = self.m, back(self.R0[:, self.k[f"hand_{s}"]]), []
        for name, steps in zip(FINGERS, body.fingers[s]):
            p, F = np.broadcast_to(steps[0], (self.n, 3)), np.broadcast_to(np.eye(3), (self.n, 3, 3))
            for q, step in enumerate(steps[1:], 1):
                if f"{name}_{q}_{s}" in m.bones:
                    F = up @ matrices(m.turns[:, m.bones.index(f"{name}_{q}_{s}")])
                p = p + F @ step
                out.append(p - 0.008 * F[:, :, 1])  # the side of the palm, not the bone
        return np.stack(out, 1) if out else np.zeros((self.n, 0, 3))

    def arm_points(self, s, i, R, P, body, pieces):
        """points of the skin of an arm at the pictures i, len(i) x any x 3"""
        x = [P[:, j, None] + body.arm[s][q] @ back(R[:, j]) for q, j in ((PIECES.index(r), self.k[f"{r}_{s}"]) for r in pieces)]
        h = self.k[f"hand_{s}"]
        x.append(P[:, h, None] + self.bends[body, s][i] @ back(R[:, h]))
        return np.concatenate(x, 1)

    # ---- hips and feet ----
    def crouch(self):
        """for what is further down than in the ready movement, or for longer legs, knees and back bend more, as `low` in things.py has it; and
        the other way round"""
        self.low = np.zeros(self.n)
        if self.thing is not None and self.seat is None:
            deep = lambda y, body: np.clip(0.80 * body.stands / 0.88 - y, 0, 0.75 * body.stands / 0.88)
            much = np.max([self.shares[s][0] for s in SIDES], 0)
            self.low = (deep(self.thing[1] + self.to_thing[1], self.new) - deep(self.thing[1], self.old)) * much
        self.tilt = np.outer(0.55 * self.low / (self.new.stands / 0.88), X)

    def feet(self):
        """the ball of every foot stays where it was, and what of the foot was lowest is as high as before"""
        k, self.goal, self.stretch, self.aloft, come = self.k, {}, {}, {}, {}
        for s in SIDES:
            foot, toes = k[f"foot_{s}"], k.get(f"toes_{s}", k[f"foot_{s}"])
            ankle, lowest = self.P0[:, foot], []
            for body in (self.old, self.new):
                heel, ball, tip = body.sole[s]
                ball_ = self.R0[:, foot] @ ball
                lowest.append(
                    (np.min([(self.R0[:, foot] @ heel)[:, 1], ball_[:, 1], ball_[:, 1] + (self.R0[:, toes] @ (tip - ball))[:, 1]], 0), ball_)
                )
            (low0, ball0), (low1, ball1) = lowest
            grow = 1.0 if self.stay else self.size
            home = (self.new.at[f"foot_{s}"] + self.new.sole[s][1]) - grow * (self.old.at[f"foot_{s}"] + self.old.sole[s][1])
            self.home = home * [0, 0, 1]
            g = (ankle + ball0) * [grow, 1, grow] - ball1 + home * [1, 0, 1]
            g[:, 1] = ankle[:, 1] + low0 - low1
            self.aloft[s] = soft(ramp((ankle[:, 1] + low0 - max(self.ends, 0) - 0.01) / 0.08), 1.0, self.loop)
            if self.rise:  # a step onto something higher or lower than it was: on the way down the foot finds it there
                high = ankle[:, 1] + low0
                top = high.argmax()
                land = top + np.flatnonzero(high[top:] < self.ends + 0.01)[0]
                come[s] = ramp((np.arange(self.n) - top) / (land - top))
            self.goal[s] = g
            long = self.old.long(f"thigh_{s}", f"shin_{s}") + self.old.long(f"shin_{s}", f"foot_{s}")
            d = self.P0[:, k[f"thigh_{s}"]] - ankle
            self.stretch[s] = np.sqrt((d * d).sum(1)) / long
        for s, o in ("lr", "rl") if come else ():  # the second foot, still in the air, goes along with the hips, which are half way there
            self.goal[s][:, 1] += self.rise * (come[s] + (1 - come[s]) * self.aloft[s] * come[o] / 2)
        self.risen = self.rise * sum(come.values(), np.zeros(self.n)) / 2

    def leg(self, s):
        return self.new.long(f"thigh_{s}", f"shin_{s}"), self.new.long(f"shin_{s}", f"foot_{s}")

    def hip_joint(self, s):
        """from the hips to the joint of a leg"""
        return by(turned(self.tilt), self.R0[:, 0] @ (self.new.at[f"thigh_{s}"] - self.new.at["hips"]))

    def stand(self):
        """The hips. Their height: so that the legs are bent as much as they were. Ahead and aside: where they were, and on their way to the
        seat as far along as they were"""
        old, new, H0, n = self.old, self.new, self.H0, self.n
        top, home0, home1 = H0[0], old.at["hips"], new.at["hips"]
        H = H0 + (home1 - home0) * [1, 0, 1] if self.stay and self.seat is None else H0 * ([1, 1, 1] if self.stay else [self.size, 1, self.size])
        rest, self.shift = self.holds.rest, np.zeros((n, 3))
        if self.seat is not None:
            full = rest > 0.98
            middle = np.median(H0[full], 0)
            down = ramp(np.clip((top[1] - H0[:, 1]) / (top[1] - middle[1]), 0, 1))
            for c in (0, 2):
                far, way = middle[c] - top[c], down
                if "lie" in self.m.about and c == 0:
                    way = self.turning()
                elif abs(far) > 0.25:
                    way = np.clip((H0[:, c] - top[c]) / far, -0.05, 1.05)
                self.shift[:, c] = self.to_seat[c] * way
                H[:, c] += self.shift[:, c] + (home1[c] - home0[c]) * (1 - down)
            base = H0[:, 1] + self.to_seat[1] * down
        else:
            base = H0[:, 1] * (1 if self.stay else self.size) + self.risen
        high, sure = 1e-3 * base, np.full(n, 1e-3)
        for s in SIDES:
            d, stood = self.goal[s] - H - self.hip_joint(s), 1 - self.holds.free[s]
            long = np.minimum(self.stretch[s], 0.9975) * sum(self.leg(s))
            out = np.maximum(1 - np.minimum(self.stretch[s], 0.9975) ** 2, 0.003)
            y = self.goal[s][:, 1] - self.hip_joint(s)[:, 1] + np.sqrt(np.maximum(long**2 - d[:, 0] ** 2 - d[:, 2] ** 2, 0.04 * long**2))
            high, sure = high + y * stood / out**2, sure + stood / out**2
        other = soft((high / sure - base) * (1 - rest), 5.0 if self.rise else 1.0, self.loop)  # legs that lie flat say nothing about the height
        H[:, 1] = base + other - 0.55 * self.low
        self.H = self.reached(H)

    def turning(self):
        """0 to 1: how far somebody who lies down has turned to the side of the bed: only then they move along it"""
        side, long = self.R0[:, 0, 2, 0], self.R0[:, 0, 0, 1]  # how far their left side looks back, and their head is to the side
        angle = np.arcsin(np.clip(np.maximum(np.abs(side), np.abs(long)), 0, 1))
        a, b = self.m.parts.get("loop", (0, self.n))
        return np.clip(soft(angle, 3.0) / np.median(angle[a:b]), 0, 1)

    def reached(self, H):
        """no leg may be longer than it is: the hips come down a little before"""
        need = np.zeros(self.n)
        for s in SIDES:
            T = H + self.hip_joint(s)
            d, most = T - self.goal[s], (0.985 if self.rise else 0.997) * sum(self.leg(s))  # a knee that gets quite straight jerks
            high = d[:, 1] - np.sqrt(np.maximum(most**2 - d[:, 0] ** 2 - d[:, 2] ** 2, 0.04 * most**2))
            need = np.maximum(need, high * (1 - self.holds.free[s]))
        need = np.maximum(need, 0) * (1 - self.holds.rest)  # who sits does not come down: short legs dangle
        if need.max() > 1e-4:
            H = H - np.outer(soft(widest(need, 6, self.loop), 1.5, self.loop), Y)
        return H

    # ---- the pose ----
    def pose(self, i, arms=True, some=60):
        """the body at the pictures i, some of them at a time. elbow, aside and away are known for just these pictures"""
        R, P = np.empty((len(i), *self.R0.shape[1:])), np.empty((len(i), *self.P0.shape[1:]))
        for a in range(0, len(i), some):
            c = slice(a, a + some)
            r, p = yield from self.body(i[c], self.away[c], self.nod[c])
            if arms:
                yield from self.arms(i[c], r, p, {s: v[c] for s, v in self.elbow.items()}, {s: v[c] for s, v in self.aside.items()})
            R[c], P[c] = r, p
        return R, P

    def body(self, i, away, nod):
        """trunk and legs at the pictures i"""
        k, R = self.k, self.R0[i].copy()
        tilt = turned(self.tilt[i])
        lean = self.lean[i] + away
        chest, spine = turned(lean) @ tilt, turned(0.55 * lean) @ tilt
        neck, head = turned(0.5 * nod) @ chest, turned(nod) @ turned(0.6 * lean) @ tilt
        for r, j in k.items():
            if r in ("hips", "thigh_l", "thigh_r"):
                R[:, j] = tilt @ R[:, j]
            elif not r.startswith(("shin", "foot", "toes")):
                R[:, j] = (spine if r == "spine" else head if r == "head" else neck if r == "neck" else chest) @ R[:, j]
        yield
        P = self.places(self.new, R, self.H[i])
        yield
        for s in SIDES:
            a, b, c = (k[f"{r}_{s}"] for r in ("thigh", "shin", "foot"))
            free = self.holds.free[s][i][:, None]
            goal = self.goal[s][i]
            if free.any():  # a leg in the air, or lying, is turned as it was; but not lower than it was
                own = P[:, c].copy()
                sole = lambda body, foot: (foot[:, None] + (body.sole[s] @ back(self.R0[i][:, c])))[..., 1].min(1)
                was = sole(self.old, self.P0[i][:, c])
                own[:, 1] += np.maximum(np.minimum(was, 0.03) - sole(self.new, own), 0)
                goal = goal * (1 - free) + own * free
            low = self.low[i][:, None]
            line0 = self.P0[i][:, c] - self.P0[i][:, a]
            pole = np.cross(-self.R0[i][:, a] @ X, unit(line0))
            pole = by(arc(line0, goal - P[:, a]), pole) + X * WAY[s] * 1.5 * np.clip(low, 0, 0.5)
            yield
            P[:, b], P[:, c] = bend(P[:, a], goal, *self.leg(s), pole)
            self.lay(R, P, a, b, c, -X, np.cross(P[:, c] - P[:, a], pole))
            axis, low, high = table(f"foot_{s}")
            own, was = angles(back(R[:, b]) @ R[:, c], axis), angles(back(self.R0[i][:, b]) @ self.R0[i][:, c], axis)
            far = np.clip(own, np.minimum(low, was), np.maximum(high, was)) - own
            if np.abs(far).max() > 0.01:  # what the ankle cannot do: in the air the foot goes along with its shin, on the floor the heel comes up
                air = self.aloft[s][i][:, None]
                more = R[:, c] @ turned(far * air + np.maximum(far, 0) * X * (1 - air) * 1.3) @ back(R[:, c])
                if f"toes_{s}" in k:
                    toes = k[f"toes_{s}"]
                    R[:, toes] = R[:, c] @ turned(far * air) @ back(R[:, c]) @ R[:, toes]
                ball = by(R[:, c], self.new.sole[s][1])
                goal = goal + (ball - by(more, ball)) * (1 - air)
                R[:, c] = more @ R[:, c]
                P[:, b], P[:, c] = bend(P[:, a], goal, *self.leg(s), pole)
                self.lay(R, P, a, b, c, -X, np.cross(P[:, c] - P[:, a], pole))
            if f"toes_{s}" in k:
                P[:, k[f"toes_{s}"]] = P[:, c] + by(R[:, c], self.new.at[f"toes_{s}"] - self.new.at[f"foot_{s}"])
            yield
        return R, P

    def lay(self, R, P, a, b, c, hinge, new):
        """two bones turned so that their ends are where P has them, and the joint between them is a hinge"""
        for j, e in ((a, b), (b, c)):
            line = self.new.at[self.names[e]] - self.new.at[self.names[j]]
            R[:, j] = frame(P[:, e] - P[:, j], new) @ frame(line[None], hinge[None])[0].T

    def settle(self):
        """down on the seat, with the weight over the feet, and as near to the thing as the arms need"""
        i, rest = self.at, self.holds.rest
        whole = sum(w for *_, w in WEIGHT)
        weight = lambda P: sum(w * (P[:, self.k[a]] + P[:, self.k[b]]) for a, b, w in WEIGHT if a in self.k and b in self.k) / 2 / whole
        for turn in range(8):
            R, P = yield from self.pose(i, arms=False)
            most = 0.0
            if rest.any():
                on = rest[i] > 0.98
                low = np.zeros(len(i))
                low[on] = yield from self.lowest(R[on], P[on])
                off = np.where(on, self.seat[1] + self.to_seat[1] - low, 0)
                if on.any() and not on.all():  # on the way there it is as far off as at the moment of sitting down
                    off = np.interp(np.arange(len(i)), np.flatnonzero(on), off[on])
                off = soft(fine(off, i, self.n), 1.0) * rest
                self.H[:, 1] += off
                most = np.abs(off).max()
            if turn < 6:
                grow = 1.0 if self.stay else self.size
                off = (weight(self.P0[i]) * grow + self.home + self.shift[i] - weight(P)) * [1, 0, 1]
                off = soft(fine(off * (1 - rest[i])[:, None], i, self.n, self.loop), 2.0, self.loop)
                self.H = self.reached(self.H + 0.9 * off)
                yield
                most = max(most, np.abs(off).max())
                most = max(most, 0.3 * self.bow(i, R, P))
                yield
            if most < 0.004:
                break

    def lowest(self, R, P, most=25):
        """how high the lowest point of the skin is that one sits or lies on"""
        x, bones, much = self.new.under[self.holds.kind]
        cols = np.array([self.k.get(r, 0) for r in MAIN])[bones]
        d = x[:, None] - np.array([self.new.at[self.names[c]] for c in range(len(self.names))])[cols]
        out = []
        for a in range(0, len(R), most):
            up = R[a : a + most, :, 1][:, cols]
            out.append((((up * d).sum(-1) + P[a : a + most, :, 1][:, cols]) * much).sum(-1).min(1))
            yield
        return np.concatenate(out) if out else np.zeros(0)

    def bow(self, i, R, P):
        """the trunk leans towards what is too far for the arms, and less than before if the thing is nearer or higher now"""
        by_, sure = np.zeros((len(i), 3)), np.zeros(len(i))
        for s in SIDES:
            room = self.shares[s][0][i]
            held = room > 0.97
            if not held.any():
                continue
            a, h = self.k[f"upper_arm_{s}"], self.k[f"hand_{s}"]
            long = [b.long(f"upper_arm_{s}", f"forearm_{s}") + b.long(f"forearm_{s}", f"hand_{s}") for b in (self.old, self.new)]
            wrist = self.in_room(s, i) - self.R0[i][:, h] @ self.new.palm[s]
            d, d0 = wrist - P[:, a], self.P0[i][:, h] - self.P0[i][:, a]
            far, was = np.sqrt((d * d).sum(1)), np.sqrt((d0 * d0).sum(1)) / long[0]
            more = np.maximum(far - np.maximum(was, 0.955) * long[1], 0)
            if np.abs(self.to_thing).max() > 0.03:
                more += np.minimum(far - np.minimum(was, 0.9) * long[1], 0)
            c = P[:, a] - P[:, self.k["spine"]]
            by_ += np.cross(c, unit(d)) * (more * held / np.maximum((c * c).sum(1), 0.04))[:, None]
            sure = np.maximum(sure, held)
        if not sure.any():
            return 0.0
        known = np.flatnonzero(sure)  # on the way there and back it leans as much as at the thing, times how far the hand is there
        at = np.arange(len(i))
        by_ = np.stack([np.interp(at, known, by_[known, c]) for c in range(3)], 1)
        up = R[:, self.k["chest"], :, 1]
        stoop = np.stack((up[:, 2], 0 * at, -up[:, 0]), 1)  # how far it is from upright, and which way
        less = -dot(by_, unit(stoop))[:, 0]
        by_ += unit(stoop) * np.maximum(less - np.sqrt((stoop**2).sum(1)), 0)[:, None]
        way = np.max([self.shares[s][0] for s in SIDES], 0)
        more = soft(fine(soft(by_, 1.0, self.loop), i, self.n, self.loop), 2.0, self.loop) * way[:, None]
        less = lambda v, most: v * np.minimum(1, most / np.maximum(np.sqrt((v * v).sum(1)), 1e-9))[:, None]
        self.lean = less(self.lean + 0.7 * more, 0.75)
        if self.seat is None:  # who stands bends at the hips too
            self.bent = less(self.bent + 0.4 * more, 0.7)
            self.tilt = np.outer(0.55 * self.low / (self.new.stands / 0.88), X) + self.bent
        return np.sqrt((more * more).sum(1)).max()

    # ---- arms ----
    def in_room(self, s, i):
        """where the palm belongs that does something in the room"""
        h = self.k[f"hand_{s}"]
        palm = self.P0[i][:, h] + self.R0[i][:, h] @ self.old.palm[s]
        if self.thing is not None:
            t = next((t for t in self.m.about["touch"] if t["hand"] == s), None)
            if t is None:
                return palm + self.to_thing
            k = min(round(t["start"] * self.m.fps), self.n - 1)
            first = self.P0[k, h] + self.R0[k, h] @ self.old.palm[s]
            to = self.to_thing + (np.subtract(t["palm"], first) if "palm" in t else 0)  # the ready movement misses it by some millimetres itself
            if not self.m.about.get("before"):
                return palm + to
            # taken from its place and held before the body: there it goes by the body, and at its place by the place
            own = ramp((np.sqrt(((palm - first) ** 2).sum(1)) - 0.05) / 0.20)[:, None]
            return palm + to * (1 - own) + (self.new.before() + [0, 0, 0.013] - self.old.before()) * own
        if self.seat is not None:
            return palm + self.shift[i] + np.outer(self.holds.rest[i], [0, self.to_seat[1], 0])
        high = lambda b: b.at["upper_arm_l"][1] - b.tall + b.stands  # of the shoulders, when somebody stands
        return palm * [self.size, high(self.new) / high(self.old), self.size]

    def pieces(self, name, i, palm):
        """on which bone a hand on the body really is, and how much: one that strokes from the belly to the hips comes past other skin than that
        of the hips, though the notes name only them"""
        trunk = [r for r in ("hips", "spine", "chest") if r in self.k]
        if name not in trunk:
            return [(name, 1.0)]
        out = []
        for r in trunk:
            _, low, high, _ = self.old.round[r]
            y = by(back(self.R0[i][:, self.k[r]]), palm - self.P0[i][:, self.k[r]])[:, 1]
            out.append(1e-3 + ramp(1 - np.maximum(np.maximum(low - y, y - high), 0) / 0.05))
        return list(zip(trunk, out / np.sum(out, 0)))

    def aims(self, s, i, R, P):
        """where the palm belongs, and how the hand is turned"""
        k, h = self.k, self.k[f"hand_{s}"]
        R0, P0 = self.R0[i], self.P0[i]
        palm0, own = P0[:, h] + R0[:, h] @ self.old.palm[s], P[:, h] + R[:, h] @ self.new.palm[s]
        room, parts = self.shares[s]
        room = room[i]
        to, turn, body = (self.in_room(s, i) - own) * room[:, None], np.zeros((len(i), 3)), 0 * room
        for name, whole in parts:
            for role, w in self.pieces(name, i, palm0):
                w, j = w * whole[i], k[role]
                place = moved(self.old, self.new, role, by(back(R0[:, j]), palm0 - P0[:, j]))
                to += (P[:, j] + by(R[:, j], place) - own) * w[:, None]
                turn += vectors(R[:, j] @ back(R0[:, j])) * w[:, None]
            body = body + whole[i]
        free = np.clip(1 - room - body, 0, 1)[:, None]
        turn += vectors(R[:, k["chest"]] @ back(R0[:, k["chest"]])) * free
        return own + to, turned(turn) @ R0[:, h]

    def arms(self, i, R, P, elbow, aside):
        """both arms at the pictures i, in place"""
        k = self.k
        for s in SIDES:
            a, b, c = (k[f"{r}_{s}"] for r in PIECES)
            palm, hand = self.aims(s, i, R, P)
            yield
            R0, line0 = self.R0[i], self.P0[i][:, c] - self.P0[i][:, a]
            pole0 = np.cross(R0[:, a] @ (WAY[s] * Y), unit(line0))
            along = R[:, k["chest"]] @ back(R0[:, k["chest"]])  # the elbow is where it was, as the chest sees it
            line0, pole0 = by(along, line0), by(along, pole0)
            S, long = P[:, a], (self.new.long(f"upper_arm_{s}", f"forearm_{s}"), self.new.long(f"forearm_{s}", f"hand_{s}"))
            palm = palm + aside[s]
            line, H = WAY[s] * X, hand
            for _ in range(3):  # what the wrist cannot do moves the palm
                wrist = self.nearer(S, palm - H @ self.new.palm[s], sum(long))
                u = unit(wrist - S)
                pole = by(turned(u * elbow[s][:, None]) @ arc(line0, u), pole0)
                P[:, b], P[:, c] = bend(S, wrist, *long, pole, 0.997)
                self.lay(R, P, a, b, c, WAY[s] * Y, np.cross(u, pole))
                fore = R[:, b]
                fore = fore @ turned(np.clip((vectors(back(fore) @ hand) @ line) * 0.6, -1.5, 1.5)[:, None] * line)
                axis, low, high = table(f"hand_{s}")
                own = angles(back(fore) @ hand, axis)
                own = np.clip(own, low + 2 * D, high - 2 * D)
                t = (own @ axis)[:, None] * axis
                H = fore @ turned(own - t) @ turned(t)
                yield
            R[:, b], R[:, c] = fore, H

    @staticmethod
    def nearer(S, goal, long, most=0.997):
        """an arm is never quite straight: shortly before it, the goal comes nearer instead"""
        d = goal - S
        far = np.sqrt((d * d).sum(1)) / long
        near = np.where(far > 0.94, 0.94 + (most - 0.94) * np.tanh((far - 0.94) / (most - 0.94)), far)
        return S + unit(d) * (near * long)[:, None]

    def deepest(
        self, s, i, R, P, body=None, pieces=PIECES, roles=("hips", "spine", "chest", "head", "thigh_l", "thigh_r", "shin_l", "shin_r"), some=30
    ):
        """how deep an arm is in the body: for each of the pictures i the depth, the point, and the way out"""
        k, n, body = self.k, len(R), body or self.new
        x = self.arm_points(s, i, R, P, body, pieces)
        yield
        deep, at, way = np.full(n, -1.0), np.zeros((n, 3)), np.zeros((n, 3))
        for role in roles:
            j = k[role]
            for a in range(0, n, some):
                p = slice(a, a + some)
                d, out = body.inside(role, (x[p] - P[p, j, None]) @ R[p, j])
                q = d.argmax(1)
                r = np.arange(len(q))
                d = d[r, q]
                on = d > deep[p]
                f = np.flatnonzero(on) + a
                deep[f], at[f] = d[on], x[f, q[on]]
                way[f] = by(R[f, j], out[r, q][on])
                yield
        return deep, at, way

    def from_the_face(self, s, i, R, P, some=30):
        """how near a hand or its forearm is to the face, for every picture, the point of the face, and the way from the arm to it"""
        k, n = self.k, len(R)
        far, at, way = np.full(n, 9.0), np.zeros((n, 3)), np.zeros((n, 3))
        if s in self.m.about.get("face", ()) or not len(self.new.face):
            return far, at, way  # it is meant to be there
        arm, face = self.arm_points(s, i, R, P, self.new, PIECES[1:]), P[:, k["head"], None] + self.new.face @ back(R[:, k["head"]])
        yield
        for a in np.flatnonzero(np.arange(n) % some == 0):
            x, y = arm[a : a + some], face[a : a + some]
            d = ((x**2).sum(-1)[:, :, None] + (y**2).sum(-1)[:, None] - 2 * x @ back(y)).reshape(len(x), -1)
            q, r = d.argmin(1), np.arange(len(x))
            x, y = x[r, q // y.shape[1]], y[r, q % y.shape[1]]
            far[a : a + some], at[a : a + some], way[a : a + some] = np.sqrt(np.maximum(d[r, q], 0)), y, unit(y - x)
            yield
        return far, at, way

    def shoulder(self, s, R):
        """what an upper arm would have to turn to be back in its range, as angles, and the axis of the bone. What was beyond it in the ready
        movement may stay"""
        a, u = self.k[f"upper_arm_{s}"], self.up[self.k[f"upper_arm_{s}"]]
        axis, low, high = table(f"upper_arm_{s}")
        q, was = (angles(back(M[:, u]) @ M[:, a], axis) for M in (R, self.R0[self.at]))
        return np.clip(q, np.minimum(low, was), np.maximum(high, was)) - q, axis

    def clear(self, rounds=12):
        """arms out of the body: a hand that holds something stays, and its elbow gives way; the others give way as a whole"""
        i, loop, before, most = self.at, self.loop, np.inf, {}
        for s in SIDES:  # where a sleeve touched the body in the ready movement it may do so again
            deep = (yield from self.deepest(s, i, self.R0[i], self.P0[i], self.old))[0]
            most[s] = soft(np.clip(deep, -ROOM, TOUCHES), 1.0, loop)
        for turn in range(rounds):
            R, P = yield from self.pose(i)
            worst = 0.0
            for s in SIDES:
                deep, at, way = yield from self.deepest(s, i, R, P)
                need = np.clip(deep - most[s], 0, 0.06)
                back_, axis = self.shoulder(s, R)
                near, face, from_ = yield from self.from_the_face(s, i, R, P)
                close = np.clip(FACE - near, 0, 0.05)
                worst = max(worst, need.max(), 0.05 * np.abs(back_).max(), 0.5 * close.max())
                if close.max() > 0.002:
                    self.turn_away(s, close, face, from_, P)
                if need.max() > 0.002:
                    self.give(s, turn, need, at, way, P)
                    yield
                if np.abs(back_).max() > 0.02:  # the elbow goes round until the shoulder can do it
                    self.elbow[s] = np.clip(self.elbow[s] + 0.7 * soft(back_ @ axis, 0.7, loop), -1.6, 1.6)
                yield
            if worst < 0.003 or (turn > 5 and worst > 0.97 * before):
                break
            before = min(before, worst)

    def give(self, s, turn, need, at, way, P):
        """this arm is in the body at `at`, by `need`, and `way` leads out"""
        room = self.shares[s][0][self.at]  # how much its hand has to be where it is, in the room or on the body
        body = sum((w[self.at] for _, w in self.shares[s][1]), 0 * room)
        chin = sum((w[self.at] for r, w in self.shares[s][1] if r == "head"), 0 * room)  # a full chest may be in the way there
        loop, S, hand = self.loop, P[:, self.k[f"upper_arm_{s}"]], P[:, self.k[f"hand_{s}"]]
        line = unit(hand - S)
        moves = (np.cross(line, at - S) * way).sum(1)  # what a turn of the elbow does for this point
        held = np.minimum(room + body, 1)
        push = np.clip(need * (0.35 + 0.65 * held) * moves / (moves**2 + 0.03**2), -0.35, 0.35)
        self.elbow[s] = np.clip(self.elbow[s] + eased(push[:, None], loop)[:, 0], -1.6, 1.6)
        along = np.clip(dot(at - S, line)[:, 0] / np.maximum(np.sqrt(((hand - S) ** 2).sum(1)), 0.1), 0.35, 1)
        free = np.maximum(1 - held, np.clip(3 * (0.95 - held), 0, 1))  # on its way it soon is
        most = (room * (GIVE if self.stay else LOOSE) + body * 0.06 + chin * 0.02 + free * 0.18)[:, None]
        aside = self.aside[s] + eased(way * (need * np.where(held > 0.5, 0.6, 1) / along)[:, None], loop)
        self.aside[s] = aside * np.minimum(1, most / np.maximum(np.sqrt(dot(aside, aside)), 1e-9))
        if turn >= 2 and (room > 0.5).any():
            # An arm that is nearly straight goes through the chest whichever way its elbow points. Then the trunk bends towards the hand: the arm
            # comes away from the chest, and gets room to bend
            axis = unit(np.cross(Y, (hand - S) * [1, 0, 1]))
            away = self.away + eased(axis * (2.0 * need * room)[:, None], loop)
            self.away = away * np.minimum(1, 0.45 / np.maximum(np.sqrt(dot(away, away)), 1e-9))

    def turn_away(self, s, close, face, way, P):
        """a hand that has nothing to do leaves the face alone, one that holds something in the air goes a little aside; and the head turns away"""
        held = np.minimum(self.shares[s][0][self.at] + sum((w[self.at] for _, w in self.shares[s][1]), 0 * close), 1)
        aside = self.aside[s] - eased(way * (close * (1 - held * (1 if self.stay else 0.5)))[:, None], self.loop)
        most = (held * (GIVE if self.stay else LOOSE) + (1 - held) * 0.18)[:, None]
        self.aside[s] = aside * np.minimum(1, most / np.maximum(np.sqrt(dot(aside, aside)), 1e-9))
        arm = face - P[:, self.k["neck"]]
        nod = self.nod + eased(np.cross(arm, way) * (close * held / np.maximum((arm * arm).sum(1), 0.01))[:, None], self.loop)
        self.nod = nod * np.minimum(1, NOD / np.maximum(np.sqrt(dot(nod, nod)), 1e-9))

    # ---- the end ----
    def feet_at(self, s, R, P, body=None):
        """heel, ball and tip of a foot"""
        foot, toes = self.k[f"foot_{s}"], self.k.get(f"toes_{s}", self.k[f"foot_{s}"])
        heel, ball, tip = (body or self.new).sole[s]
        middle = P[:, foot] + R[:, foot] @ ball
        return P[:, foot] + R[:, foot] @ heel, middle, middle + R[:, toes] @ (tip - ball)

    def treads(self, s, R, P):
        """how high the lowest skin of the ball is. A foot on its toes stands on other skin than the middle of the ball"""
        foot, toes = self.k[f"foot_{s}"], self.k.get(f"toes_{s}", self.k[f"foot_{s}"])
        a, b, much = self.new.tread[s]
        if not len(a):
            return self.feet_at(s, R, P)[1][:, 1]
        y = [P[:, j, 1, None] + R[:, j, 1] @ x.T for j, x in ((foot, a), (toes, b))]
        return (y[0] * (1 - much[:, 0]) + y[1] * much[:, 0]).min(1)

    def standing(self, R, P):
        """{side: n x 2}: when heel and ball stand, by the notes of the movement; but a heel that had to come up does not"""
        out = {}
        for s in SIDES:
            on, wide = np.zeros((self.n, 2), bool), self.n if self.loop else 10**9
            for a, b, *how in self.m.about.get("feet", {}).get(s, ()):
                i = np.arange(a, b) % wide
                i, how = i[i < self.n], how[0] if how else "flat"
                on[i, 0] |= how != "ball"
                on[i, 1] |= how != "heel"
            heel, ball, _ = self.feet_at(s, R, P)
            shin, foot = (R[:, self.k[f"{r}_{s}"]] for r in ("shin", "foot"))
            leans = np.maximum((shin[:, :, 1] * foot[:, :, 2]).sum(1), 0)  # the sine of the angle by which the shin leans ahead over the foot
            on[:, 0] &= (heel[:, 1] + self.new.lifts[s] * leans < 0.0055) | ~on[:, 1]
            out[s] = on
        return out

    def judge(self, R, P, fitted=True):
        """{what is not as good as it should be: (how much it is, how much it may be)}. Not fitted: the ready movement as it is, on this body.
        For that, one would stand where it has its seat and its thing, but their heights stay"""
        k, new, out, i = self.k, self.new, {}, self.at
        high = max(abs(self.to_seat[1]), abs(self.to_thing[1])) if not fitted else 0.0
        for s in SIDES:
            held, h = np.flatnonzero(self.shares[s][0] > 0.98), k[f"hand_{s}"]
            if len(held) and (self.thing is not None or self.seat is not None):  # a broom is where the hand is, but a shelf is where it is
                there = self.in_room(s, held) if fitted else self.P0[held, h] + self.R0[held, h] @ self.old.palm[s]
                off = P[held, h] + R[held, h] @ new.palm[s] - there
                out[f"hand_{s}"] = np.sqrt((off * off).sum(1)).max() + high, MOST["hand"]
            on = self.stands[s]
            x = self.feet_at(s, R, P)
            if on[:, 1].any():
                foot = k[f"foot_{s}"]
                ball = self.goal[s] + self.R0[:, foot] @ new.sole[s][1] if fitted else self.P0[:, foot] + self.R0[:, foot] @ self.old.sole[s][1]
                off = ((x[1] - ball) * [1, 0, 1])[on[:, 1]]
                off = off if fitted else off - np.median(off, 0)
                out[f"foot_{s}"] = np.sqrt((off * off).sum(1)).max(), MOST["foot"]
            # the heel is a little higher in the ready movement too. A tenth of a second at both ends does not count, as in check.py
            was, long = np.clip(self.feet_at(s, self.R0, self.P0, self.old)[0][:, 1], 0, 0.015) if fitted else 0.0, on.copy()
            for q in range(1, 1 + round(0.1 * self.m.fps)):
                long[q:] &= on[:-q]
                long[:-q] &= on[q:]
            hangs = max((y[long[:, q]].max() for q, y in ((0, x[0][:, 1] - was), (1, self.treads(s, R, P))) if long[:, q].any()), default=0.0)
            out[f"sole_{s}"] = hangs - max(self.ends, 0), MOST["sole"]
            out[f"floor_{s}"] = -min(p[:, 1].min() for p in x), MOST["floor"]
        for t in self.m.about.get("touch", ()):  # and what the ready movement misses itself counts too: the notes say where the palm has to be
            if "palm" in t:
                q, h, s = min(round(t["start"] * self.m.fps), self.n - 1), k[f"hand_{t['hand']}"], t["hand"]
                off = P[q, h] + R[q, h] @ new.palm[s] - t["palm"] - (self.to_thing if fitted else 0)
                out[f"hand_{s}"] = max(out.get(f"hand_{s}", (0,))[0], np.sqrt((off * off).sum()) + high), MOST["hand"]
        yield
        if self.holds.rest.any():
            on = i[self.holds.rest[i] > 0.98]
            low = yield from self.lowest(R[on], P[on])
            out["seat"] = np.abs(low - self.seat[1] - (self.to_seat[1] if fitted else 0)).max() + high, MOST["seat"]
        all_ = np.unique(np.r_[i, i[:-1] + np.diff(i) // 2])
        for s in SIDES:
            out[f"arm_{s}"] = (yield from self.deepest(s, all_, R[all_], P[all_]))[0].max(), MOST["arm"]
            near = (yield from self.from_the_face(s, i, R[i], P[i]))[0]
            most = MOST["face"] if widest(near, 1).min() < MOST["face"] else PASSING * MOST["face"]  # on its way up to a shelf it may pass nearer
            out[f"face_{s}"] = near.min(), most
        if self.m.about.get("before") and "loop" in self.m.parts:
            a, b = self.m.parts["loop"]
            on = i[(i >= a) & (i <= b)]
            for s in SIDES:
                deep = (yield from self.deepest(s, on, R[on], P[on], pieces=("hand",), roles=("hips", "spine", "chest")))[0]
                out[f"trunk_{s}"] = -deep.max(), MOST["trunk"]
        few = R[i]
        for q, r in enumerate(self.names[1:]):
            out[f"joint {r}"] = beyond(back(few[:, self.up[k[r]]]) @ few[:, k[r]], r).max() / D, MOST["joint"]
            if q % 4 == 3:
                yield
        g = np.sqrt((np.diff(P, 2, axis=0) ** 2).sum(-1)).max() * self.m.fps**2 / 9.81
        out["jolt"] = g, MOST["jolt"] if self.seat is not None or self.thing is not None else QUICK
        return {k: (float(v), most) for k, (v, most) in out.items() if (v < most if k.startswith(LEAST) else v > most)}

    def as_it_is(self):
        """the faults of the ready movement on this body, for comparison"""
        R = self.R0.copy()
        for r, j in self.k.items():
            if r.startswith(("foot", "toes")):
                R[:, j] = R[:, j] @ self.new.flat[r[-1]].T
        P = self.places(self.new, R, self.m.hips * self.new.tall)
        yield
        return (yield from self.judge(R, P, fitted=False))

    def motion(self, R):
        m, k = self.m, self.k
        turns, own = m.turns.copy(), {r: j for j, r in enumerate(m.bones)}
        for r, j in k.items():
            turns[:, own[r]] = quats(R[:, j] @ self.new.flat[r[-1]] if r.startswith(("foot", "toes")) else R[:, j])
            if j % 5 == 4:
                yield
        for s in SIDES:  # the fingers go along with their hand
            j = [q for r, q in own.items() if r not in k and r.endswith(f"_{s}") and not r.startswith("eye")]
            a = quats(R[:, k[f"hand_{s}"]] @ back(self.R0[:, k[f"hand_{s}"]]))[:, None]
            b = m.turns[:, j]
            yield
            v = a[..., 3:] * b[..., :3] + b[..., 3:] * a[..., :3] + np.cross(a[..., :3], b[..., :3])
            turns[:, j] = np.concatenate((v, a[..., 3:] * b[..., 3:] - (a[..., :3] * b[..., :3]).sum(-1, keepdims=True)), -1)
            yield
        flip = np.where((turns[1:] * turns[:-1]).sum(-1) < 0, -1.0, 1.0)
        turns[1:] *= np.cumprod(flip, 0)[..., None]
        about = {k: v for k, v in m.about.items() if k != "misses"}
        about["fitted"] = VERSION
        if self.seat is not None:
            about["seat"] = [round(float(x), 3) for x in self.seat + self.to_seat]
        if self.thing is not None:
            shift = lambda p: [round(float(x), 3) for x in p + self.to_thing]
            about["touch"] = [dict(t, **{q: shift(np.array(t[q])) for q in ("at", "palm") if q in t}) for t in about["touch"]]
        if self.rise:
            about["ends"] = [about["ends"][0], round(self.ends + self.rise, 3), about["ends"][2]]
        if "feet" in about:
            about["feet"] = {s: rows(on) for s, on in self.stands.items()}
        if self.faults:
            about["misses"] = said(self.faults)
        return like_it(m, m.bones, turns, self.H / self.new.tall, about=about)


def rows(on):
    """when heel and ball stand (n x 2) as the notes of a movement have it: [[from, to, "flat" | "heel" | "ball"], ...]"""
    kind, out = on[:, 0] + 2 * on[:, 1], []
    ends = np.flatnonzero(np.diff(kind)) + 1
    for a, b in zip([0, *ends], [*ends, len(on)]):
        if kind[a]:
            out.append([int(a), int(b), ("heel", "ball", "flat")[kind[a] - 1]])
    return out


def said(faults):
    return {k: round(v, 3 if v < 1 else 1) for k, (v, _) in faults.items()}


def worst(faults):
    """one number to compare two movements: 0 is good, 2 is twice as much as may be"""
    return max((most / max(v, most / 10) if k.startswith(LEAST) else v / most for k, (v, most) in faults.items()), default=0.0)


# ---- wishes ----
def prepared(motion, holds, wish):
    """the ready movement the right way round for a wish, with its notes, and the seat and the thing of the wish"""
    about, seat, touch = motion.about, wish.get("seat"), wish.get("touch")
    flip = False
    if "lie" in about:  # a wish that does not say where the head is means: at the end where the seat is
        flip = about["lie"] != wish.get("head", ("left" if seat[0] >= 0 else "right") if seat else about["lie"])
    elif "seat" not in about and about.get("touch") and touch:  # the hand on that side takes it
        x = about["touch"][0]["at"][0]
        flip = abs(x - touch[0]) > abs(-x - touch[0]) + 0.02
    m, notes = mirrored(motion) if flip else motion, Holds(holds, len(motion.hips), flip)
    if touch and m.about.get("touch") and "seat" in m.about:  # who sits cannot go nearer: then the seat alone counts
        d = np.subtract(touch, m.about["touch"][0]["at"]) - (np.subtract(seat, m.about["seat"]) if seat else 0)
        touch = touch if np.hypot(d[0], d[2]) < FAR[0] else None
    return m, notes, seat, touch


def fitting(motion, old, new, holds, wish):
    """`fit` in pieces: m = yield from fitting(...). What is not good from this standing place is tried from another one. If the ready movement is
    the least bad of all it is the ready one, the right way round; and about["misses"] always says what is not good"""
    m, notes, seat, touch = prepared(motion, holds, wish)
    yield
    best, least, up = None, np.inf, wish.get("up")
    for here in (True, False) if seat or touch else (True,):
        one = Fit(m, old, new, notes, seat, touch, up, here)
        fitted = yield from one.run()
        if worst(one.faults) < least:
            best, least = fitted, worst(one.faults)
        if not least:
            break
    if least > 1:
        faults = yield from one.as_it_is()
        if worst(faults) < least:
            best = like_it(m, m.bones, m.turns, m.hips, about={**m.about, "misses": said(faults)})
            if not faults:
                del best.about["misses"]
    return backwards(best) if wish.get("reverse") else best


def done(steps):
    """the value of a generator, worked out at once"""
    while True:
        try:
            next(steps)
        except StopIteration as end:
            return end.value


def fit(motion, character, wish=None, notes=None):
    """a ready movement for this character, and for the seat and the thing of a wish. notes: what holds.json says; without it the file of this
    repo is read"""
    if notes is None:
        from .holds import holds

        notes = holds()
    shape = character if isinstance(character, Shape) else done(Shape.of(character))
    return done(fitting(motion, Shape.known(notes["made_for"]), shape, notes["holds"].get(motion.name, {}), wish or {}))


class Fitter:
    """Makes the movements that a home asks for, for one character, a little in every moment.

    ready   ready(name) gives a ready movement, None if there is none, or `later` while it is being fetched
    notes   the content of motions/holds.json
    like    {name: the ready movement that does instead}, as in motions/index.json
    kept    a dictionary for the results, for instance one that outlives the page. Its keys: see `key`"""

    def __init__(self, character, ready, notes, later=None, like=None, kept=None):
        self.ready, self.notes, self.later, self.like = ready, notes, later, like or {}
        self.kept = {} if kept is None else kept
        self.old, self.new, self.character = Shape.known(notes["made_for"]), None, character
        self.waiting, self.now = {}, None  # {key: (motion, wish)}, and (key, steps, motion)
        self.slowest = 0.0  # seconds, the longest piece so far
        x = np.asarray(character.points, np.float32)
        self.who = hashlib.sha1(np.round(x[:: max(1, len(x) // 500)], 3).tobytes() + np.round(character.joints, 3).tobytes()).hexdigest()[:10]

    def key(self, name, motion, wish):
        """stands for: this version, this body, this ready movement and this wish. The wish holds the numbers of the place (seat, touch, head),
        so the same chair in another home has the same key, and a chair that was moved has another"""
        what = json.dumps({k: v for k, v in sorted(wish.items()) if k != "clip"}, sort_keys=True)
        own = hashlib.sha1(np.asarray(motion.turns[:: max(1, len(motion.turns) // 20)], np.float32).tobytes())
        own.update(json.dumps(self.notes["holds"].get(name, {}), sort_keys=True).encode())
        return f"{VERSION}/{self.who}/{name}/{own.hexdigest()[:10]}/{hashlib.sha1(what.encode()).hexdigest()[:10]}"

    def load(self, wish):
        """what a home asks for; about["misses"] says what is not good about it"""
        name = wish["clip"]
        motion = self.ready(name)
        if motion is None and name in self.like:
            name = self.like[name]
            motion = self.ready(name)
        if motion is None or motion is self.later:
            return motion
        key = self.key(name, motion, wish)
        if key not in self.kept:
            if key not in self.waiting:
                self.waiting[key] = name, motion, wish
            return self.later
        return self.kept[key]

    def work(self, seconds=0.005):
        """goes on for so many seconds. True while there is something to do"""
        end = time.perf_counter() + seconds
        while self.waiting:
            key, (name, motion, wish) = next(iter(self.waiting.items()))
            if self.now is None:
                self.now = self.steps(name, motion, wish)
            begun = time.perf_counter()
            try:
                next(self.now)
            except StopIteration as last:
                self.kept[key], self.now = last.value, None
                del self.waiting[key]
            now = time.perf_counter()
            self.slowest = max(self.slowest, now - begun)
            if now >= end:
                break
        return bool(self.waiting)

    def steps(self, name, motion, wish):
        if self.new is None:
            self.new = yield from Shape.of(self.character)
        return (yield from fitting(motion, self.old, self.new, self.notes["holds"].get(name, {}), wish))
