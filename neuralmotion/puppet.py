"""A body on strings: rules say where hips, feet and hands go, how the trunk bends and where the eyes look, and here the whole pose
is worked out from that, for all pictures at once.

Feet on the floor cannot slide, because their places are given and the legs are bent to fit. The hips move by themselves so that the
weight stays above the feet. Lengths are metres of this character; places in the room are counted from the spot between its feet at
the start, looking along +z. Turns are three angles in radians: forwards, to the left, and leaning to the right."""

import numpy as np
from nce import Motion
from scipy.ndimage import maximum_filter1d

from . import limbs
from .body import ARM, LEG, SIDES, WAY, Body
from .limits import apart, table, together
from .loops import meet, tied
from .turns import UP, above, arc, back, between, frame, heading, quats, ramp, soft, turned, unit, vectors, yaw

X, Y, Z = np.eye(3)
D = np.pi / 180
FINGERS = ("thumb", "index", "middle", "ring", "little")
ROLES = [
    *("hips", "spine", "chest", "neck", "head"),
    *(f"{r}_{s}" for s in SIDES for r in ("collar", *ARM, *LEG, "toes")),
    *(f"{f}_{k}_{s}" for s in SIDES for f in FINGERS for k in (1, 2)),
]
# how much of the weight of a body each part has, and between which joints it lies (usual figures of biomechanics)
WEIGHT = [("hips", "spine", 0.142), ("spine", "chest", 0.139), ("chest", "neck", 0.216), ("neck", "head", 0.03), ("head", "head", 0.051)]
WEIGHT += [(f"{a}_{s}", f"{b}_{s}", w) for s in SIDES for a, b, w in (("upper_arm", "forearm", 0.028), ("forearm", "hand", 0.022))]
WEIGHT += [(f"{a}_{s}", f"{b}_{s}", w) for s in SIDES for a, b, w in (("thigh", "shin", 0.1), ("shin", "foot", 0.047), ("foot", "foot", 0.014))]
RELAXED = 0.22  # how far the fingers of a resting hand are closed, 1 is a fist


def middle_of_weight(body, P):
    total = sum(w for *_, w in WEIGHT)
    return sum(w * (P[:, body.roles[a]] + P[:, body.roles[b]]) / 2 for a, b, w in WEIGHT) / total


class Arm:
    """v: the wrist from the shoulder in arm lengths: outwards, up, ahead, as the chest sees it"""

    def __init__(self, n):
        self.v = np.tile([0.13, -0.955, 0.06], (n, 1))
        self.swivel, self.twist, self.flex, self.wide = (
            np.zeros(n) for _ in range(4)
        )  # elbow outwards; palm to the front; hand to the palm, to the thumb
        self.grip = np.full(n, RELAXED)
        self.goal, self.on = np.zeros((n, 3)), np.zeros(n)  # a place in the room for the palm, and how much it counts
        self.near = []  # the same, but on the body itself: (role, place as this bone sees it, how much)
        self.firm = False  # it holds something before the body: then the hand stays there, as at a place in the room, when the arm gives way
        self.beside = np.zeros(3)  # and so far from there, as the room sees it: what is held is between the hand and the body
        self.way, self.up, self.held = np.tile(Z, (n, 1)), np.tile(UP, (n, 1)), np.zeros(n)  # where the fingers and the back of the hand point
        self.face = None  # (a place, the way out): a surface that the hand lies or works on, so its skin does not go into it
        self.lap = np.zeros(n)  # rests on the thigh
        self.heavy = 0.0  # 1: hangs straight down however the trunk leans
        self.elbow = np.zeros((n, 3))  # where the elbow points, as the chest sees it: outwards, up, ahead. 0: where it falls by itself


class Leg:
    def __init__(self, n):
        self.at = np.zeros((n, 3))  # how far the ball of the foot is from where it stands at the start
        self.yaw, self.pitch = np.zeros(n), np.zeros(n)  # toes outwards; heel up (or, below zero, toes up)
        self.v, self.free = np.tile([0.0, -0.99, 0.0], (n, 1)), np.zeros(n)  # the ankle as the hips see it, in leg lengths, for legs in the air
        self.point = np.full(n, 0.35)  # how far a free foot is stretched
        self.knee = np.tile([0.10, 0.0, 1.0], (n, 1))  # which way the knee points: outwards, up, ahead
        self.load = np.full(n, 0.5)  # how much of the weight this foot carries
        self.least = np.zeros(n)  # how high the ankle of a free leg is at least
        self.room = None  # the way the foot looks in the room, if it does not simply go along with the hips


class Puppet:
    def __init__(self, character, seconds, fps=30, loop=False, name=""):
        self.body = b = character if isinstance(character, Body) else Body(character)
        self.fps, self.loop, self.name = fps, loop, name
        self.n = n = int(round(seconds * fps)) + (0 if loop else 1)
        self.t, self.seconds = np.arange(n) / fps, seconds
        self.size = b.stands / 0.88  # 1 for an average adult
        self.hips = np.zeros((n, 3))
        self.face = np.zeros(n)  # which way it looks, may go round as often as it likes
        self.pelvis, self.trunk, self.head = (np.zeros((n, 3)) for _ in range(3))
        self.roll = np.zeros(n)  # round its own long axis, to the left: for people who lie
        self.eyes, self.looks = np.tile([0, 1.5, 3.0], (n, 1)), np.zeros(n)  # a place in the room to look at, and how much
        self.arms, self.legs = {s: Arm(n) for s in SIDES}, {s: Leg(n) for s in SIDES}
        self.balance = np.ones(n)
        self.leans = True  # the trunk bends towards what is too far away for the arms
        self.rests = []  # (which part of the skin, how high what it lies on is, how much)
        self.still = 0.006 * self.size  # knees are never quite straight
        self.gentle = 2.0  # pictures over which the hips come down when a leg would be too short
        self.up = {s: np.zeros(n) for s in SIDES}  # what a foot is lifted so that it lies on the floor, not in it
        self.parts, self.about = {}, {}
        for s in SIDES:
            self.legs[s].yaw[:] = 0.10

    # ---- how things change over time ----
    def key(self, *keys):
        """(second, value), ...: stays at each value until it is time to go on; three numbers mean (from, to, value)"""
        keys = [(k[0], k[0], k[1]) if len(k) == 2 else k for k in keys]
        out = np.tile(np.asarray(keys[0][2], float), (self.n, 1)) if np.ndim(keys[0][2]) else np.full(self.n, float(keys[0][2]))
        for (_, a, u), (b, _, v) in zip(keys, keys[1:]):
            f = ramp((self.t - a) / max(b - a, 1e-6))
            out = out + (np.asarray(v, float) - np.asarray(u, float)) * (f[:, None] if np.ndim(v) else f)
        return out

    def wave(self, times=1, shift=0.0, span=None):
        """goes up and down so many times, and fits together at the ends. span: seconds of the loop part"""
        a, b = span or self.parts.get("loop") or (0.0, self.seconds)
        return np.sin(2 * np.pi * (times * (self.t - a) / (b - a) + shift))

    def alive(self, much=1.0, breaths=2):
        """breathing and the small sway of somebody who stands or sits still"""
        w = self.wave
        breath = w(breaths)
        self.trunk[:, 0] -= much * 0.012 * breath
        for s in SIDES:
            self.arms[s].v[:, 1] += much * 0.004 * breath
        self.hips[:, 0] += much * 0.006 * self.size * (w(1, 0.1) + 0.5 * w(2, 0.35))
        self.hips[:, 2] += much * 0.004 * self.size * (w(1, 0.4) + 0.6 * w(3, 0.2))
        self.trunk[:, 2] -= much * 0.010 * w(1, 0.1)
        self.head += much * 0.018 * np.stack((w(2, 0.3), w(1, 0.55) + 0.5 * w(3, 0.8), 0.5 * w(1, 0.2)), 1)

    def works(self, s, thing, start, end):
        """notes that this hand does something to a thing of the room, from `start` to `end` seconds. at: where the thing is, as it was asked
        for; palm: where the middle of the palm is when it begins"""
        note = {"hand": s, "start": round(start, 2), "end": round(end, 2), "at": [round(float(x), 3) for x in thing], "palm": None}
        self.about.setdefault("touch", []).append(note)

    def both(self, part, value):
        """the same for left and right: both('arms.v', ...)"""
        kind, what = part.split(".")
        for s in SIDES:
            getattr(self, kind)[s].__dict__[what] = np.broadcast_to(
                value, getattr(self.legs[s] if kind == "legs" else self.arms[s], what).shape
            ).copy()

    # ---- the pose ----
    def solve(self, rounds=5):
        b, n = self.body, self.n
        self.shift, lies = np.zeros((n, 3)), [0.0] * len(self.rests)
        for k in range(rounds):
            R, hips = self.pose()
            P = b.places(R, hips)
            if k == rounds - 1:
                break
            feet = {s: b.foot(s, R, P) for s in SIDES}
            under = {s: 0.45 * feet[s][0] + 0.55 * feet[s][1] for s in SIDES}
            a, c = (self.legs[s].load for s in SIDES)
            spot = (under["l"] * a[:, None] + under["r"] * c[:, None]) / (a + c)[:, None]
            off = (spot - middle_of_weight(b, P)) * [1, 0, 1]
            self.shift += soft(off, 2.0, self.loop) * self.balance[:, None]
            for s in SIDES:
                low = b.under(s, R, P) - self.legs[s].at[:, 1]
                stands = 1 - ramp(self.legs[s].at[:, 1] / (0.02 * self.size))
                self.up[s] -= np.where(low < 0, low, low * stands) * (1 - self.legs[s].free)
                sunk = np.where(self.legs[s].free > 0, np.maximum(-b.under(s, R, P), 0), 0)  # a leg in the air does not go through the floor
                high = P[:, b.roles[f"foot_{s}"], 1] + soft(sunk, 1.0, self.loop)
                self.legs[s].least = np.where(sunk > 5e-4, np.maximum(self.legs[s].least, high), self.legs[s].least)
            for i, (part, high, much) in enumerate(self.rests):  # the whole way down to it, of which `much` is gone, however many rounds
                lies[i] = lies[i] * much + high - b.lowest(self.skin_of(part), R, P)
            self.shift[:, 1] = sum(way * much for way, (*_, much) in zip(lies, self.rests))
            self.heels(R)
            self.sink(R, P)
            self.hands(R, P)
        return R, hips

    def sink(self, R, P):
        """what is down there and still too far away, though the back is bent: the knees bend more"""
        b, c = self.body, self.body.roles
        if not self.leans or not np.any(self.balance):
            return
        short = np.zeros(self.n)
        for s, g in self.arms.items():
            on = g.on * (1 - max((np.broadcast_to(m, self.n) for *_, m in g.near), key=np.max, default=0 * g.on))
            d = g.goal - R[:, c[f"hand_{s}"]] @ b.palm(s) - P[:, c[f"upper_arm_{s}"]]
            far = np.linalg.norm(d, axis=1)
            low = np.clip(-d[:, 1] / np.maximum(far, 1e-6), 0, 1)  # how far down it is, as part of the way there
            short = np.maximum(short, np.maximum(far - 0.998 * b.arm(s), 0) / np.maximum(low, 0.4) * ramp(3 * low) * ramp((on - 0.5) / 0.4))
        deeper = soft(np.minimum(short, 0.15) * self.balance, 3.0, self.loop)
        self.hips[:, 1] -= deeper
        for s in SIDES:  # as in `low` of things.py: a free arm hangs beside the knee
            self.arms[s].v = self.arms[s].v + np.outer(deeper, [0.45, 0.05, 0.35])

    def hands(self, R, P):
        """a hand that reaches down stays on the floor, not in it, and one that works on a table or a window on that"""
        b = self.body
        for s, g in self.arms.items():
            low = g.on.any() and (g.goal[g.on > 0, 1] < 0.3 * self.size).any()
            if f"palm_{s}" not in b.parts and (low or g.face):
                b.part(f"palm_{s}", b.on(f"hand_{s}", below=True), 160)
            if low:
                g.goal[:, 1] += soft(np.maximum(0.003 - b.lowest(f"palm_{s}", R, P), 0) * (g.on > 0) / np.maximum(g.on, 0.25), 1.0, self.loop)
            if g.face:
                at, out = (np.asarray(v, float) for v in g.face)
                x = np.concatenate([b.skin(f"palm_{s}", R[a : a + 64], P[a : a + 64]) for a in range(0, self.n, 64)])
                deep = 0.002 - ((x - at) @ out).min(1)  # only once it is there: it may come from below the table
                g.goal += np.outer(soft(np.maximum(deep, 0) * ramp((g.on - 0.8) / 0.18), 1.0, self.loop), out)

    def heels(self, R):
        """what the ankle cannot bend any more the heel does: it comes up, as in a deep squat"""
        c = self.body.roles
        axis, low, high = table("foot_l")
        for s, g in self.legs.items():
            bent = apart(back(R[:, c[f"shin_{s}"]]) @ R[:, c[f"foot_{s}"]] @ self.body.flat[s].T, axis)[:, 0]
            up = np.maximum(low[0] + 0.03 - bent, 0) - np.maximum(bent - high[0] + 0.03, 0) * ramp(g.at[:, 1] / (0.05 * self.size))
            g.pitch = g.pitch + soft(up, 1.5, self.loop) * (1 - g.free)

    def skin_of(self, part):
        return self.body.skin_of(part)

    def pose(self):
        b, n, c = self.body, self.n, self.body.roles
        R = np.tile(np.eye(3), (n, len(b.parent), 1, 1))
        F = yaw(self.face)
        self.F = F
        A = F @ turned(self.pelvis) @ yaw(self.roll)
        spine, C = A @ turned(self.trunk * 0.45), A @ turned(self.trunk)
        for role, M in (("hips", A), ("spine", spine), ("chest", C)):
            b.turn(R, c[role], M @ back(R[:, c[role]]))
        hips = self.hips + self.shift + [0, b.stands - self.still, 0]
        home = b.at("hips") * [1, 0, 1]
        hips = hips + np.einsum("nab,b->na", F, home)
        hips = hips - UP * self.dip(R, hips)[:, None]
        hips = hips + UP * self.knees(R, hips)[:, None]
        P = b.places(R, hips)
        for s in SIDES:
            self.leg(s, R, P, A)
        P = b.places(R, hips)
        far = {s: self.arms[s].on * (1 - max((m for *_, m in self.arms[s].near), key=np.max, default=np.zeros(n))) for s in SIDES}
        goals = {f"hand_{s}": (self.arms[s].goal, far[s]) for s in SIDES if far[s].any()}
        if goals and self.leans:
            legs = [j for s in SIDES for j in b.below[c[f"thigh_{s}"]]]
            keep = R[:, legs].copy()
            R = limbs.lean_over(b, R, hips, P, goals, 1.2)
            R[:, legs] = keep
            P = b.places(R, hips)
            C = R[:, c["chest"]]
        self.look(R, P, C)
        for s in SIDES:
            self.arm(s, R, P, C)
        return R, hips

    def look(self, R, P, C):
        b, c = self.body, self.body.roles
        own = self.head.copy()
        if self.looks.any():
            d = np.einsum("nba,nb->na", C, self.eyes - P[:, c["head"]] - UP * 0.05)
            to = np.stack((-np.arctan2(d[:, 1], np.hypot(d[:, 0], d[:, 2])), np.arctan2(d[:, 0], d[:, 2]), 0 * d[:, 0]), 1)
            to = np.clip(to, [-0.6, -1.0, 0], [0.75, 1.0, 0])
            own = own + soft(to, 3, self.loop) * self.looks[:, None]
        for role, share in (("neck", 0.4), ("head", 1.0)):
            pitch, turn = turned(own * [1, 0, 1] * share), yaw(own[:, 1] * share)
            b.turn(R, c[role], C @ turn @ pitch @ back(R[:, c[role]]))

    # ---- legs ----
    def ankle(self, s):
        """where the ankle is when the foot stands as it should"""
        b, g, flat = self.body, self.legs[s], self.body.flat[s]
        ball, heel = (flat @ b.feet[s][k] for k in ("ball", "heel"))
        home = b.home(s)
        M = self.F @ yaw(g.yaw * WAY[s]) if g.room is None else yaw(g.room + g.yaw * WAY[s])
        T = M @ turned(g.pitch[:, None] * X)
        pivot = np.where((g.pitch > 0)[:, None], ball, heel)  # rolls over the ball, or stands on the heel
        low = home + g.at + UP * self.up[s][:, None] + np.einsum("nab,nb->na", M, pivot - ball)
        return low - np.einsum("nab,nb->na", T, pivot), T @ flat, M

    def dip(self, R, hips):
        """how much lower the hips have to be so that both feet reach their places"""
        b, need = self.body, np.zeros(self.n)
        for s in SIDES:
            H = hips + np.einsum("nab,b->na", R[:, b.roles["hips"]], b.at(f"thigh_{s}") - b.at("hips"))
            A, _, _ = self.ankle(s)
            d = (H - A) * [1, 0, 1]
            most = 0.9975 * b.leg(s)
            high = H[:, 1] - A[:, 1] - np.sqrt(np.maximum(most**2 - (d * d).sum(1), 0.04 * most**2))
            need = np.maximum(need, high * (1 - self.legs[s].free))
        for *_, much in self.rests:  # who sits does not come down: short legs dangle
            need = need * (1 - much)
        if not need.any():
            return need
        w = self.gentle  # a little before it is needed
        return soft(maximum_filter1d(need, int(4 * w) | 1, mode="wrap" if self.loop else "nearest"), w, self.loop)

    def knees(self, R, hips):
        """the hips give way by millimetres where a leg is almost straight. A knee would jerk there: 2 mm less from hip to ankle move it by 2 cm"""
        b, up, sure = self.body, np.zeros(self.n), np.full(self.n, 1e-6)
        for s, g in self.legs.items():
            d = hips + np.einsum("nab,b->na", R[:, b.roles["hips"]], b.at(f"thigh_{s}") - b.at("hips")) - self.ankle(s)[0]
            to = limbs.supple(0 * d, d, b.leg(s), 0.9985, 1.5, self.loop)
            long, flat = (to * to).sum(1), (d[:, ::2] ** 2).sum(1)
            out = 1 - np.clip((d * d).sum(1) / b.leg(s) ** 2, 0, 0.997)
            much = (1 - g.free) / out**2  # the straighter leg says how much
            up += much * (np.sqrt(np.maximum(long - flat, 0.04 * long)) - d[:, 1])
            sure += much
        for *_, much in self.rests:
            up = up * (1 - much)
        return up / sure

    def leg(self, s, R, P, A):
        b, g, c = self.body, self.legs[s], self.body.roles
        a, k, e = (c[f"{r}_{s}"] for r in LEG)
        L, side = b.leg(s), np.array([WAY[s], 1, 1])
        stands, T, M = self.ankle(s)
        w = g.free[:, None]
        goal = stands * (1 - w) + (P[:, a] + np.einsum("nab,nb->na", A, g.v * side) * L) * w
        goal[:, 1] = np.where(g.least > 0, above(goal[:, 1], g.least, 0.02 * self.size), goal[:, 1])
        own = unit(np.einsum("nba,nb->na", A, goal - P[:, a]))  # the knee goes along when the leg swings forwards or up
        pole = np.einsum("nab,nb->na", A, np.einsum("nab,nb->na", arc(np.broadcast_to(-Y, own.shape), own), unit(g.knee * side)))
        if g.room is not None:  # turning round: the knee follows the foot, the hip does most of it
            pole = 0.3 * pole + 0.7 * np.einsum("nab,nb->na", yaw(g.room), unit(g.knee * side))
        if g.free.any():  # a foot in the air may come a little nearer instead
            goal = goal + (limbs.supple(P[:, a], goal, L, 0.9985, 1.5, self.loop) - goal) * w
        K, E = limbs.bend(P[:, a], P[:, k], P[:, e], goal, 0.9985, pole)
        rest = frame(-Y, -X).T
        d = unit(E - P[:, a])
        hinge = np.cross(d, unit(pole - d * (pole * d).sum(-1, keepdims=True)))
        for j, way in ((a, K - P[:, a]), (k, E - K)):
            b.turn(R, j, frame(way, hinge) @ rest @ back(R[:, j]))
        loose = R[:, k] @ turned(g.point[:, None] * X) @ b.flat[s]
        b.turn(R, e, between(T, loose, g.free) @ back(R[:, e]))
        if f"toes_{s}" in c:  # they stay on the floor when the heel comes up
            air = np.maximum(ramp(g.at[:, 1] / (0.09 * self.size)), g.free)  # lower than that they are still bent up
            flat = M @ turned(np.minimum(g.pitch, 0)[:, None] * X) @ b.flat[s]
            b.turn(R, c[f"toes_{s}"], between(flat, R[:, e], air) @ back(R[:, c[f"toes_{s}"]]))

    # ---- arms ----
    def thigh_top(self, s, R, P):
        """a place on the thigh for a resting hand, and which way the thigh and its upper side point"""
        b, c = self.body, self.body.roles
        a, k = c[f"thigh_{s}"], c[f"shin_{s}"]
        if not hasattr(b, "thick"):
            i = b.on("thigh_l")
            x = b.c.points[i] - b.at("thigh_l")
            t = -x[:, 1] / b.long("thigh_l", "shin_l")
            b.thick = float(np.percentile(x[(t > 0.5) & (t < 0.8), 2], 97)) if ((t > 0.5) & (t < 0.8)).any() else 0.06
        d = P[:, k] - P[:, a]
        top = R[:, a] @ Z
        return P[:, a] + d * 0.70 + top * (b.thick + 0.022), unit(d), top

    def aim(self, s, R, P):
        """where the palm has to be in the room, and how much that counts"""
        g = self.arms[s]
        goal, on = g.goal, g.on
        for role, off, much in g.near:
            q = self.body.roles[role]
            at = P[:, q] + np.einsum("nab,nb->na", R[:, q], np.broadcast_to(np.asarray(off, float), (self.n, 3))) + g.beside
            f = (much / np.maximum(np.maximum(on, much), 1e-9))[:, None]
            goal, on = goal * (1 - f) + at * f, np.maximum(on, much)
        return goal, on

    def arm(self, s, R, P, C):
        b, g, c, way = self.body, self.arms[s], self.body.roles, WAY[s]
        L, side = b.arm(s), np.array([way, 1, 1])
        j = [c[f"{r}_{s}"] for r in ARM]
        goal, on = self.aim(s, R, P)
        up, along, held = g.up, g.way, g.held
        if g.lap.any():
            at, d, top = self.thigh_top(s, R, P)
            f = (g.lap / np.maximum(on + g.lap, 1e-9))[:, None]
            goal, on = goal * (1 - f) + at * f, np.minimum(on + g.lap, 1)
            f = (g.lap / np.maximum(held + g.lap, 1e-9))[:, None]
            across = unit(d - 0.25 * way * np.einsum("nab,b->na", C, X))
            up = np.einsum("nab,nb->na", self.F, up) * (1 - f) + top * f
            along = np.einsum("nab,nb->na", self.F, along) * (1 - f) + across * f
            held = np.minimum(held + g.lap, 1)
        free = np.einsum("nab,nb->na", C, g.v * side) * L
        if np.any(g.heavy):
            falls = g.heavy * np.clip(-unit(g.v)[:, 1:2] * 1.15, 0, 1)
            free = free + (np.einsum("nab,nb->na", self.F, g.v * side) * L - free) * falls
            # when the trunk leans over to the other side the arm lies against the flank: straight down would be through the body
            lack = np.maximum(g.v[:, 0] - way * (free * C[:, :, 0]).sum(1) / L - 0.05, 0)
            free = free + C[:, :, 0] * (way * L * lack**2 / (lack + 0.03))[:, None]
        palm = np.einsum("nab,b->na", C, b.palm(s))
        H = None
        for _ in range(3 if on.any() else 1):
            S = P[:, j[0]]
            W = S + free
            if on.any():
                W = W + (goal - palm - W) * on[:, None]
                # on the way to the head it goes round the shoulder, not through it: above it in the room, and also for somebody who lies
                high = ramp((goal[:, 1] - S[:, 1] + 0.10) / 0.2) * ramp((((goal - S) * C[:, :, 1]).sum(1) + 0.10) / 0.2)
                wide = 4 * on * (1 - on) * high * 0.30 * L
                W = W + np.einsum("nab,b->na", C, unit(np.array([way * 0.35, -0.10, 0.94]))) * wide[:, None]
            u = unit(np.einsum("nba,nb->na", C, W - S))  # where the hand is, as the chest sees it
            if f"collar_{s}" in c:  # the shoulder goes up and ahead with the arm
                k = c[f"collar_{s}"]
                lift = 0.10 * u[:, 1] + 0.40 * np.clip(u[:, 1], 0, 1) ** 1.5
                ahead = 0.22 * np.clip(u[:, 2], 0, 1) * np.clip(np.linalg.norm(W - S, axis=1) / L - 0.6, 0, 0.5) * 2
                b.turn(R, k, C @ yaw(-way * ahead) @ turned((way * lift)[:, None] * Z) @ back(R[:, k]))
                P[:] = self.again(R, P)
                S = P[:, j[0]]
                W = S + free if not on.any() else W
            u = unit(np.einsum("nba,nb->na", C, W - S))
            pole = np.einsum("nab,nb->na", arc(np.broadcast_to(-Y, u.shape), u), np.broadcast_to(-Z, u.shape))
            pole = np.einsum("nab,nb->na", turned(u * (way * g.swivel)[:, None]), pole)
            high = ramp(2 * np.linalg.norm(g.elbow, axis=1)) * ramp(u[:, 1] / 0.3)  # above the shoulder only what was asked for counts
            pole = unit(pole * (1 - high)[:, None] + 4 * g.elbow * side)
            pole = soft(pole - u * (pole * u).sum(-1, keepdims=True), 1.5, self.loop)  # where the elbow points along the arm its side is unsure
            pole = np.einsum("nab,nb->na", C, pole)
            W = limbs.supple(S, W, L, 0.997, 1.5, self.loop)
            E, Q = limbs.bend(S, P[:, j[1]], P[:, j[2]], W, 0.997, pole)
            d = unit(Q - S)
            pole = unit(pole - d * (pole * d).sum(-1, keepdims=True))
            rest, hinge = frame(way * X, way * Y).T, np.cross(d, pole)  # a folded arm may point along the pole, but never along its hinge
            upper, fore = frame(E - S, hinge) @ rest, frame(Q - E, hinge) @ rest
            line = way * X  # the arm in the common pose
            own = turned((-way * g.twist)[:, None] * line) @ turned((-way * g.wide)[:, None] * Y) @ turned((-way * g.flex)[:, None] * Z)
            H = fore @ own
            if held.any():  # the hand is held in a certain way
                top = up if g.lap.any() else np.einsum("nab,nb->na", self.F, up)
                x = unit(along if g.lap.any() else np.einsum("nab,nb->na", self.F, along))
                y = unit(top - x * (top * x).sum(-1, keepdims=True))
                H = between(H, np.stack((way * x, y, np.cross(way * x, y)), -1), held)
            v = vectors(back(fore) @ H)
            t = np.clip((v @ line) * 0.6, -1.5, 1.5)
            fore = fore @ turned(t[:, None] * line)  # the forearm turns with the hand
            axis, low, high = table(f"hand_{s}")
            H = fore @ together(np.clip(apart(back(fore) @ H, axis), low + 2 * D, high - 2 * D), axis)  # and a wrist only goes so far
            palm = np.einsum("nab,b->na", H, b.palm(s))
        for k, M in zip(j, (upper, fore, H)):
            b.turn(R, k, M @ back(R[:, k]))
        P[:] = self.again(R, P)
        self.fingers(s, R, H, g.grip)

    def again(self, R, P):
        return self.body.places(R, P[:, self.body.roles["hips"]])

    def fingers(self, s, R, H, grip):
        b, c, way = self.body, self.body.roles, WAY[s]
        for i, f in enumerate(FINGERS):
            own = H
            for k in (1, 2, 3):
                if f"{f}_{k}_{s}" not in c:
                    break
                if f == "thumb":
                    v = np.array([0.25, -way * 0.35, -way * 0.20]) * (1.0 if k == 1 else 0.6)
                else:
                    v = np.array([0, 0, -way * (1.30, 1.55, 1.0)[k - 1] * (0.86 + 0.05 * i)])
                own = own @ turned(grip[:, None] * v) if k < 3 else own
                b.turn(R, c[f"{f}_{k}_{s}"], own @ back(R[:, c[f"{f}_{k}_{s}"]]))

    # ---- the movement ----
    def standing(self):
        """when heel and ball of each foot stand still on the floor, for the notes of the movement"""
        from .clean import note

        out = {}
        drift = np.array([*self.about.get("travel", (0, 0))]) * self.body.tall / (self.n / self.fps)
        for s in SIDES:
            g = self.legs[s]
            v = np.gradient(g.at, axis=0) * self.fps + [drift[0], 0, drift[1]]
            low = (g.at[:, 1] < 0.0015) & (g.free < 0.01) & (np.linalg.norm(v, axis=1) < 0.03)
            out[s] = np.stack((low & (g.pitch < 0.02), low & (g.pitch > -0.02)), 1)
        return note(out, self.loop)

    def misses(self, R, hips, keep):
        """what could not be had, in metres: {"hand_r": how far this hand is from its place at worst, "arm_l": how deep this arm goes in}"""
        from .apart import depths

        b, P, out = self.body, self.body.places(R, hips), {}
        for s, w in keep.items():
            on, h = (w > 0.98) & (self.arms[s].lap < 0.01), b.roles[f"hand_{s}"]
            if on.any():
                out[f"hand_{s}"] = np.linalg.norm(P[:, h] + R[:, h] @ b.palm(s) - self.aim(s, R, P)[0], axis=1)[on].max()
        out = {k: v for k, v in out.items() if v > 0.01}
        out.update({f"arm_{s}": d.max() for s in SIDES if (d := depths(b, R, hips, f"arm_{s}", "core")).max() > 0.005})
        return {k: round(float(v), 3) for k, v in out.items()}

    def motion(self, clear=True):
        """the movement in the format of the series. clear: hands and arms are kept out of the body. What a hand misses then, and how far an
        arm still goes in, is in about["misses"]"""
        b = self.body
        R, hips = self.solve()
        for t in self.about.get("touch", ()):  # only now it is known: a hand on a table is as high as its skin says
            t["palm"] = [round(float(x), 3) for x in self.arms[t["hand"]].goal[int(round(t["start"] * self.fps))]]
        tie = None
        # hands that are meant to be at the head. The others stay out of the face
        if at := [s for s, g in self.arms.items() if any(role == "head" and np.any(much) for role, _, much in g.near)]:
            self.about["face"] = at
        if "loop" in self.parts:
            tie = [int(round(x * self.fps)) for x in self.parts["loop"]] + [0.6 * self.fps]
            R, hips = tied(R, hips, *tie)
        if clear:
            from .apart import part_ways

            keep = {
                s: self.aim(s, R, self.body.places(R, hips))[1] if g.firm else g.on * (1 - max((m for *_, m in g.near), key=np.max, default=0 * g.on))
                for s, g in self.arms.items()
            }
            near = {s: ramp(2 * w - 1) for s, w in keep.items()}  # on its way there a hand is still free
            R, hips = part_ways(b, R, hips, self.loop, legs=False, tie=tie, keep=near)
            if misses := self.misses(R, hips, keep):
                self.about["misses"] = misses
        roles = [r for r in ROLES if r in b.roles]
        q = quats(R[:, [b.roles[r] for r in roles]])
        self.about["feet"] = self.standing()
        parts = {k: [int(round(x * self.fps)) for x in v] for k, v in self.parts.items()}
        return meet(Motion(roles, q, hips / b.tall, self.fps, self.loop, self.name, parts, dict(self.about)))


__all__ = ["Puppet", "heading"]
