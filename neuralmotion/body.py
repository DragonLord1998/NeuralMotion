"""A character as the repairs need it: all pictures of a movement at once, the soles of its feet, and parts of its skin."""

import numpy as np
from nce.rig import LEGS, Rig
from scipy.interpolate import RegularGridInterpolator
from scipy.sparse import csr_matrix
from scipy.spatial import ConvexHull

from .turns import back, matrices, quats, turned, unit

SIDES = ("l", "r")
ARM, LEG = ("upper_arm", "forearm", "hand"), ("thigh", "shin", "foot")
WAY = {"l": 1.0, "r": -1.0}  # the left side of a character is at +x


class Body:
    def __init__(self, character):
        c = self.c = character
        self.tall, self.roles, self.parent, self.joints = c.tall, c.roles, c.parent, c.joints
        self.parts = {}
        self.main = c.main()
        # joints of every bone's own family: a turn of the upper arm carries along what hangs on it
        self.below = {j: [j] for j in range(len(c.parent))}
        for j in range(len(c.parent) - 1, -1, -1):
            if c.parent[j] >= 0:
                self.below[c.parent[j]] += self.below[j]
        self.flat = self.level()
        self.feet = {s: self.sole(s) for s in SIDES}
        # how high the hips are when the soles are flat on the floor, for legs that are straight
        self.stands = self.tall - max(0.0, np.mean([self.at(f"foot_{s}")[1] - self.ankle(s) for s in SIDES]))

    @property
    def shoulder(self):
        """how high the shoulders are when somebody stands"""
        return float(self.at("upper_arm_l")[1]) - self.tall + self.stands

    def at(self, role):
        return self.joints[self.roles[role]]

    def long(self, a, b):
        return float(np.linalg.norm(self.at(b) - self.at(a)))

    # ---- movements ----
    def open(self, motion):
        """turns of every bone (n x J x 3 x 3) and the hips in metres (n x 3)"""
        n = len(motion.hips)
        own = {self.roles[r]: k for k, r in enumerate(motion.bones) if r in self.roles}
        M = matrices(motion.turns)
        R = np.empty((n, len(self.parent), 3, 3))
        for j, p in enumerate(self.parent):
            R[:, j] = M[:, own[j]] if j in own else R[:, p] if p >= 0 else np.eye(3)
        return R, motion.hips * self.tall

    def close(self, motion, R, hips, bones=None):
        """the movement again, with new turns. bones: roles that it did not name before and does now"""
        from nce import Motion

        named = [*motion.bones, *(b for b in bones or () if b not in motion.bones and b in self.roles)]
        old = {r: k for k, r in enumerate(motion.bones)}
        q = np.empty((len(R), len(named), 4))
        for k, r in enumerate(named):
            q[:, k] = quats(R[:, self.roles[r]][:, None])[:, 0] if r in self.roles else motion.turns[:, old[r]]
        return Motion(named, q, hips / self.tall, motion.fps, motion.loop, motion.name, dict(motion.parts), dict(motion.about))

    def places(self, R, hips):
        """where the joints are, n x J x 3"""
        P = np.empty((len(R), len(self.parent), 3))
        h = self.roles["hips"]
        for j, p in enumerate(self.parent):
            P[:, j] = hips if j == h and p < 0 else self.joints[j] if p < 0 else P[:, p] + R[:, p] @ (self.joints[j] - self.joints[p])
        if self.parent[h] >= 0:
            P += (hips - P[:, h])[:, None]
        return P

    def turn(self, R, j, by):
        """turns a bone and everything that hangs on it"""
        k = self.below[j]
        R[:, k] = by[:, None] @ R[:, k]

    # ---- skin ----
    def part(self, name, which, most=400):
        """a part of the skin, thinned out evenly. which: numbers of points"""
        c = self.c
        i = np.asarray(which)
        if len(i) > most:
            i = self.spread_out(i, most)
        W = csr_matrix((c.weights[i].ravel(), (np.repeat(np.arange(len(i)), c.bones.shape[1]), c.bones[i].ravel())), (len(i), len(c.parent)))
        self.parts[name] = i, W.astype(np.float32), c.file_points[i].astype(np.float32), self.normals()[i].astype(np.float32)
        return name

    def spread_out(self, i, most):
        """so many of these points, as evenly over the skin as a grid can do it"""
        x = self.c.points[i]
        low, high = 1e-4, float(np.ptp(x, axis=0).max()) + 1e-6
        for _ in range(18):
            mid = (low + high) / 2
            many = len(np.unique(np.floor(x / mid).astype(np.int64), axis=0))
            low, high = (mid, high) if many > most else (low, mid)
        return i[np.unique(np.floor(x / high).astype(np.int64), axis=0, return_index=True)[1]]

    def normals(self):
        """which way the skin looks, in the pose of the file. Points at the same place (seams of a texture) look the same way"""
        if not hasattr(self, "looks"):
            x, f = self.c.file_points, self.c.faces
            _, same = np.unique(np.round(x, 6), axis=0, return_inverse=True)
            same = same.ravel()
            n = np.zeros((same.max() + 1, 3))
            if len(f):
                away = np.cross(x[f[:, 1]] - x[f[:, 0]], x[f[:, 2]] - x[f[:, 0]])
                for k in range(3):
                    np.add.at(n, same[f[:, k]], away)
            self.looks = unit(n)[same]
        return self.looks

    def skin(self, name, R, P, looks=False, only=None):
        """where the points of a part are, n x m x 3; looks: also which way the skin looks there; only: these points of the part"""
        _, W, x, away = self.parts[name]
        if only is not None:
            W, x, away = W[only], x[only], away[only]
        n, J = P.shape[:2]
        M = R @ self.c.made
        A = np.concatenate((M, (P - np.einsum("njab,jb->nja", M, self.c.file_joints))[..., None]), 3)
        A = np.ascontiguousarray(A.transpose(1, 0, 2, 3), np.float32).reshape(J, -1)
        A = (W @ A).reshape(len(x), n, 3, 4)  # points x pictures: the bones of every point, mixed
        y = np.einsum("mnab,mb->nma", A[..., :3], x) + A[..., 3].transpose(1, 0, 2)
        return (y, unit(np.einsum("mnab,mb->nma", A[..., :3], away))) if looks else y

    def on(self, *roles, below=False):
        """points that hang mostly on these bones; below: or on anything further down"""
        j = {self.roles[r] for r in roles if r in self.roles}
        if below:
            j = {k for b in j for k in self.below[b]}
        else:  # a bone without a role belongs to the one it hangs on
            named = set(self.roles.values())
            j |= {k for k in range(len(self.parent)) if k not in named and self.above(k, named) in j}
        return np.flatnonzero(np.isin(self.main, list(j)))

    def skin_of(self, part):
        """the skin one sits or lies on: part is seat, ground, back or a role. Gives its name for `lowest`"""
        if part not in self.parts:
            y = self.c.points[:, 1]
            if part in ("seat", "ground"):
                i = self.on("hips", "spine", "thigh_l", "thigh_r")
                i = i[y[i] > (0.93 if part == "seat" else 0.70) * self.at("thigh_l")[1]]  # on a seat the thighs further ahead slope down
            else:
                i = self.on(*(("hips", "spine", "chest") if part == "back" else (part,)))
            self.part(part, i, 300)
        return part

    def above(self, k, named):
        while k >= 0 and k not in named:
            k = self.parent[k]
        return k

    # ---- feet ----
    def level(self):
        """{side: the turn of a foot whose sole is flat on the floor}. Some files have feet that point down, as in shoes with heels. The engine
        lets a character stand like that too, so it is asked"""
        if not len(self.on("foot_l", "toes_l")):
            return {s: np.eye(3) for s in SIDES}
        rig = Rig(self.c)
        return {s: turned(np.array([rig.slope(leg), 0.0, 0.0])) for s, leg in zip(SIDES, LEGS)}

    def home(self, s):
        """where on the floor the ball of the foot is when somebody just stands there"""
        return (self.at(f"foot_{s}") + self.flat[s] @ self.feet[s]["ball"]) * [1, 0, 1]

    def ankle(self, s):
        """how high the ankle is when the foot stands flat on the floor"""
        return -float((self.flat[s] @ self.feet[s]["ball"])[1])

    def rest(self, j):
        """the turn of a bone from which its range is counted: nothing, but for a foot, which is flat then"""
        return next((self.flat[s] for s in SIDES if j in (self.roles[f"foot_{s}"], self.roles.get(f"toes_{s}"))), np.eye(3))

    def sole(self, s):
        """what of a foot touches the floor: its heel, the ball and the tip of the toes, from the ankle, in the common pose"""
        c, foot = self.c, self.roles[f"foot_{s}"]
        ankle, flat = self.joints[foot], self.flat[s]
        i = self.on(f"foot_{s}", f"toes_{s}")
        level = ankle + (c.points - ankle) @ flat.T  # as if the foot were flat
        floor = level[i, 1].min() if len(i) and flat[1, 2] else 0.0
        i = i[level[i, 1] - floor < 0.35 * max(ankle[1] - floor, 0.03)] if len(i) else i
        if len(i) < 3:  # no skin there: a foot of a usual shape
            size = 0.15 * self.tall
            x = ankle + np.array([[0, 0, -0.3], [0, 0, 0.6], [0, 0, 1.0]]) * size
            x[:, 1] = 0
        else:
            x = level[i]
        ball = ankle + flat @ (self.joints[self.roles[f"toes_{s}"]] - ankle) if f"toes_{s}" in self.roles else None
        z = ball[2] if ball is not None else x[:, 2].min() + 0.68 * np.ptp(x[:, 2])
        middle = np.median(x[:, 0])
        points = dict(heel=[middle, floor, x[:, 2].min()], ball=[middle, floor, z], tip=[middle, floor, x[:, 2].max()])
        out = {k: (np.array(p) - ankle) @ flat for k, p in points.items()}  # turned back to the common pose
        if len(i) >= 3:  # however the foot is turned, its lowest point is a corner of the hull of foot or toes
            near = [self.corners(self.on(k)) for k in (f"foot_{s}", f"toes_{s}") if k in self.roles]
            self.part(f"sole_{s}", np.unique(np.concatenate([i[:1], *near])), 500)
            along, low = (x[:, 2] - x[:, 2].min()) / max(np.ptp(x[:, 2]), 1e-6), x[:, 1] - floor < 0.02
            for name, some in (("heel", along < 0.3), ("ball", (along > 0.5) & (along < 0.85))):
                self.part(f"{name}_{s}", i[some & low], 100)
        return out

    def corners(self, i):
        x = self.c.points[i]
        if len(i) < 5 or np.ptp(x, axis=0).min() < 1e-6:
            return i
        return i[ConvexHull(np.round(x, 3)).vertices]

    def foot(self, s, R, P):
        """heel, ball and tip of a foot in the room, each n x 3"""
        j, o = self.roles[f"foot_{s}"], self.feet[s]
        t = self.roles.get(f"toes_{s}", j)
        heel, ball = (P[:, j] + R[:, j] @ o[k] for k in ("heel", "ball"))
        return heel, ball, ball + R[:, t] @ (o["tip"] - o["ball"])

    def lowest(self, name, R, P, every=64):
        return np.concatenate([self.skin(name, R[a : a + every], P[a : a + every])[..., 1].min(1) for a in range(0, len(R), every)])

    def under(self, s, R, P):
        """how high the lowest point of a foot is"""
        if f"sole_{s}" in self.parts:
            return self.lowest(f"sole_{s}", R, P)
        return np.min([x[:, 1] for x in self.foot(s, R, P)], 0)

    def heights(self, s, R, P):
        """how high the lowest skin of the heel and of the ball is, n x 2"""
        return np.stack(
            [self.lowest(f"{k}_{s}", R, P) if len(self.parts.get(f"{k}_{s}", ((),))[0]) else np.zeros(len(R)) for k in ("heel", "ball")], 1
        )

    # ---- hands ----
    def palm(self, s):
        """from the wrist to the middle of the palm, in the common pose"""
        hand = self.at(f"hand_{s}")
        if f"middle_1_{s}" in self.roles:
            return (self.at(f"middle_1_{s}") - hand) * 0.75 + np.array([0, -0.012, 0])
        return np.array([WAY[s] * 0.075 * self.tall, -0.012, 0])

    def crown(self):
        """how high the top of the head is above its joint"""
        return float(self.c.points[self.on("head"), 1].max() - self.at("head")[1])

    def mouth(self):
        """from the joint of the head. The joints of heads lie at very different places, so it is measured from the top"""
        x, h = self.c.points[self.on("head")], self.at("head")
        wide = np.abs(x[:, 0] - h[0]).max()
        y = self.crown() - 1.99 * wide  # usual proportions of a head
        near = x[(np.abs(x[:, 1] - h[1] - y) < 0.24 * wide) & (np.abs(x[:, 0] - h[0]) < 0.4 * wide), 2]
        return np.array([0, y, near.max() - h[2] if len(near) else 1.3 * wide])

    def face(self):
        """the skin from the chin to the eyes, as a part. Gives its name for `skin`"""
        if "face" not in self.parts:
            i = self.on("head", below=True)
            off = self.c.points[i] - self.at("head") - self.mouth() - np.array([0, 0.03, 0])
            self.part("face", i[(np.linalg.norm(off, axis=1) < 0.085) & (off[:, 2] > -0.05)], 120)
        return "face"

    def trunk(self, high):
        """a height in the common pose: 0 at the joints of the hips, 1 at the neck"""
        low = self.at("thigh_l")[1]
        return low + np.asarray(high, float) * (self.at("neck")[1] - low)

    def stout(self):
        """how far the skin of a leg, from a little above the knee downwards, reaches inwards from the knee, in metres"""
        i = self.on("thigh_l", "shin_l")
        i = i[self.c.points[i, 1] < 0.72 * self.at("thigh_l")[1]]
        return float(self.at("shin_l")[0] - np.percentile(self.c.points[i, 0], 1))

    def front(self, role, x, high, room=0.012):
        """places in front of the trunk, `room` metres from its skin, as the bone of this role sees them. x: metres to the left; high: see trunk"""
        if not hasattr(self, "chart"):  # how far the skin comes ahead, on a grid
            X, arms = self.c.points, np.concatenate([self.on(f"upper_arm_{s}", below=True) for s in SIDES])
            i = np.setdiff1d(np.arange(len(X)), np.concatenate((arms, self.on("head", below=True))))
            wide, highs = np.linspace(-0.15, 0.15, 13), np.linspace(-0.1, 0.9, 21)
            z = np.zeros((13, 21))
            for a, u in enumerate(wide):
                for b, y in enumerate(self.trunk(highs)):
                    near = i[(np.abs(X[i, 0] - u) < 0.03) & (np.abs(X[i, 1] - y) < 0.03)]
                    z[a, b] = X[near, 2].max() if len(near) else np.nan
            z = np.where(np.isnan(z), np.nanmin(z), z)
            self.chart = RegularGridInterpolator((wide, highs), z, bounds_error=False, fill_value=None)
        x, high = np.broadcast_arrays(np.asarray(x, float), np.asarray(high, float))
        z = self.chart(np.stack((np.clip(x, -0.15, 0.15), np.clip(high, -0.1, 0.9)), -1)).reshape(x.shape)
        return np.stack((x, self.trunk(high), z + room), -1) - self.at(role)

    def before(self, room=0.15):
        """where somebody who stands holds a thing with both hands: at the height of the belly, and so far ahead that the hands, of which the thumb
        comes 9 cm nearer than the palm, keep `room` from the whole front of the trunk"""
        ahead = self.front("hips", 0.0, np.linspace(0, 0.9, 19), 0.0)[:, 2].max() + self.at("hips")[2]
        return np.array([0, float(self.trunk(0.33)) - self.tall + self.stands, ahead + room + 0.09])

    def arm(self, s):
        return self.long(f"upper_arm_{s}", f"forearm_{s}") + self.long(f"forearm_{s}", f"hand_{s}")

    def leg(self, s):
        return self.long(f"thigh_{s}", f"shin_{s}") + self.long(f"shin_{s}", f"foot_{s}")


def own_turns(body, R, role):
    """how a bone is turned against the one above it that has a role"""
    j = body.roles[role]
    p = body.above(body.parent[j], set(body.roles.values()))
    return back(R[:, p]) @ R[:, j] if p >= 0 else R[:, j]
