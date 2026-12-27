"""Arms and legs as two bones: bent so that the hand or the foot comes to a place, with elbow and knee staying on their side."""

import numpy as np

from .body import ARM, LEG, SIDES, WAY, Body
from .limits import D, apart, table, together
from .turns import UP, arc, back, between, frame, ramp, soft, turned, unit, vectors

X, Y = np.array([1.0, 0.0, 0.0]), UP


def bend(S, E, X, goal, stretch=0.9985, pole=None):
    """two bones S-E-X so that X comes to `goal`, or as near as they reach. The joint keeps the side it is bent to, or goes to
    the side of `pole`. Gives the new E and X"""
    a, b = np.linalg.norm(E - S, axis=-1), np.linalg.norm(X - E, axis=-1)
    d = goal - S
    far = np.clip(np.linalg.norm(d, axis=-1), np.abs(a - b) * 1.02 + 0.02 * (a + b), (a + b) * stretch)
    u = unit(d)
    if pole is None:
        old = unit(X - S)
        pole = (E - S) - old * ((E - S) * old).sum(-1, keepdims=True)
        pole = np.einsum("nab,nb->na", arc(old, u), pole)
    pole = unit(pole - u * (pole * u).sum(-1, keepdims=True))
    x = (a * a - b * b + far * far) / (2 * far)
    y = np.sqrt(np.maximum(a * a - x * x, 0))
    return S + u * x[:, None] + pole * y[:, None], S + u * far[:, None]


def supple(S, goal, long, stretch=0.997, wide=1.5, loop=False):
    """the goal brought nearer by some millimetres where a limb is almost straight. There a hand that stops a centimetre further away moves
    the elbow by many: at the limit of its reach it would jerk. So the elbow comes in smoothly, and the hand follows from that"""
    d = goal - S
    far = np.linalg.norm(d, axis=-1)
    out = np.sqrt(1 - np.clip(far / long, 0, stretch) ** 2)  # how far the joint is off the straight line, against half the length
    calm = np.sqrt(1 - np.clip(soft(out, wide, loop), 0, 1) ** 2) * long
    near = 1 - ramp((out - 0.35) / 0.25)  # a limb that is well bent goes exactly where it should
    return S + unit(d) * (np.minimum(far, stretch * long) * (1 - near) + calm * near)[:, None]


def move(body, R, P, bones, goal, stretch=0.9985, pole=None, keep=True):
    """bends a limb of a whole movement, in place. bones: roles of its three joints. keep: hand or foot keeps its turn in the room"""
    a, b, c = (body.roles[r] for r in bones)
    if pole is None:
        pole = side(body, R, P, bones)
    E, X = bend(P[:, a], P[:, b], P[:, c], goal, stretch, pole)
    end = R[:, body.below[c]].copy()
    first = arc(P[:, b] - P[:, a], E - P[:, a])
    second = arc(np.einsum("nab,nb->na", first, P[:, c] - P[:, b]), X - E)
    body.turn(R, a, first)
    body.turn(R, b, second)
    if keep:
        R[:, body.below[c]] = end
    return X


def set_arm(body, R, P, s, palm, hand, pole):
    """an arm laid anew, in place: the middle of the palm at `palm`, the hand turned like `hand` as far as the wrist goes, the elbow to the
    side of `pole`. The elbow stays a hinge, and the forearm turns along with the hand"""
    a, b, c = (body.roles[f"{r}_{s}"] for r in ARM)
    line, (axis, low, high) = WAY[s] * X, table(f"hand_{s}")
    rest, H = frame(line, WAY[s] * Y).T, hand
    for _ in range(3):  # what the wrist cannot do moves the palm
        E, W = bend(P[:, a], P[:, b], P[:, c], palm - np.einsum("nab,b->na", H, body.palm(s)), 0.9985, pole)
        d = unit(W - P[:, a])
        hinge = np.cross(d, unit(pole - d * (pole * d).sum(-1, keepdims=True)))
        upper, fore = frame(E - P[:, a], hinge) @ rest, frame(W - E, hinge) @ rest
        fore = fore @ turned(np.clip((vectors(back(fore) @ hand) @ line) * 0.6, -1.5, 1.5)[:, None] * line)
        H = fore @ together(np.clip(apart(back(fore) @ hand, axis), low + 2 * D, high - 2 * D), axis)
    for j, M in ((a, upper), (b, fore), (c, H)):
        body.turn(R, j, M @ back(R[:, j]))


def side(body, R, P, bones):
    """which way an elbow or a knee points. A straight limb does not show it: there the way the upper bone is turned decides"""
    a, b, c = (body.roles[r] for r in bones)
    u = unit(P[:, c] - P[:, a])
    out = P[:, b] - P[:, a]
    out = out - u * (out * u).sum(-1, keepdims=True)
    usual = R[:, a] @ np.array([0.0, 0.0, 1.0 if bones[0].startswith("thigh") else -1.0])  # a knee bends forwards, an elbow backwards
    usual = unit(usual - u * (usual * u).sum(-1, keepdims=True))
    long = np.linalg.norm(P[:, c] - P[:, a], axis=-1, keepdims=True)
    bent = ramp(np.linalg.norm(out, axis=-1, keepdims=True) / long / 0.06)  # how sure the bend is
    wrong = (unit(out) * usual).sum(-1, keepdims=True) < -0.2  # bent the wrong way round
    return unit(unit(out) * np.where(wrong, 0, bent) + usual * np.where(wrong, 1, 1 - bent))


def limb(name):
    """'hand_l' -> the roles of the left arm"""
    kind, s = name.rsplit("_", 1)
    if s not in SIDES or kind not in ("hand", "foot"):
        raise ValueError(f"{name}: it must be hand_l, hand_r, foot_l or foot_r")
    return [f"{r}_{s}" for r in (ARM if kind == "hand" else LEG)]


def reach(motion, character, what, to, start=0.0, end=None, ease=0.6, lean=True):
    """a hand or a foot comes to a place and stays there from `start` to `end` seconds

    what   'hand_l', 'hand_r', 'foot_l' or 'foot_r'. For a hand it is the middle of the palm, for a foot the ankle
    to     x, y, z in metres in the room, or one place for every picture
    ease   seconds on the way there and back
    lean   what the arm is too short for the trunk makes up for, bending at the hips"""
    body = character if isinstance(character, Body) else Body(character)
    R, hips = body.open(motion)
    n, t = len(R), np.arange(len(R)) / motion.fps
    end = motion.seconds if end is None else end
    w = np.minimum(ramp(1 - (start - t) / max(ease, 1e-6)), ramp(1 - (t - end) / max(ease, 1e-6)))
    goal = np.broadcast_to(np.asarray(to, float), (n, 3))
    R, hips = pull(body, R, hips, {what: (goal, w)}, lean)
    return body.close(motion, R, hips)


def pull(body, R, hips, goals, lean=True, most=1.2):
    """the same for turns and hips. goals: {'hand_l': (n x 3 places, n weights)}; the hips stay where they are"""
    P = body.places(R, hips)
    hands = {k: v for k, v in goals.items() if k.startswith("hand")}
    if lean and hands:
        R = lean_over(body, R, hips, P, hands, most)
        P = body.places(R, hips)
    for name, (goal, w) in goals.items():
        a, b, c = limb(name)
        j = body.roles[c]
        tip = np.einsum("nab,b->na", R[:, j], body.palm(name[-1])) if name in hands else 0.0
        at = P[:, j] + tip
        move(body, R, P, (a, b, c), P[:, j] + (goal - at) * w[:, None])
        P = body.places(R, hips)
    return R, hips


def lean_over(body, R, hips, P, hands, most):
    """bends the trunk towards what is too far away for the arms: a third in the hips, the rest in the back"""
    n, by = len(R), np.zeros((len(R), 3))
    for _ in range(8):
        Q = P if not by.any() else body.places(leaning(body, R, by), hips)
        push = np.zeros((n, 3))
        for name, (goal, w) in hands.items():
            s = name[-1]
            S = Q[:, body.roles[f"upper_arm_{s}"]]
            d = goal - S
            far = np.linalg.norm(d, axis=1)
            short = np.clip(far - (body.arm(s) + np.linalg.norm(body.palm(s)) * 0.6) * 0.97, 0, None) * (w > 0.02)
            arm = S - Q[:, body.roles["spine"]]
            axis = np.cross(arm, unit(d))  # turning round this brings the shoulder nearer
            size = (axis * axis).sum(1)
            push += axis * (short / np.maximum(size, 0.02))[:, None] * w[:, None]
        if np.abs(push).max() < 1e-3:
            break
        by = by + push * 0.8
        size = np.linalg.norm(by, axis=1, keepdims=True)
        by = by * np.minimum(1, most / np.maximum(size, 1e-9))
    return leaning(body, R, soft(by, 2.0))


def leaning(body, R, by):
    """R with the trunk bent by these rotation vectors; the head goes only half the way, it looks at what the hands do"""
    out = R.copy()
    chest, spine, head = (body.roles[r] for r in ("chest", "spine", "head"))
    A, B = turned(by * 0.55), turned(by)
    legs = {k for s in SIDES for k in body.below[body.roles[f"thigh_{s}"]]}
    for j in body.below[body.roles["hips"]]:
        if j in legs or j == body.roles["hips"]:
            continue
        out[:, j] = (B if j in body.below[chest] else A) @ R[:, j] if j in body.below[spine] else R[:, j]
    for j in body.below[head]:
        out[:, j] = turned(by * 0.6) @ R[:, j]
    return out


def level_hand(R, body, s, much):
    """turns a hand back towards the line of its forearm, by 0 to 1"""
    h, f = body.roles[f"hand_{s}"], body.roles[f"forearm_{s}"]
    new = between(R[:, h], R[:, f], much)
    body.turn(R, h, new @ back(R[:, h]))
