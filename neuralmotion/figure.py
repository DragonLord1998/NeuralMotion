"""Characters to test with: a plain figure that needs no file, and thinner, heavier, smaller or taller variants of any character."""

import os
from pathlib import Path

import nce
import numpy as np

from .body import SIDES, WAY
from .turns import unit

# joints of an average adult, 1 = height of the body: usual proportions of anatomy books, rounded
JOINTS = {
    "hips": (None, (0, 0.530, 0)),
    "spine": ("hips", (0, 0.580, 0)),
    "chest": ("spine", (0, 0.660, 0)),
    "neck": ("chest", (0, 0.850, 0)),
    "head": ("neck", (0, 0.905, 0.012)),
    "collar": ("chest", (0.015, 0.815, 0.005)),
    "upper_arm": ("collar", (0.105, 0.810, 0)),
    "forearm": ("upper_arm", (0.270, 0.810, 0)),
    "hand": ("forearm", (0.420, 0.810, 0)),
    "thigh": ("hips", (0.055, 0.520, 0)),
    "shin": ("thigh", (0.055, 0.285, 0)),
    "foot": ("shin", (0.055, 0.042, 0)),
    "toes": ("foot", (0.055, 0.013, 0.080)),
}
# what is drawn round them: from, to, thick at both ends
FLESH = [
    ("hips", (0, 0.500, 0), (0, 0.600, 0), 0.078, 0.070),
    ("spine", (0, 0.590, 0), (0, 0.670, 0), 0.068, 0.070),
    ("chest", (0, 0.670, 0), (0, 0.790, 0), 0.075, 0.070),
    ("neck", (0, 0.820, 0), (0, 0.890, 0.006), 0.034, 0.032),
    ("head", (0, 0.905, 0.012), (0, 0.950, 0.015), 0.048, 0.050),
    ("upper_arm", (0.105, 0.810, 0), (0.270, 0.810, 0), 0.030, 0.024),
    ("forearm", (0.270, 0.810, 0), (0.420, 0.810, 0), 0.024, 0.016),
    ("hand", (0.425, 0.808, 0), (0.500, 0.808, 0), 0.016, 0.012),
    ("thigh", (0.055, 0.520, 0), (0.055, 0.285, 0), 0.050, 0.034),
    ("shin", (0.055, 0.285, 0), (0.055, 0.050, 0), 0.034, 0.021),
    ("foot", (0.055, 0.021, -0.020), (0.055, 0.016, 0.075), 0.021, 0.016),
    ("toes", (0.055, 0.016, 0.080), (0.055, 0.012, 0.115), 0.016, 0.012),
]


def tube(a, b, ra, rb, round_=12, along=5):
    """a closed skin round a line, with round ends"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = unit(b - a)
    u = unit(np.cross(d, [0.3, 0.5, 0.8]))
    v = np.cross(d, u)
    rings = [(a - d * ra * np.sin(t), ra * np.cos(t)) for t in (1.1, 0.55)]
    rings += [(a + (b - a) * t, ra + (rb - ra) * t) for t in np.linspace(0, 1, along)]
    rings += [(b + d * rb * np.sin(t), rb * np.cos(t)) for t in (0.55, 1.1)]
    w = np.arange(round_) * 2 * np.pi / round_
    x = [a - d * ra, *(m + r * (np.cos(k) * u + np.sin(k) * v) for m, r in rings for k in w), b + d * rb]
    f, last = [], len(rings) * round_ + 1
    for k in range(round_):
        n = (k + 1) % round_
        f += [[0, 1 + n, 1 + k], [last, last - round_ + k, last - round_ + n]]
        for r in range(len(rings) - 1):
            p, q = 1 + r * round_, 1 + (r + 1) * round_
            f += [[p + k, p + n, q + n], [p + k, q + n, q + k]]
    return np.array(x), np.array(f)


def figure(height=1.72, wide=1.0):
    """a plain adult made of round pieces, for those who have no character at hand"""
    names, parent, joints = [], [], []
    for r, (up, at) in JOINTS.items():
        for s in ("",) if at[0] == 0 else SIDES:
            own = up if up is None or up in names else f"{up}_{s}"
            names.append(f"{r}_{s}" if s else r)
            parent.append(names.index(own) if own else -1)
            joints.append(np.array(at) * [WAY[s] if s else 1, 1, 1])
    P, F, B = [], [], []
    for r, a, b, ra, rb in FLESH:
        for s in ("",) if JOINTS[r][1][0] == 0 else SIDES:
            m = np.array([WAY[s] if s else 1, 1, 1])
            x, f = tube(np.array(a) * m, np.array(b) * m, ra * wide, rb * wide)
            F.append(f + sum(map(len, P)))
            P.append(x)
            B += [names.index(f"{r}_{s}" if s else r)] * len(x)
    B = np.stack((B, *np.zeros((3, len(B)), int)), 1)
    W = np.tile([1.0, 0, 0, 0], (len(B), 1))
    roles = {n: n for n in names}
    return nce.Character(names, parent, np.array(joints) * height, np.concatenate(P) * height, np.concatenate(F), B, W, roles=roles)


def variant(c, height=1.0, legs=1.0, heavy=0.0):
    """the same character smaller or taller, with longer or shorter legs, and `heavy` metres more on trunk, arms and legs"""
    names = {i: r for r, i in c.roles.items()}
    J, X = c.joints.copy(), c.points.copy()
    hip = min(J[c.roles[f"thigh_{s}"], 1] for s in SIDES)
    longer = lambda y: np.where(y < hip, y * legs, y + hip * (legs - 1))
    J[:, 1], X[:, 1] = longer(J[:, 1]), longer(X[:, 1])
    if heavy:
        share = dict(hips=1.0, spine=1.0, chest=0.7, thigh=0.6, shin=0.3, upper_arm=0.5, forearm=0.25, neck=0.3)
        much = np.zeros(len(c.names))
        for j in range(len(much)):
            k = j
            while k >= 0 and k not in names:
                k = c.parent[k]
            much[j] = share.get(names.get(k, "").rsplit("_", 1)[0] if names.get(k, "")[-2:] in ("_l", "_r") else names.get(k, ""), 0.0)
        X += outwards(c.points, c.faces) * (much[c.bones] * c.weights).sum(1)[:, None] * heavy
        X[:, 1] = np.maximum(X[:, 1], 0)
    roles = {r: c.names[i] for r, i in c.roles.items()}
    return nce.Character(c.names, list(c.parent), J * height, X * height, c.faces, c.bones, c.weights, roles=roles, parts=c.parts)


def outwards(x, f):
    _, same = np.unique(np.round(x, 6), axis=0, return_inverse=True)
    same, n = same.ravel(), np.zeros((len(x), 3))
    away = np.cross(x[f[:, 1]] - x[f[:, 0]], x[f[:, 2]] - x[f[:, 0]])
    for k in range(3):
        np.add.at(n, same[f[:, k]], away)
    return unit(n[same])


def example(name=None):
    """where an example character lies: "alex", or "sam" (CC0). Without a name the one that NEURAL_CHARACTER names, then Sam, for whom
    the ready movements were made, then Alex. They are looked for in the installed NeuralCharacterEngine and in a copy of its repo. None if
    there is none"""
    if name is None and Path(os.environ.get("NEURAL_CHARACTER", " ")).is_file():
        return os.environ["NEURAL_CHARACTER"]
    beside = Path(__file__).resolve().parents[2] / "NeuralCharacterEngine" / "examples"
    engine = Path(nce.__file__).resolve().parent
    folders = (engine / "examples", engine.parent / "examples", beside)
    return next((str(f / f"{n}.glb") for n in ([name] if name else ["sam", "alex"]) for f in folders if (f / f"{n}.glb").is_file()), None)


def load(path=None):
    """a character from a file, or an example by its name; without anything an example character; without that the plain figure"""
    if path in ("alex", "sam"):
        name, path = path, example(path)
        if path is None:
            raise FileNotFoundError(f"{name}.glb lies in the examples of NeuralCharacterEngine; clone it next to this repo, or install it")
    path = path or example()
    return nce.load(path) if path else figure()
