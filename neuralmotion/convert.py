"""Movements of others into the common format, whatever skeleton they were made for: BVH, glTF, and what NVIDIA ARDY gives.

Every skeleton is first brought into the common pose, exactly as the engine does it with characters. After that a turn means the same
for all of them, and nothing has to be matched by hand. Places are measured in heights of the hips, so long and short legs do not
matter either; what is left of the difference `clean` puts right."""

import re
from pathlib import Path

import nce
import numpy as np
from nce import Motion
from nce import roles as names_of
from nce.gltf import Glb
from scipy.spatial.transform import Rotation

from .edit import same_speed
from .turns import back, quats, spans, steady

# joints of ARDY's figures, with the one each hangs on, in the order of its files
CORE = (
    "Hips:-1 Spine:0 Spine1:1 Spine2:2 Spine3:3 Neck:4 Head:5 RightShoulder:4 RightArm:7 RightForeArm:8 RightHand:9 RightHandEnd:10 "
    "RightHandThumb1:10 LeftShoulder:4 LeftArm:13 LeftForeArm:14 LeftHand:15 LeftHandEnd:16 LeftHandThumb1:16 RightUpLeg:0 RightLeg:19 "
    "RightFoot:20 RightToeBase:21 LeftUpLeg:0 LeftLeg:23 LeftFoot:24 LeftToeBase:25"
)


# ---- skeletons ----
def known(names, parents):
    """{role: name}. Some makers use words in another sense than most; these are put right first"""
    try:
        return {r: names[i] for r, i in names_of.find(names, list(parents)).items()}
    except ValueError as problem:
        plain = [n.split(":")[-1] for n in names]
        low = " ".join(plain).lower()
        if "shin" in low and "upleg" not in low and "thigh" not in low:  # SOMA: "LeftLeg" is the thigh
            change = lambda n: re.sub(r"Shin", "Leg", re.sub(r"Leg", "UpLeg", n))
        elif "elbow" in low and "knee" in low:  # joints named instead of bones: "LeftHip", "LeftShoulder", "LeftElbow"
            words = dict(Collar="Clavicle", Shoulder="UpperArm", Elbow="ForeArm", Wrist="Hand", Hip="Thigh", Knee="Shin", Ankle="Foot")
            change = lambda n: n if n == "Hips" else re.sub("|".join(words), lambda m: words[m[0]], n)
        else:
            raise problem
        return {r: names[i] for r, i in names_of.find([change(n) for n in plain], list(parents)).items()}


def skeleton(names, parents, rest, tips=(), roles=None):
    """a character without a skin, from where its joints are at rest (upright). tips: (joint, place), such as the ends of the feet"""
    names, seen = list(names), {}
    for i, n in enumerate(names):  # every name once
        seen[n] = seen.get(n, 0) + 1
        names[i] = n if seen[n] == 1 else f"{n}.{seen[n]}"
    rest = np.asarray(rest, float)
    roles = roles or known(names, parents)
    size = np.ptp(rest[:, 1])
    points, bones = [*rest], [*range(len(rest))]
    for i, p in tips:
        points.append(np.asarray(p, float))
        bones.append(i)
    for s in "lr":  # the sole lies a little under the last joint of the foot
        i = names.index(roles.get(f"toes_{s}", roles[f"foot_{s}"]))
        points.append(rest[i] - [0, (0.015 if f"toes_{s}" in roles else 0.045) * size, 0])
        bones.append(i)
    n = len(points)
    B, W = np.zeros((n, 4), int), np.tile([1.0, 0, 0, 0], (n, 1))
    B[:, 0] = bones
    return nce.Character(names, list(parents), rest, np.array(points), np.zeros((0, 3), int), B, W, roles=roles)


def common(c, order, turned, hips, fps, name="", about=None, contacts=None):
    """the movement in the common format. c: the skeleton; order: which of the given joints each bone of c is; turned: how far every joint
    is turned from its rest, in the room of the file; hips: where they are there; contacts: n x 4, heel and toes, left and right"""
    F = c.facing
    R = F @ turned[:, order] @ F.T @ back(c.made)
    at = hips @ F.T * c.scale
    if contacts is None:
        # the floor is where the lower foot is while it is lowest: a jump does not count, nor does a single bad picture
        P = places(c, R, at)
        feet = np.stack([P[:, c.roles.get(f"toes_{s}", c.roles[f"foot_{s}"]), 1] for s in "lr"], 1).min(1)
        rest = min(c.joints[c.roles.get(f"toes_{s}", c.roles[f"foot_{s}"]), 1] for s in "lr")
        at = at - [0, np.percentile(feet, 15) - rest, 0]
    used = [r for r in names_of.ALL if r in c.roles]
    q = quats(R[:, [c.roles[r] for r in used]])
    m = Motion(used, q, at / c.tall, fps, False, name, {}, about)
    if contacts is not None:
        m.about["feet"] = note(contacts)
    return m


def note(contacts):
    from .clean import note as noted

    c = np.asarray(contacts, bool)
    return noted({"l": c[:, :2], "r": c[:, 2:4]})


def places(c, R, hips):
    P = np.empty((len(R), len(c.parent), 3))
    for j, p in enumerate(c.parent):
        P[:, j] = c.joints[j] if p < 0 else P[:, p] + R[:, p] @ (c.joints[j] - c.joints[p])
    return P + (hips - P[:, c.roles["hips"]])[:, None]


def chain(parents, own, first=None):
    """turns in the room from turns against the joint above"""
    G = own.copy()
    for j, p in enumerate(parents):
        if p >= 0:
            G[:, j] = G[:, p] @ own[:, j]
    return G


# ---- BVH ----
def read_bvh(path):
    """names, parents, offsets, ends [(joint, offset)], channels of every joint, seconds a picture, numbers"""
    words = Path(path).read_text(errors="replace").replace("\r", "\n").split()
    names, parents, offsets, ends, channels, stack, k = [], [], [], [], [], [], 1
    end = False
    if not words or words[0].upper() != "HIERARCHY":
        raise ValueError(f"{path} is no BVH file")
    while words[k].upper() != "MOTION":
        w = words[k].upper()
        if w in ("ROOT", "JOINT"):
            name = [words[k + 1]]
            k += 2
            while words[k] != "{":  # names with spaces
                name.append(words[k])
                k += 1
            names.append("_".join(name))
            parents.append(stack[-1] if stack else -1)
            offsets.append([0.0] * 3)
            channels.append([])
            stack.append(len(names) - 1)
        elif w == "END":
            end = True
            k += 2
        elif w == "OFFSET":
            v = [float(x) for x in words[k + 1 : k + 4]]
            if end:
                ends.append((stack[-1], v))
            else:
                offsets[stack[-1]] = v
            k += 3
        elif w == "CHANNELS":
            n = int(words[k + 1])
            channels[stack[-1]] = [x.lower() for x in words[k + 2 : k + 2 + n]]
            k += 1 + n
        elif w == "}":
            if end:
                end = False
            else:
                stack.pop()
        k += 1
    k = next(i for i in range(k, len(words)) if words[i].upper().startswith("FRAMES"))
    n = int(words[k + 1] if words[k].endswith(":") else words[k + 2])
    k = next(i for i in range(k, len(words)) if words[i].upper().startswith("TIME"))
    step = float(words[k + 1])
    x = np.array(words[k + 2 :], float)
    wide = sum(map(len, channels))
    n = min(n, len(x) // wide)
    return names, parents, np.array(offsets), ends, channels, step, x[: n * wide].reshape(n, wide)


def bvh(path, fps=30, roles=None):
    """a movement from a BVH file. roles: {'hips': 'name of the joint', ...} if they are not found by themselves"""
    names, parents, offsets, ends, channels, step, x = read_bvh(path)
    n, k = len(x), 0
    if n < 2:
        raise ValueError(f"{path} holds only {n} picture")
    own, at = np.tile(np.eye(3), (n, len(names), 1, 1)), np.tile(offsets, (n, 1, 1))
    for j, c in enumerate(channels):
        order, angles = "", []
        for w in c:
            if w.endswith("position"):
                at[:, j, "xyz".index(w[0])] = x[:, k]
            else:
                order += w[0].upper()
                angles.append(x[:, k])
            k += 1
        if order:
            own[:, j] = Rotation.from_euler(order, np.stack(angles, 1), degrees=True).as_matrix()
    G = chain(parents, own)
    rest, P = np.zeros((len(names), 3)), at.copy()
    for j, p in enumerate(parents):
        if p >= 0:
            rest[j] = rest[p] + offsets[j]
            P[:, j] = P[:, p] + np.einsum("nab,nb->na", G[:, p], at[:, j])
    c = skeleton(names, parents, rest, [(j, rest[j] + v) for j, v in ends], roles)
    order = [names.index(m) if m in names else j for j, m in enumerate(c.names)]
    m = common(c, order, G, P[:, order[c.roles["hips"]]], 1 / step, Path(path).stem, {"origin": "BVH"})
    return at_fps(m, fps)


def at_fps(m, fps):
    m = same_speed(m, fps) if abs(m.fps - fps) > 1e-3 else m
    m.fps = fps
    return m


def to_bvh(motion, character, path):
    """writes a BVH file with the bones of this character, in centimetres"""
    from .body import Body

    b = Body(character)
    R, hips = b.open(motion)
    P = b.places(R, hips)
    kids = {j: [] for j in range(-1, len(b.parent))}
    named = {j: r for r, j in b.roles.items()}
    keep = set(named)
    up = {j: b.above(b.parent[j], keep) for j in named}
    for j in sorted(named):
        kids[up[j]].append(j)
    lines, order = ["HIERARCHY"], []

    def write(j, deep):
        t, p = "  " * deep, up[j]
        o = (b.joints[j] - b.joints[p]) * 100 if p >= 0 else b.joints[j] * 100
        lines.extend([f"{t}{'JOINT' if p >= 0 else 'ROOT'} {named[j]}", t + "{", f"{t}  OFFSET {o[0]:.6f} {o[1]:.6f} {o[2]:.6f}"])
        lines.append(f"{t}  CHANNELS " + ("3 " if p >= 0 else "6 Xposition Yposition Zposition ") + "Zrotation Xrotation Yrotation")
        order.append(j)
        for k in kids[j]:
            write(k, deep + 1)
        if not kids[j]:
            side = 1 if named[j].endswith("_l") else -1
            tip = (0, 0, 5) if named[j].startswith(("toes", "foot", "eye")) else (0, 10, 0) if named[j] == "head" else (side * 3, 0, 0)
            lines.extend([f"{t}  End Site", t + "  {", f"{t}    OFFSET {tip[0]} {tip[1]} {tip[2]}", t + "  }"])
        lines.append(t + "}")

    write(b.roles["hips"], 0)
    lines += ["MOTION", f"Frames: {len(R)}", f"Frame Time: {1 / motion.fps:.8f}"]
    rows = [P[:, b.roles["hips"]] * 100]
    for j in order:
        M = back(R[:, up[j]]) @ R[:, j] if up[j] >= 0 else R[:, j]
        rows.append(Rotation.from_matrix(M).as_euler("ZXY", degrees=True))
    lines += [" ".join(f"{v:.6f}" for v in row) for row in np.concatenate(rows, 1)]
    Path(path).write_text("\n".join(lines) + "\n")


# ---- glTF ----
def sampled(g, a, s, t, wide):
    """a channel of a glTF animation at the seconds t"""
    when, x = g.array(s["input"]).astype(float), g.array(s["output"]).astype(float)
    how = s.get("interpolation", "LINEAR")
    x = x.reshape(len(when), -1, wide) if how == "CUBICSPLINE" else x.reshape(len(when), wide)
    if len(when) == 1:
        return np.tile(x[0, 1] if how == "CUBICSPLINE" else x[0], (len(t), 1))
    i = np.clip(np.searchsorted(when, t, side="right") - 1, 0, len(when) - 2)
    long = when[i + 1] - when[i]
    f = np.clip((t - when[i]) / np.maximum(long, 1e-9), 0, 1)[:, None]
    if how == "STEP":
        return np.where(f < 1, x[i], x[i + 1])
    if how == "CUBICSPLINE":
        d = long[:, None]
        f2, f3 = f * f, f * f * f
        return (2 * f3 - 3 * f2 + 1) * x[i, 1] + d * (f3 - 2 * f2 + f) * x[i, 2] + (3 * f2 - 2 * f3) * x[i + 1, 1] + d * (f3 - f2) * x[i + 1, 0]
    b = x[i + 1]
    if wide == 4:  # the short way round
        b = np.where((x[i] * b).sum(1, keepdims=True) < 0, -b, b)
    return x[i] * (1 - f) + b * f


def gltf(path, clip=0, fps=30, roles=None):
    """a movement from a .glb file. clip: its number or its name"""
    g = Glb(path)
    d, nodes = g.json, g.json["nodes"]
    clips = d.get("animations") or []
    if not clips:
        raise ValueError(f"{path} holds no movement")
    names = [a.get("name", str(i)) for i, a in enumerate(clips)]
    if isinstance(clip, str):
        if clip not in names:
            raise ValueError(f"{path} has no movement {clip!r}, only: {', '.join(names)}")
        clip = names.index(clip)
    a = clips[clip]
    long = max(float(g.array(s["input"]).max()) for s in a["samplers"])
    n = max(int(round(long * fps)), 1) + 1
    t = np.arange(n) / fps
    parent = [-1] * len(nodes)
    for i, x in enumerate(nodes):
        for k in x.get("children", ()):
            parent[k] = i
    from nce.character import local

    still = [local(x) for x in nodes]
    part = lambda i: dict(translation=nodes[i].get("translation", (0, 0, 0)), rotation=nodes[i].get("rotation", (0, 0, 0, 1)))
    M = {}
    for ch in a["channels"]:
        i, what = ch["target"].get("node"), ch["target"]["path"]
        if i is None or what not in ("translation", "rotation", "scale"):
            continue
        M.setdefault(i, {})[what] = sampled(g, a, a["samplers"][ch["sampler"]], t, 4 if what == "rotation" else 3)
    world = {}

    def place(i):
        if i in world:
            return world[i]
        own = np.tile(still[i], (n, 1, 1))
        if i in M:
            q = M[i].get("rotation", np.tile(part(i)["rotation"], (n, 1)))
            size = M[i].get("scale", np.tile(nodes[i].get("scale", (1, 1, 1)), (n, 1)))
            own[:, :3, :3] = Rotation.from_quat(q).as_matrix() * size[:, None]
            own[:, :3, 3] = M[i].get("translation", np.tile(part(i)["translation"], (n, 1)))
        world[i] = (place(parent[i]) if parent[i] >= 0 else np.eye(4)) @ own
        return world[i]

    def rest(i):
        return (rest(parent[i]) if parent[i] >= 0 else np.eye(4)) @ still[i]

    if d.get("skins"):
        c = nce.load(path, roles)
        used = sorted({j for s in d["skins"] for j in s["joints"]})
        bind = {}
        for s in d["skins"]:
            if "inverseBindMatrices" in s:
                for j, m in zip(s["joints"], g.array(s["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)):
                    bind.setdefault(j, np.linalg.inv(m.astype(float)))
        own = [nodes[j].get("name", str(j)) for j in used]
    else:  # only bones: everything that moves, and what lies between
        used = sorted({k for i in M for k in chain_up(parent, i)} | {k for i in M for k in below(nodes, i)})
        bind, own = {}, [nodes[j].get("name", str(j)) for j in used]
        up = [next((used.index(k) for k in chain_up(parent, parent[j]) if k in used), -1) if parent[j] >= 0 else -1 for j in used]
        c = skeleton(own, up, np.array([rest(j)[:3, 3] for j in used]), roles=roles)
    G = np.stack([straight(place(j)) @ straight((bind[j] if j in bind else rest(j))[None])[0].T for j in used], 1)
    order = [own.index(m) for m in c.names]
    hips = place(used[order[c.roles["hips"]]])[:, :3, 3]
    about = {"origin": "glTF"}
    if note_ := d.get("asset", {}).get("copyright"):
        about["licence"] = note_
    return common(c, order, G, hips, fps, names[clip], about)


def chain_up(parent, i):
    out = []
    while i >= 0:
        out.append(i)
        i = parent[i]
    return out


def below(nodes, i):
    return [i, *(k for c in nodes[i].get("children", ()) for k in below(nodes, c))]


def straight(M):
    """only the turn of a 4 x 4 matrix, without its size"""
    u, _, v = np.linalg.svd(M[:, :3, :3])
    flip = np.sign(np.linalg.det(u @ v))
    u[:, :, 2] *= flip[:, None]
    return u @ v


# ---- NVIDIA ARDY ----
def ardy(path, take=None, fps=30, skeleton_file=None):
    """a movement from a file of `generate.py`, or from one that ARDY's own scripts/generate.py wrote. take: which try; the best one if not given"""
    d = np.load(path, allow_pickle=False)
    s = np.load(skeleton_file) if skeleton_file else d
    have = set(d.files)
    if {"turns", "hips"} <= have:  # ours: turns against the joint above, w x y z, 16 bits
        if not {"names", "up", "rest"} <= set(s.files):
            raise ValueError(f"{path} does not say which skeleton it is for; name the file with skeleton_file=")
        names, up, rest = [str(x) for x in s["names"]], s["up"].tolist(), s["rest"].astype(float)
        k = take if take is not None else int(np.argmin(d["marks"])) if "marks" in have else 0
        q = d["turns"][k].astype(float)[..., [1, 2, 3, 0]]
        G = chain(up, Rotation.from_quat(q.reshape(-1, 4)).as_matrix().reshape(*q.shape[:2], 3, 3))
        hips, feet = d["hips"][k].astype(float), d["feet"][k] if "feet" in have else None
    elif {"local_rot_mats", "posed_joints"} <= have:
        own, P = d["local_rot_mats"].astype(float), d["posed_joints"].astype(float)
        names, up = figure_of(own.shape[1])
        G = chain(up, own)
        rest = np.zeros((len(names), 3))
        for j, p in enumerate(up):  # the bones do not change their length: any picture shows it
            if p >= 0:
                rest[j] = rest[p] + np.median(np.einsum("nba,nb->na", G[:, p], P[:, j] - P[:, p]), 0)
        hips, feet = P[:, 0], d["foot_contacts"] if "foot_contacts" in have else None
    else:
        raise ValueError(f"{path} is no file of ARDY: it holds {', '.join(sorted(have))}")
    c = skeleton(names, up, rest)
    order = [names.index(m) for m in c.names]
    about = {"origin": "NVIDIA ARDY"}
    for key in ("text", "about"):
        if key in have:
            about["text" if key == "text" else "origin"] = str(d[key])
    m = common(c, order, G, hips, float(d["fps"]), Path(path).stem, about, feet)
    return at_fps(m, fps)


def figure_of(count):
    """names and parents of ARDY's figures, by how many joints they have"""
    if count == 27:
        rows = [x.split(":") for x in CORE.split()]
        return [n for n, _ in rows], [int(p) for _, p in rows]
    try:
        from ardy.skeleton.definitions import SOMASkeleton30, SOMASkeleton77
    except ImportError:
        raise ValueError(f"a figure with {count} joints can only be read where ARDY is installed; `neuralmotion make` writes files that need nothing")
    for k in (SOMASkeleton30, SOMASkeleton77):
        rows = k.bone_order_names_with_parents
        if len(rows) == count:
            names = [n for n, _ in rows]
            return names, [names.index(p) if p else -1 for _, p in rows]
    raise ValueError(f"a figure with {count} joints is not one of a person")


# ---- any file ----
def load(path, clip=0, fps=30, roles=None, take=None):
    """a movement from any file this package reads"""
    kind = Path(path).suffix.lower()
    if kind == ".json":
        return Motion.load(path)
    if kind == ".bvh":
        return bvh(path, fps, roles)
    if kind in (".glb", ".vrm"):
        return gltf(path, clip, fps, roles)
    if kind == ".npz":
        return ardy(path, take, fps)
    raise ValueError(f"{path}: only .motion.json, .bvh, .glb, .vrm and .npz of ARDY can be read")


__all__ = ["ardy", "bvh", "gltf", "load", "skeleton", "spans", "steady", "to_bvh"]
