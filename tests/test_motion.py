"""What the repair does, in numbers. Every test says what it measured:

python tests/test_motion.py           all of them, two to five minutes
python tests/test_motion.py loop      only those with this word in their name"""

import importlib
import json
import struct
import subprocess
import sys
import tempfile
import time
import types
from pathlib import Path

import numpy as np
from nce import Motion
from scipy.spatial.transform import Rotation

import neuralmotion as nm
from neuralmotion import figure, grips, wishes
from neuralmotion.__main__ import main
from neuralmotion.body import Body
from neuralmotion.clean import noted
from neuralmotion.library import index as library_index
from neuralmotion.turns import back, matrices, quats, turned, vectors

KEEP = tempfile.TemporaryDirectory(prefix="neuralmotion_")  # goes away at the end
FOLDER = Path(KEEP.name)
SAM = Body(figure.load("sam"))  # the ready movements were made for this body


def turn(axis, angles):
    return Rotation.from_rotvec(np.outer(np.atleast_1d(angles), axis)).as_matrix()


def waves(n, fps, much, seed):
    """slow drifting and quick trembling, the same every time"""
    r, t = np.random.default_rng(seed), np.arange(n) / fps
    slow = sum(np.sin(2 * np.pi * f * t[:, None] + r.uniform(0, 6.28, 3)) for f in (0.45, 0.8)) / 2
    return much * (slow + 0.15 * r.standard_normal((n, 3)))


def spoiled(m, slide=0.02, sink=0.02, tremble=0.6, seed=1):
    """a clean movement, made as bad as generated ones are: feet slide, the floor is not kept, everything trembles a little"""
    n, r = len(m.hips), np.random.default_rng(seed)
    M = matrices(m.turns)
    M = M @ Rotation.from_rotvec(np.radians(tremble) * r.standard_normal((n * M.shape[1], 3))).as_matrix().reshape(M.shape)
    hips = m.hips + waves(n, m.fps, slide / SAM.tall, seed) - [0, sink / SAM.tall, 0]
    about = {k: v for k, v in m.about.items() if k not in ("feet", "touch")}
    return Motion(m.bones, quats(M), hips, m.fps, m.loop, m.name, m.parts, about)


def say(what, r):
    print(f"      {what:34} " + "  ".join(f"{k} {v}" for k, v in r.items()))


# ---- repair ----
def test_feet_and_floor():
    for name in ("walk", "turn_around", "squat"):
        good = nm.get(name)
        bad = spoiled(good)
        on = noted(good)  # who stands when is known here, so both are measured at the same steps
        before = nm.report(bad, SAM, on)
        t = time.perf_counter()
        new = nm.clean(bad, SAM)  # it has to find the steps itself
        t = time.perf_counter() - t
        after = nm.report(new, SAM, on)
        say(f"{name}, before", before)
        say(f"{name}, after {t:.1f} s", after)
        assert before["slide_mm"] > 10 and before["under_floor_mm"] > 10
        assert after["slide_mm"] < 5 and after["under_floor_mm"] < 1 and after["inside_mm"] < 3 and after["beyond_joints_deg"] < 5


def test_limbs_out_of_the_body():
    m = nm.get("idle_calm")
    M = matrices(m.turns)
    for s, way in (("l", 1), ("r", -1)):  # both arms 14 degrees into the hips
        for role in ("upper_arm", "forearm", "hand"):
            k = m.bones.index(f"{role}_{s}")
            M[:, k] = turn([0, 0, 1], -way * np.radians(14)) @ M[:, k]
    bad = Motion(m.bones, quats(M), m.hips, m.fps, m.loop, m.name, {}, m.about)
    before, after = nm.report(bad, SAM), nm.report(nm.clean(bad, SAM), SAM)
    say("arms in the hips, before", before)
    say("arms in the hips, after", after)
    assert before["inside_mm"] > 15 and after["inside_mm"] < 2 and after["slide_mm"] < 1


def test_joints_in_their_range():
    m = nm.get("idle_calm")
    M, k = matrices(m.turns), [m.bones.index(x) for x in ("forearm_l", "hand_l")]
    M[:, k] = M[:, [m.bones.index("upper_arm_l")]] @ turn([0, 1, 0], np.radians(45))[None] @ back(M[:, [m.bones.index("upper_arm_l")]]) @ M[:, k]
    bad = Motion(m.bones, quats(M), m.hips, m.fps, m.loop, m.name, {}, m.about)
    before, after = nm.report(bad, SAM), nm.report(nm.clean(bad, SAM), SAM)
    say("elbow bent backwards, before", before)
    say("elbow bent backwards, after", after)
    assert before["beyond_joints_deg"] > 20 and after["beyond_joints_deg"] < 2


def test_hand_reaches():
    m, to = nm.get("idle_weight"), np.array([-0.25, 1.15, 0.42])
    new = nm.reach(m, SAM, "hand_r", to, start=1.0, end=2.0)
    R, h = SAM.open(new)
    P = SAM.places(R, h)
    k = slice(int(1.0 * m.fps), int(2.0 * m.fps) + 1)
    away = {}
    for what, at in (("palm", P[k, SAM.roles["hand_r"]] + R[k][:, SAM.roles["hand_r"]] @ SAM.palm("r")), ("wrist", P[k, SAM.roles["hand_r"]])):
        away[what] = float(np.linalg.norm(at - to, axis=1).max() * 1000)
    print("      farthest from the target: " + ", ".join(f"{w} {v:.1f} mm" for w, v in away.items()))
    assert min(away.values()) < 5


# ---- loops and editing ----
def test_loop_without_a_seam():
    walk = nm.loops.unroll(nm.get("walk"), 4)
    long = spoiled(walk, slide=0.004, sink=0, tremble=0.2)
    raw = nm.edit.cut(long, 0.3, long.seconds - 0.4)
    simply = Motion(raw.bones, raw.turns, raw.hips - raw.hips[:1] * [1, 0, 1], raw.fps, True)
    ring = nm.loops.loop(raw)
    a, b = nm.loops.seam(simply), nm.loops.seam(nm.clean(ring, SAM))
    print(f"      jolt at the seam against the rest: cut anywhere {a:.1f} x, found and closed {b:.2f} x; {ring.seconds:.2f} s of {raw.seconds:.2f} s")
    assert ring.loop and a > 3 and b < 1.6


def test_in_loop_and_out():
    m = nm.get("chair_sit")
    a, b = m.parts["loop"]
    M = matrices(m.turns)
    off = np.degrees(np.linalg.norm(vectors(back(M[a]) @ M[b]), axis=-1).max())
    print(f"      sitting: in {a / m.fps:.1f} s, loop {(b - a) / m.fps:.1f} s; its end differs from its start by {off:.2f} degrees")
    assert off < 0.1 and np.abs(m.hips[a] - m.hips[b]).max() < 1e-3


def test_editing():
    walk, wave = nm.get("walk"), nm.get("wave")
    twice = nm.edit.mirror(nm.edit.mirror(wave))
    off = np.degrees(np.linalg.norm(vectors(back(matrices(wave.turns)) @ matrices(twice.turns)), axis=-1).max())
    fast = nm.edit.speed(walk, 1.25)
    joined = nm.edit.join(wave, nm.get("bow"))
    half = nm.edit.blend(nm.get("idle_calm"), nm.get("idle_look"), 0.5)
    other, n = nm.edit.vary(wave, seed=3), 60
    print(
        f"      mirrored twice: {off:.3f} degrees off; 1.25 times faster: {walk.seconds:.2f} -> {fast.seconds:.2f} s; joined {joined.seconds:.1f} s"
    )
    assert off < 0.1 and abs(fast.seconds * 1.25 - walk.seconds) < 0.05
    assert max(nm.report(joined, SAM)["fastest_deg_s"], 1) < 1.3 * max(
        nm.report(wave, SAM)["fastest_deg_s"], nm.report(nm.get("bow"), SAM)["fastest_deg_s"]
    )
    assert np.isfinite(half.turns).all() and np.abs(other.turns[:n] - wave.turns[:n]).max() > 0.005


# ---- formats ----
def apart(a, b):
    """how far two movements are from each other on the same body: degrees and millimetres"""
    b = nm.edit.same_speed(b, a.fps)
    n = min(len(a.hips), len(b.hips))
    (Ra, ha), (Rb, hb) = SAM.open(a), SAM.open(b)
    named = [SAM.roles[r] for r in a.bones if r in b.bones and r in SAM.roles]
    angle = np.linalg.norm(vectors(back(Ra[:n, named]) @ Rb[:n, named]), axis=-1)
    away = np.linalg.norm(SAM.places(Ra[:n], ha[:n]) - SAM.places(Rb[:n], hb[:n]), axis=-1)[:, named]
    return float(np.degrees(angle.max())), float(away.max() * 1000)


def test_bvh_there_and_back():
    for name in ("wave", "chair_sit"):
        m = nm.get(name)
        nm.convert.to_bvh(m, SAM.c, FOLDER / f"{name}.bvh")
        angle, away = apart(m, nm.convert.load(FOLDER / f"{name}.bvh"))
        print(f"      {name}: at most {angle:.2f} degrees and {away:.1f} mm off after writing and reading BVH")
        assert angle < 0.5 and away < 5


def glb(m, c, path):
    """a small glTF file: only bones, and one movement"""
    R, hips = SAM.open(m)
    P = SAM.places(R, hips)
    n, data, views, accessors = len(R), b"", [], []

    def put(a, kind):
        nonlocal data
        a = np.ascontiguousarray(a, "<f4")
        views.append(dict(buffer=0, byteOffset=len(data), byteLength=a.nbytes))
        accessors.append(
            dict(
                bufferView=len(views) - 1,
                componentType=5126,
                count=len(a),
                type=kind,
                min=np.atleast_1d(a.min(0)).tolist(),
                max=np.atleast_1d(a.max(0)).tolist(),
            )
        )
        data += a.tobytes()
        return len(accessors) - 1

    time_ = put(np.arange(n) / m.fps, "SCALAR")
    nodes, samplers, channels = [], [], []
    for j, p in enumerate(c.parent):
        up = c.joints[p] if p >= 0 else np.zeros(3)
        nodes.append(dict(name=c.names[j], translation=(c.joints[j] - up).tolist(), children=[k for k, q in enumerate(c.parent) if q == j]))
        if not nodes[-1]["children"]:
            del nodes[-1]["children"]
        own = back(R[:, p]) @ R[:, j] if p >= 0 else R[:, j]
        moves = [("rotation", Rotation.from_matrix(own).as_quat(), "VEC4")] + ([("translation", P[:, j], "VEC3")] if p < 0 else [])
        for what, values, kind in moves:
            channels.append(dict(sampler=len(samplers), target=dict(node=j, path=what)))
            samplers.append(dict(input=time_, output=put(values, kind), interpolation="LINEAR"))
    head = dict(asset=dict(version="2.0"), scene=0, scenes=[dict(nodes=[j for j, p in enumerate(c.parent) if p < 0])], nodes=nodes)
    head |= dict(
        animations=[dict(name="test", samplers=samplers, channels=channels)],
        accessors=accessors,
        bufferViews=views,
        buffers=[dict(byteLength=len(data))],
    )
    text = json.dumps(head).encode()
    text += b" " * (-len(text) % 4)
    whole = struct.pack("<III", 0x46546C67, 2, 28 + len(text) + len(data)) + struct.pack("<II", len(text), 0x4E4F534A) + text
    Path(path).write_bytes(whole + struct.pack("<II", len(data), 0x004E4942) + data)


def test_gltf():
    m = nm.get("wave")
    glb(m, SAM.c, FOLDER / "wave.glb")
    angle, away = apart(m, nm.convert.load(FOLDER / "wave.glb"))
    print(f"      at most {angle:.2f} degrees and {away:.1f} mm off after reading glTF")
    assert angle < 0.5 and away < 5


def test_ardy_file():
    """a file laid out like those of ARDY, made here from a movement by rules: other rest pose, 20 pictures a second, 27 joints"""
    names, up = nm.convert.figure_of(27)
    m = nm.edit.same_speed(nm.get("wave"), 20)
    size = {
        "Hips": (0, 0, 0),
        "UpLeg": (0.1, -0.05, 0),
        "Leg": (0, -0.42, 0),
        "Foot": (0, -0.41, 0),
        "ToeBase": (0, -0.06, 0.13),
        "Neck": (0, 0.2, 0),
    }
    size |= {
        "Spine": (0, 0.1, 0),
        "Head": (0, 0.1, 0.01),
        "Shoulder": (0.03, 0.15, 0),
        "Arm": (0.13, 0, 0),
        "ForeArm": (0.27, 0, 0),
        "Hand": (0.25, 0, 0),
    }
    size |= {"HandEnd": (0.1, 0, 0), "HandThumb1": (0.03, 0, 0.03)}
    rest = np.zeros((27, 3))
    for j in range(1, 27):
        plain = names[j].removeprefix("Left").removeprefix("Right").rstrip("123" if "Spine" in names[j] else "")
        rest[j] = rest[up[j]] + np.array(size[plain]) * [-1 if names[j].startswith("Right") else 1, 1, 1]
    c = nm.convert.skeleton(names, up, rest)
    body = Body(c)
    R, hips = body.open(m)
    order = [c.names.index(x) for x in names]
    R, P = R[:, order], body.places(R, hips)[:, order]
    own = np.stack([back(R[:, p]) @ R[:, j] if p >= 0 else R[:, j] for j, p in enumerate(up)], 1)
    np.savez(FOLDER / "raw.npz", local_rot_mats=own, posed_joints=P, foot_contacts=np.ones((len(R), 4), bool), fps=20)
    angle, away = apart(m, nm.convert.load(FOLDER / "raw.npz", fps=20))
    print(f"      at most {angle:.2f} degrees and {away:.1f} mm off after reading it")
    assert angle < 1 and away < 10


# ---- the library, other bodies, the command line ----
# limbs lie on or against the body there, or fingers on the floor; these are known to go in up to 2 cm
CLOSE = """floor_sit floor_calm bath_lie yoga_tree shower_soap hair_brush face_wash low_wipe sofa_phone hands_wash clap sink_wash ukulele_play
    sofa_read desk_think wardrobe_open""".split()


def test_library():
    known, size, rest = nm.library(), 0, {}
    for name, path in known.items():
        m = Motion.load(path)
        size += Path(path).stat().st_size
        assert "CC0" in m.about["licence"] and "rules" in m.about["origin"], name
        if m.parts:
            assert m.parts["in"][1] == m.parts["loop"][0] and m.parts["loop"][1] == m.parts["out"][0] and m.parts["out"][1] == len(m.hips) - 1, name
    print(f"      {len(known)} movements, {size / 1e6:.1f} MB")
    for name in list(known)[:: max(1, len(known) // 12)]:
        r = nm.report(nm.get(name), SAM)
        most = 20 if name in CLOSE else 2
        rest[name] = r["slide_worst_mm"], r["under_floor_mm"], r["inside_mm"]
        assert r["slide_worst_mm"] < 4 and r["under_floor_mm"] < most and r["inside_mm"] < most, (name, r)
    print(
        "      every ninth or so, millimetres of sliding, in the floor, in the body: "
        + "; ".join(f"{n} {a} {b} {c}" for n, (a, b, c) in rest.items())
    )


# hands that cannot be where they are wanted while the arm stays out of the body: up to how many millimetres they miss, and why
MISS = {}


def held(body, m, name, **options):
    """{side: how far the palm is from where the rule wants it, in mm, at the pictures at which it does something to a thing of the room}"""
    f, _, usual = nm.rules.MADE[name]
    p, out = f(body, round(m.fps), **{**usual, **options}), {}
    if any(a.face or (a.on * (a.goal[:, 1] < 0.3)).any() for a in p.arms.values()):
        p.solve()  # a hand on the floor or on a table lies on its skin, however thick that is; only then its goal is known
    R, hips = body.open(m)
    P = body.places(R, hips)
    for s, a in p.arms.items():
        h = body.roles[f"hand_{s}"]
        on = (a.on > 0.98) & (a.lap < 0.01) & (np.max([np.broadcast_to(w, p.n) for *_, w in a.near], 0) < 0.02 if a.near else True)
        if on.sum() > 1:
            out[s] = 1000 * np.linalg.norm(P[:, h] + R[:, h] @ body.palm(s) - a.goal, axis=1)[on]
    return out


def test_hands_stay_at_their_place():
    """a hand that opens, wipes or holds something is there, although the arms are kept out of the body: in every picture of all movements"""
    nm.rules.every()
    worst, middle = [], []
    for name, path in nm.library().items():
        m = Motion.load(path)
        for s, off in held(SAM, m, name).items():
            worst.append((round(float(off.max()), 1), name, s))
            middle.append(np.median(off))
            most = MISS.get(name, (20, ""))[0]
            assert off.max() < most, (name, s, off.max(), "mm")
        for t in m.about.get("touch", ()):  # what the notes say is so
            R, hips = SAM.open(m)
            k, h = round(t["start"] * m.fps), SAM.roles[f"hand_{t['hand']}"]
            palm = SAM.places(R, hips)[k, h] + R[k, h] @ SAM.palm(t["hand"])
            off = 1000 * np.linalg.norm(palm - t["palm"])
            assert off < MISS.get(name, (20, ""))[0], (name, t, off)
    print(
        f"      {len(worst)} hands of {len({n for _, n, _ in worst})} movements: usually {np.median(middle):.1f} mm off, at worst {sorted(worst)[-5:]}"
    )


def in_the_hand(body, R, P, s, place):
    """where a place of a hand (see grips.py) is in the room, for every picture; without a place: its axes, in columns"""
    T = R[:, body.roles[f"hand_{s}"]]
    side = 1 if s == "l" else -1
    A = np.stack((T[..., 0] * side, -T[..., 1], T[..., 2]), -1)  # fingers, out of the palm, thumb
    return A if place is None else P[:, body.roles[f"hand_{s}"]] + A @ np.asarray(place, float) * body.c.height / grips.USUAL


def test_at_the_lips():
    """with the grips of NeuralHome it is the rim of the cup that gets to the lips, the apple and the bristles, and not the hand"""
    words, tip = [], turned(np.radians(35) * np.array([-1.0, 0, 0])).T  # so far a cup tips there
    for who, body in (("Sam", SAM), ("Alex", Body(figure.load("alex")))):
        for name in "sofa_drink chair_drink drink eat_apple teeth_brush".split():
            m = nm.get(name) if body is SAM else nm.make(name, body, fps=30)
            R, hips = body.open(m)
            a, b = m.parts["loop"]
            R, P = R[a:b], body.places(R, hips)[a:b]
            q, put = body.roles["head"], lambda place: in_the_hand(body, R, P, "r", place)
            lips = P[:, q] + R[:, q] @ body.mouth()
            if name == "teeth_brush":
                looks, handle = (np.einsum("nba,nb->na", R[:, q], put(None) @ np.array(v)) for v in grips.BRISTLES[1:])  # as the head sees it
                assert looks[:, 2].max() < -0.7, (who, looks.max(0))  # at the teeth
                assert handle[:, 0].max() < -0.7 and handle[:, 2].min() > 0.05, (who, handle.max(0), handle.min(0))  # and away from the cheek
                palm = np.einsum("nba,nb->na", R[:, q], P[:, body.roles["hand_r"]] + R[:, body.roles["hand_r"]] @ body.palm("r") - lips)
                assert palm[:, 1].max() < -0.03, (who, palm.max(0))  # the hand is not in front of the mouth
                off = np.linalg.norm(put(grips.BRISTLES[0]) - lips, axis=1)
            elif name == "eat_apple":
                off = np.linalg.norm(put(grips.APPLE) - lips, axis=1) - 0.036
            else:  # the cup stays upright, its handle is in the hand, and it is 8 cm wide
                front = put(None) @ np.array(grips.CUP[1])
                x = np.stack((front[:, 2], 0 * front[:, 0], -front[:, 0]), 1) / np.hypot(front[:, 0], front[:, 2])[:, None]
                top = put(grips.CUP[0]) + ([0, 0.040, 0] - 0.060 * x) @ tip
                rim = [top + 0.040 * np.array([np.sin(u), 0, np.cos(u)]) @ tip for u in np.linspace(0, 2 * np.pi, 72)]
                off = np.linalg.norm(np.array(rim) - lips, axis=2).min(0)
            near = 1000 * off.min()
            there = (1000 * off < near + 15).sum() / m.fps
            words.append(f"{who}, {name}: {near:.0f} mm, for {there:.1f} s")
            assert abs(near) < 8 and there > 0.5, (who, name, near, there)
    print("      " + "; ".join(words))


def test_things_lie_in_the_hand():
    """with the grips of NeuralHome the pen writes on the desk, the blade stays on the board, and one stick runs through both hands"""
    words = []
    for name in "desk_write desk_study board_chop broom_sweep mop_floor carry ukulele_play".split():
        m = Motion.load(nm.library()[name])
        R, hips = SAM.open(m)
        a, b = m.parts["loop"]
        R, P = R[a:b], SAM.places(R, hips)[a:b]
        put = lambda s, place: in_the_hand(SAM, R, P, s, place)
        if name.startswith("desk"):
            over = 1000 * (put("r", grips.PEN)[:, 1] - m.about["touch"][0]["at"][1])
            words.append(f"{name}: the pen {over.min():.0f} to {over.max():.0f} mm over the desk")
            assert over.min() > -3 and np.median(over) < 5 and over.max() < 25, (name, over.min(), over.max())
        elif name == "board_chop":
            over = 1000 * (np.min([put("r", x)[:, 1] for x in grips.KNIFE], 0) - m.about["touch"][0]["at"][1])
            words.append(f"{name}: the blade {over.min():.0f} to {over.max():.0f} mm over the board")
            assert over.min() > -3 and over.max() < 20, (over.min(), over.max())
        elif name == "carry":
            wide = 1000 * np.linalg.norm(put("l", grips.OPEN) - put("r", grips.OPEN), axis=1)
            words.append(f"{name}: hands {wide.min():.0f} to {wide.max():.0f} mm apart")
            assert abs(wide - 300).max() < 10, wide
        elif name == "ukulele_play":
            neck, front = put("l", None) @ np.array(grips.NECK[1]), put("l", None) @ np.array(grips.NECK[2])
            words.append(f"{name}: the strings look ahead by {front[:, 2].min():.2f}, the neck goes up by {neck[:, 1].min():.2f}")
            assert front[:, 2].min() > 0.8 and neck[:, 1].min() > 0.4 and neck[:, 0].min() > 0.7  # so the thumb is behind the neck
        else:
            top, low = put("l", grips.END[0]), put("r", grips.STICK[0])
            way = (top - low) / np.linalg.norm(top - low, axis=1, keepdims=True)
            stick = put("l", None) @ np.array(grips.END[1])
            off = 1000 * np.linalg.norm(np.cross(low - top, stick / np.linalg.norm(stick, axis=1, keepdims=True)), axis=1)
            end = top[:, 1] - way[:, 1] * 1.405
            words.append(f"{name}: lower hand {off.max():.0f} mm beside the stick, which ends {1000 * abs(end).max():.0f} mm from the floor")
            assert off.max() < 40 and abs(end).max() < 0.03, (name, off.max(), end)
    print("      " + "; ".join(words))


def test_book_in_bed():
    """the palms are under the book, as far apart as it is wide, and look to the eyes, also over a full chest"""
    for who, body in (("Sam", SAM), ("Alex", Body(figure.load("alex")))):
        m = nm.get("bed_read") if body is SAM else nm.make("bed_read", body, fps=30)
        R, hips = body.open(m)
        a, b = m.parts["loop"]
        R, P = R[a:b], body.places(R, hips)[a:b]
        palms = {s: P[:, body.roles[f"hand_{s}"]] + R[:, body.roles[f"hand_{s}"]] @ body.palm(s) for s in "lr"}
        wide = 1000 * np.linalg.norm(palms["l"] - palms["r"], axis=1)
        eyes = P[:, body.roles["head"]] + R[:, body.roles["head"]] @ (body.mouth() + [0, 0.063, -0.035])
        look = min(
            ((eyes - palms[s]) / np.linalg.norm(eyes - palms[s], axis=1, keepdims=True) * -R[:, body.roles[f"hand_{s}"], :, 1]).sum(1).min()
            for s in "lr"
        )
        print(f"      {who}: palms {wide.min():.0f} to {wide.max():.0f} mm apart, they look to the eyes by {look:.2f}")
        assert abs(wide - 179).max() < 10 and look > 0.8 and "hand_l" not in m.about.get("misses", {})


def test_soft_things():
    """with a blanket, a pillow, a jacket and a cup in the hands: these go together, and as far as they have to"""
    for who, body in (("Sam", SAM), ("Alex", Body(figure.load("alex")))):
        words = []
        for name in "blanket_up blanket_off pillow_shake coat_look bed_fold jacket_on walk_cup".split():
            m = nm.get(name) if body is SAM else nm.make(name, body, fps=30)
            R, hips = body.open(m)
            P, t = body.places(R, hips), np.arange(len(R)) / m.fps
            l, r = (P[:, body.roles[f"hand_{s}"]] + R[:, body.roles[f"hand_{s}"]] @ body.palm(s) for s in "lr")
            a, b = m.parts.get("loop", (0, len(R)))
            wide = np.linalg.norm(l - r, axis=1)[a:b]
            if name.startswith("blanket"):  # between chest and belly, with the edge held straight
                q = body.roles["chest"]
                along = [((x - P[:, q]) * R[:, q, :, 1]).sum(1)[a:b] for x in (l, r)]
                words.append(
                    f"{name}: hands {100 * wide.min():.0f} to {100 * wide.max():.0f} cm apart, {100 * np.ptp(along[0]):.0f} cm along the body"
                )
                assert np.ptp(wide) < 0.04 and np.ptp(along[0]) > 0.2 and abs(along[0] - along[1]).max() < 0.02
            elif name in ("pillow_shake", "coat_look"):  # a stiff thing between the palms, back in its place at the end of the loop
                words.append(f"{name}: {100 * wide.min():.0f} to {100 * wide.max():.0f} cm")
                back = max(np.linalg.norm(x[b] - x[a]) for x in (l, r))
                assert np.ptp(wide) < 0.02 and np.ptp(l[a:b, 1]) > 0.2 and back < 0.01, (who, name, wide.min(), wide.max(), back)
            elif name == "bed_fold":
                k = [round(x * m.fps) for x in (m.about["touch"][0]["start"], m.about["touch"][0]["end"])]
                go = (l[k[1]] - l[k[0]]) * 100
                words.append(f"{name}: {go[0]:.0f} cm to the left")
                assert go[0] > 25 and abs(go[1]) < 6
            elif name == "jacket_on":  # one arm after the other goes back into its sleeve
                back = [t[(x - P[:, body.roles["chest"]])[:, 2].argmin()] for x in (r, l)]
                words.append(f"{name}: sleeves at {back[0]:.1f} and {back[1]:.1f} s")
                assert back[1] - back[0] > 1
            else:
                words.append(f"{name}: the hand goes up and down by {1000 * np.ptp(r[:, 1]):.0f} mm")
                assert np.ptp(r[:, 1]) < 0.02 and np.ptp(r[:, 0]) < 0.03
        print(f"      {who}: " + "; ".join(words))


def test_hands_keep_off_the_trunk():
    """what is held before the body is held at the height of the belly, and the hands stay 15 cm away from the trunk"""
    for who, body in (("Sam", SAM), ("Alex", Body(figure.load("alex")))):
        words = []
        for name in "pillow_shake coat_look clothes_fold jacket_on".split():
            m = nm.get(name) if body is SAM else nm.make(name, body, fps=30)
            R, hips = body.open(m)
            P, roles = body.places(R, hips), body.roles
            low, up = P[:, [roles["thigh_l"], roles["thigh_r"]]].mean(1), P[:, roles["neck"]]
            near, highs = [], []
            for s in "lr":
                palm = P[:, roles[f"hand_{s}"]] + R[:, roles[f"hand_{s}"]] @ body.palm(s)
                d = np.einsum("nba,nb->na", R[:, roles["chest"]], palm - low)
                if "before" in m.about:
                    a, b = m.parts["loop"]
                    on = (np.arange(len(R)) >= a) & (np.arange(len(R)) <= b)
                else:  # here one arm after the other goes back beside the body; and at 1.0 and 6.2 s the hands come from hanging, and go
                    t = np.arange(len(R)) / m.fps
                    on = (np.abs(d[:, 0]) < 0.24 * body.stands) & (d[:, 2] > 0.33 * body.stands) & (t > 1.0) & (t < 6.2)
                near.append(nm.check.from_the_trunk(body, R[on], P[on], (s,)))
                if m.about.get("touch"):  # a thing is as high as its place when it is taken, and while it is brought from there
                    on &= (np.arange(len(R)) > a + 0.25 * (b - a)) & (np.arange(len(R)) < b - 0.25 * (b - a))
                # 0 at the joints of the hips, 1 at the neck
                highs.append(((palm - low)[:, 1] / (up - low)[:, 1])[on])
            highs = np.concatenate(highs)
            words.append(f"{name}: {100 * min(near):.0f} cm, from {highs.min():.2f} to {highs.max():.2f} of the way from hips to neck")
            assert min(near) >= 0.15 and highs.min() > 0.12 and highs.max() < 0.55, (who, name, near, highs.min(), highs.max())
        print(f"      {who}: " + "; ".join(words))


def test_hands_lie_on_surfaces():
    """no hand goes into the table, the worktop or the window that it works on"""
    nm.rules.every()
    worst = []
    for name, path in nm.library().items():
        f, _, usual = nm.rules.MADE[name]
        faces = {s: a.face for s, a in f(SAM, 10, **usual).arms.items() if a.face}
        if faces:
            m = Motion.load(path)
            R, hips = SAM.open(m)
            a, b = m.parts.get("loop", (0, len(R)))
            for t in m.about["touch"]:
                if t["hand"] in faces:
                    at, out = (np.asarray(v, float) for v in faces[t["hand"]])
                    k = slice(max(a, round(t["start"] * m.fps)), min(b, round(t["end"] * m.fps)), 3)
                    SAM.part(f"palm_{t['hand']}", SAM.on(f"hand_{t['hand']}", below=True), 160)
                    deep = ((SAM.skin(f"palm_{t['hand']}", R[k], SAM.places(R[k], hips[k])) - at) @ out).min()
                    worst.append((round(1000 * float(deep), 1), name))
    print(f"      {len(worst)} hands on {len({n for _, n in worst})} surfaces; the lowest points, in mm: {sorted(worst)[:4]}")
    assert min(worst)[0] > -6, sorted(worst)[:5]


def test_hands_reach_other_places():
    """another lamp, another drawer, another body: the hand gets there too, and what it misses is said"""
    alex = Body(figure.load("alex"))
    for name, touch in (("lamp_touch", (0.0, 1.1, 0.38)), ("drawer_open", (-0.2, 0.8, 0.42))):
        for who, body in (("Sam", SAM), ("Alex", alex)):
            m = nm.get(name, body, touch=touch)
            off, said = held(body, m, name, touch=touch), m.about.get("misses", {})
            print(
                f"      {name} at {touch}, {who}: {', '.join(f'{s} {v.max():.0f} mm' for s, v in off.items())} off; inside {nm.report(m, body)['inside_mm']} mm"
            )
            for s, v in off.items():
                assert v.max() < 20 or said.get(f"hand_{s}", 0) > 0.9 * v.max() / 1000, (name, who, v.max(), said)


def test_soles_on_the_floor():
    """who stands or sits has heel and ball on the floor, also a character whose feet point down in its file, as in shoes with heels"""
    alex = Body(figure.load("alex"))
    assert all((SAM.flat[s] == np.eye(3)).all() for s in "lr") and SAM.stands == SAM.tall  # nothing changes for flat feet
    tilt = np.degrees(np.arcsin(-alex.flat["l"][1, 2]))
    print(f"      Alex's feet are tilted by {tilt:.0f} degrees; when they are flat the hips are {1000 * (alex.tall - alex.stands):.0f} mm lower")
    assert abs(tilt) > 10
    for who, body in (("Sam", SAM), ("Alex", alex)):
        words = []
        for name in ("idle_calm", "sofa_sit", "desk_type", "hands_wash"):
            m = nm.get(name) if body is SAM else nm.make(name, body, fps=30)
            R, hips = body.open(m)
            a, b = m.parts.get("loop", (0, len(R)))
            high = 1000 * np.max([body.heights(s, R[a:b], body.places(R[a:b], hips[a:b])) for s in "lr"], (0, 1))
            words.append(f"{name} {high[0]:.0f} and {high[1]:.0f}")
            assert high.max() < 6 and "sole" not in nm.faults(m, body), (who, name, high)
        print(f"      {who}, heel and ball above the floor at most, mm: {', '.join(words)}")
    found = nm.faults(nm.get("idle_calm"), alex)  # one made for flat feet
    print(f"      Sam's movement on Alex: {nm.check.words(found)}")
    assert "sole" in found


def test_face_stays_free():
    """nobody bends down to the broom until hand and stick are in the face"""
    for who, body in (("Sam", SAM), ("Alex", Body(figure.load("alex")))):
        for name in ("broom_sweep", "mop_floor"):
            m = nm.get(name) if body is SAM else nm.make(name, body, fps=30)
            R, hips = body.open(m)
            a, b = m.parts["loop"]
            P = body.places(R, hips)[a:b]
            back_ = P[:, body.roles["neck"]] - P[:, body.roles["hips"]]
            bent = np.degrees(np.arccos(back_[:, 1] / np.linalg.norm(back_, axis=1)))
            found = nm.faults(m, body, face=0.12)
            print(
                f"      {who}, {name}: the back is bent by {np.median(bent):.0f} degrees, at most {bent.max():.0f}; {nm.check.words(found) or 'good'}"
            )
            assert np.median(bent) < 25 and bent.max() < 32 and not found
        found = nm.faults(nm.make("shelf_put", body, fps=30, touch=(0, 1.28, 0.36)), body)
        print(f"      {who}, shelf_put at a near shelf: {nm.check.words(found) or 'good'}")
        assert not found
    m = nm.get("teeth_brush")
    assert m.about["face"] == ["r"] and not nm.faults(m, SAM)
    found = nm.faults(Motion(m.bones, m.turns, m.hips, m.fps, m.loop, m.name, m.parts, {k: v for k, v in m.about.items() if k != "face"}), SAM)
    print(f"      brushing the teeth, if nobody had said that the hand belongs there: {nm.check.words(found)}")
    assert set(found) == {"face"} and nm.check.worst(found) > 1


def test_good_enough():
    """before a thing that is close to the chest there is room for the arms, also with a full chest; and what is not good is said, with the reason"""
    alex = Body(figure.load("alex"))
    # at the four after them an arm began so deep in the body that the nearest way out was now to the left, now to the right, and it stayed in
    for name, touch in (
        ("drawer_open", (-0.12, 0.76, 0.43)),
        ("lamp_touch", (0.0, 1.0, 0.34)),
        ("shelf_dust", (0.0, 1.15, 0.42)),
        ("hands_wash", None),
        ("door_open", (-0.35, 1.02, 0.60)),
        ("towel_take", (0.02, 1.05, 0.48)),
        ("floor_sit", None),  # there one foot went through the other shin
    ):
        m = nm.make(name, alex, fps=30, **(dict(touch=touch) if touch else {}))
        found = nm.faults(m, alex)
        print(f"      {name} at {touch}, Alex: {nm.check.words(found) or 'good'}; inside {nm.report(m, alex)['inside_mm']} mm")
        assert not found
    m = nm.get("drawer_open")
    place = np.array(m.about["touch"][0]["at"])
    assert not nm.faults(m, SAM) and not nm.faults(m, SAM, dict(touch=place + [0.1, 0, 0.2]))  # for that, one stands elsewhere
    found = nm.faults(m, SAM, dict(touch=place + [0, 0.1, 0]))  # but nobody grows
    assert set(found) == {"hand"} and nm.check.worst(found) >= 5
    turns, k = m.turns.copy(), m.bones.index("upper_arm_r")
    turns[:, k] = quats(turn([0, 0, 1], np.radians(35)) @ matrices(turns[:, k]))
    found = nm.faults(Motion(m.bones, turns, m.hips, m.fps, m.loop, m.name, m.parts, m.about), SAM)
    print(f"      with an upper arm turned inwards by 35 degrees: {nm.check.words(found)}")
    assert {"arm", "hand"} <= set(found)


# here feet strike the floor and arms swing: (feet and shins, everything else), in g. Elsewhere nobody is in a hurry
LIVELY = dict(
    jump=(11, 10), jump_joy=(11, 10), jog=(11, 5), walk_brisk=(10, 6), walk=(8, 4), walk_cup=(7, 4), jumping_jack=(5, 5), exercise_jog=(5, 4)
)
QUIET = 4, 4


def test_no_jolts():
    """thirty moments a second, also between the pictures: no joint is thrown about, and no single picture lies beside the others"""
    m = nm.get("idle_calm")
    turns = m.turns.copy()
    turns[50, m.bones.index("upper_arm_r")] = quats(turn([1, 0, 0], np.radians(8)) @ matrices(turns[50, m.bones.index("upper_arm_r")]))[0]
    bad = nm.jolts(Motion(m.bones, turns, m.hips, m.fps, m.loop, m.name, m.parts, m.about), SAM)
    print(f"      an upper arm that is 8 degrees off in one picture: {max(bad.values()):.0f} g; without it {max(nm.jolts(m, SAM).values()):.1f} g")
    assert max(bad.values()) > max(QUIET)  # so the limits below would find it
    alex = Body(figure.load("alex"))
    most = {}
    for body, names in ((SAM, list(nm.library())), (alex, [*LIVELY, "bed_sleep", "floor_sit", "sofa_sit", "drawer_low", "mop_floor"])):
        for name in names:
            g = nm.jolts(nm.get(name), body)
            feet = max(v for k, v in g.items() if k.startswith(("shin", "foot", "toes")))
            rest = max(v for k, v in g.items() if not k.startswith(("shin", "foot", "toes")))
            a, b = LIVELY.get(name, QUIET)
            assert feet < a and rest < b, (name, "Alex" if body is alex else "Sam", list(g.items())[:4])
            kind = "strike the floor" if name in LIVELY else "all others"
            old = most.get(kind, (0, "", 0, ""))
            most[kind] = (*max(old[:2], (feet, name)), *max(old[2:], (rest, name)))
    for kind, (feet, a, rest, b) in most.items():
        print(f"      {kind}: feet and shins at most {feet:.1f} g ({a}), other joints {rest:.1f} g ({b})")


def test_upper_arm_beside_a_full_chest():
    """movements made for Sam bring the bone of Alex's upper arm into the side of the chest; what was made for Alex does not, and in the squat,
    where the elbows point outwards, not even what was made for Sam"""
    alex, rows = Body(figure.load("alex")), []
    for m in (nm.get("squat"), nm.make("squat", alex, fps=30)):
        assert "bone" not in nm.faults(m, alex)
    for name in ("walk", "jump", "sofa_sit"):
        ready, made = nm.get(name), nm.make(name, alex, fps=30)
        found = [nm.faults(m, body).get("bone", (0.0,))[0] for m, body in ((ready, SAM), (ready, alex), (made, alex))]
        rows.append(f"{name} {1000 * found[1]:.0f}")
        assert not found[0] and found[1] > 0.008 and not found[2], (name, found)
    print(f"      the ready ones on Alex, millimetres of the bone under the skin: {', '.join(rows)}. On Sam, and made for Alex: none")


def test_other_bodies():
    """both hands before the chest, on bodies that differ exactly there"""
    others = {"Alex": figure.load("alex"), "tall, heavy": figure.variant(SAM.c, 1.12, 1.04, 0.035), "plain figure": figure.figure()}
    for what, c in others.items():
        body = Body(c)
        before, after = nm.report(nm.get("clap"), body), nm.report(nm.get("clap", body), body)
        say(f"{what}: the file as it is", before)
        say(f"{what}: made for this body", after)
        assert after["slide_mm"] < 1 and after["under_floor_mm"] < 1 and after["inside_mm"] < 8


def test_seat_of_any_height():
    for high in (0.40, 0.55):
        m = nm.get("chair_sit", SAM, seat=high)
        R, h = SAM.open(m)
        P = SAM.places(R, h)
        k = m.parts["loop"][0]
        SAM.part("seat_", SAM.on("hips"), 600)
        low = float(SAM.skin("seat_", R[k : k + 1], P[k : k + 1])[..., 1].min())
        print(f"      seat {high:.2f} m: the hips end {1000 * (low - high):+.0f} mm from it; {nm.report(m, SAM)}")
        assert abs(low - high) < 0.03


# ---- wishes of a home ----
INDEX = dict(ready=dict(walk={}, bed_sleep={}, tub_step={}, face_wash={}), like=dict(shower_face="face_wash"), made=dict(alex=[], sam=[]))


def test_which_file():
    """what was made to measure comes first, also if it was made for somebody else; a ready movement is turned round where that is needed"""
    wish, later, files = dict(clip="bed_sleep", seat=[-0.44, 0.52, -0.68], head="right"), object(), {}
    name = wishes.file_name(wish)
    assert name == wishes.file_name(dict(reversed(wish.items()))) and name == "bed_sleep-c6c52659.motion.json", name
    index = {**INDEX, "made": dict(alex=[], sam=[name])}
    ready = "../NeuralMotion/motions/bed_sleep.motion.json"
    assert [p for p, _ in wishes.places(wish, index, "alex")] == [f"moves/sam/{name}", ready]
    fetch = lambda path: files.get(path, later)
    assert wishes.load(wish, index, "alex", fetch, later) is later
    files[f"moves/sam/{name}"] = None  # it cannot be had, so the ready one does
    files[ready] = m = nm.get("bed_sleep")
    turned = wishes.load(wish, index, "alex", fetch, later)
    assert turned.about["lie"] == "right" and turned.about["seat"][0] == -m.about["seat"][0]
    files[f"moves/sam/{name}"] = m
    assert wishes.load(wish, index, "alex", fetch, later) is m
    assert [p for p, _ in wishes.places(dict(clip="shower_face"), index, "alex")] == ["../NeuralMotion/motions/face_wash.motion.json"]
    assert wishes.load(dict(clip="fly"), index, "alex", fetch, later) is None
    there = nm.get("tub_step")
    back = wishes.right_way(there, dict(clip="tub_step", reverse=True))
    assert np.allclose(back.turns[0], there.turns[-1]) and np.allclose(back.hips[0], there.hips[-1] * [0, 1, 0])
    rows = wishes.choices(library_index(), [dict(clip="sofa_sit", thing="sofa", do="sit")])
    known = {r["name"]: r for r in rows}
    assert known["sofa_sit"]["thing"] == "sofa" and "chair_sit" not in known and "thing" not in known["walk"]


def test_made_for_a_home():
    """every place of a plan gets its movement, once; index.json says what is there"""
    homes = importlib.import_module("neuralmotion.homes")
    was = sys.modules.get("neuralhome")
    sys.modules["neuralhome"] = types.SimpleNamespace(needs=lambda u: [("main", u)])  # the plan of this test says it in the words of a wish
    try:
        uses = [dict(clip="switch_press", touch=[0.4, 1.1, 0.2]), dict(clip="switch_press", touch=[0.4, 1.1, 0.2]), dict(clip="fly")]
        plan, folder = dict(things=[dict(id="lamp", name="Lamp", uses=uses)]), FOLDER / "moves"
        todo = homes.jobs(plan, folder / "sam")
        assert len(todo) == 2 and homes.holes(library_index(), [plan]) == {"fly": "Lamp"}
        homes.begin(figure.example("sam"))
        (folder / "sam").mkdir(parents=True)
        good, homes.faults = homes.faults, lambda *_: dict(arm=(0.07, 0.02))
        lines = [homes.make(next(j for j in todo if j[0]["clip"] == "switch_press"))]
        assert not list((folder / "sam").glob("*.json"))  # not good enough: left out,
        assert len(homes.jobs(plan, folder / "sam")) == 1  # and not tried again; what is left is the clip that nobody has
        homes.faults = good
        for p in (folder / "sam").glob("*.why"):
            p.unlink()
        lines += [homes.make(j) for j in todo]
        index = homes.write(folder)
        # those that need no thing: made only for a body on which the ready one is not good
        free = {j[0]["clip"]: j for j in homes.anywhere(folder / "sam")}
        assert "squat" in free and "walk" in free and "sofa_sit" not in free
        assert homes.make(free["walk"]).endswith("not needed") and "walk" not in {j[0]["clip"] for j in homes.anywhere(folder / "sam")}
        homes.begin(figure.example("alex"))
        (folder / "alex").mkdir()
        walk = next(j for j in homes.anywhere(folder / "alex") if j[0]["clip"] == "walk")
        lines.append(homes.make(walk))
        assert not homes.faults(Motion.load(walk[1]), homes.body)
    finally:
        sys.modules.pop("neuralhome")
        if was:
            sys.modules["neuralhome"] = was
    print("      " + "; ".join(lines))
    assert index["made"]["sam"] == [wishes.file_name(uses[0])] and index == json.loads((folder / "index.json").read_text())
    m = Motion.load(folder / "sam" / index["made"]["sam"][0])
    assert m.about["touch"][0]["at"] == [0.4, 1.1, 0.2] and len(homes.key([figure.example("sam")])) == 20


def test_command_line():
    raw = nm.edit.cut(spoiled(nm.loops.unroll(nm.get("walk"), 3), slide=0.01), 0.2, 3.0)
    nm.convert.to_bvh(raw, SAM.c, FOLDER / "in.bvh")
    main(["clean", str(FOLDER / "in.bvh"), str(FOLDER / "out.motion.json"), "--loop"])
    new = Motion.load(FOLDER / "out.motion.json")
    main(["show", str(FOLDER / "out.motion.json"), "--save", str(FOLDER / "page.html")])
    r = nm.report(new, SAM)
    assert new.loop and r["slide_mm"] < 3 and r["under_floor_mm"] < 1 and (FOLDER / "page.html").stat().st_size > 1e5


def test_without_ardy():
    try:
        import ardy  # noqa: F401
    except ImportError:
        try:
            nm.generate("a person waves")
        except RuntimeError as problem:
            print(f"      says: {str(problem).splitlines()[0]}")
            assert "pip install" in str(problem)
        else:
            raise AssertionError("it should have said that ARDY is missing")
    else:
        print("      ARDY is installed: not tested")


def test_speed():
    m = spoiled(nm.get("turn_around"))
    t = time.perf_counter()
    nm.clean(m, SAM)
    t = time.perf_counter() - t
    print(f"      repairing {m.seconds:.1f} s of movement takes {t:.1f} s")
    assert t < 20 * m.seconds


def test_list_for_the_browser():
    """browser.json names what a page can load from here while it runs: every file of Python once, and nothing that is not there"""
    root = Path(__file__).resolve().parents[1]
    d = json.loads((root / "browser.json").read_text(encoding="utf-8"))
    for name, p in d["python"].items():
        listed = [f"{p['at']}/{f}" for f in p["files"]] + d["files"]["making"] + [f for f in d["files"]["fitting"] if f.endswith(".py")]
        there = {f"{p['at']}/{f.name}" for f in (root / p["at"]).glob("*.py")} - {f"{p['at']}/__main__.py"}
        assert there == set(listed) and len(there) == len(listed), f"{name}: {there ^ set(listed)}"
    for f in (*d.get("modules", {}).values(), *(f for v in d.get("files", {}).values() for f in v)):
        assert (root / f).is_file(), f
    assert {f.name for f in (root / "motions").glob("*.motion.json")} == {Path(f).name for f in d["files"]["motions"]}


PAGE = """
import sys
from pathlib import Path
sys.modules["scipy.ndimage"] = None  # now importing it fails, as there
sys.path.insert(0, sys.argv[1])
import json
import neuralmotion
from nce import Motion
from neuralmotion import wishes
folder = Path(sys.argv[2])
assert Path(neuralmotion.__file__).is_relative_to(sys.argv[1])
index = json.loads((folder / "index.json").read_text(encoding="utf-8"))
fetch = lambda path: Motion.load(folder / Path(path).name)
motion = wishes.load({"clip": "sofa_sit", "seat": [0, 0.42, -0.45], "head": "right"}, index, "sam", fetch)
assert motion.about["seat"][1] > 0.3 and len(wishes.choices(index, [dict(clip="sofa_sit", thing="sofa", do="sit")])) > 20
more = sorted(m for m in sys.modules if m.startswith("neuralmotion."))
assert more == ["neuralmotion.library", "neuralmotion.wishes"], more
print(len(motion.turns), "pictures loaded with", ", ".join(more))
"""


def test_as_in_a_page():
    """with the few files that a page loads, and without scipy.ndimage, a wish still finds its movement"""
    root, page = Path(__file__).resolve().parents[1], FOLDER / "page"
    for name, p in json.loads((root / "browser.json").read_text(encoding="utf-8"))["python"].items():
        (page / name).mkdir(parents=True)
        for f in p["files"]:
            (page / name / f).write_bytes((root / p["at"] / f).read_bytes())
    says = subprocess.run([sys.executable, "-c", PAGE, str(page), str(root / "motions")], capture_output=True, text=True)
    print("      " + says.stdout.strip())
    assert says.returncode == 0, says.stderr


# ---- fitting in a page ----
WISHES = (
    dict(clip="sofa_sit", seat=[0.0, 0.43, -0.64]),
    dict(clip="chair_sit", seat=[0.0, 0.52, -0.5]),
    dict(clip="desk_type", seat=[0.0, 0.46, -0.42], touch=[0.0, 0.76, 0.0]),
    dict(clip="sleep_side", seat=[-0.44, 0.52, -0.68], head="right"),
    dict(clip="lamp_touch", touch=[0.12, 1.1, 0.5]),
    dict(clip="drawer_open", touch=[-0.12, 0.7, 0.44]),
    dict(clip="coat_look", touch=[0.0, 1.55, 0.45]),
    dict(clip="tub_step", reverse=True),
)


def test_fit():
    """a ready movement for another body, another seat and another lamp is good by the same measures as one that was made for them"""
    from neuralmotion.fit import fit

    alex = Body(figure.load("alex"))
    for wish in WISHES:
        ready, t = nm.get(wish["clip"]), time.perf_counter()
        m = fit(ready, alex.c, wish)
        t = time.perf_counter() - t
        before = nm.faults(wishes.right_way(ready, wish), alex, {k: v for k, v in wish.items() if k in ("seat", "touch")})
        found = nm.faults(m, alex)
        print(f"      {wish['clip']}, {t:.1f} s: {nm.check.words(found) or 'good'}. The ready one: {nm.check.words(before) or 'good'}")
        assert not found and not m.about.get("misses"), (wish, found, m.about.get("misses"))
        assert "seat" not in wish or m.about["seat"] == wish["seat"]
        assert "touch" not in wish or np.allclose(m.about["touch"][0]["at"][1], wish["touch"][1])


def test_fit_says_what_is_wrong():
    """feet on their toes are judged by the skin they stand on: the lunge hangs a little on Alex, and fit says so itself"""
    from neuralmotion.fit import fit

    alex = Body(figure.load("alex"))
    m = fit(nm.get("exercise_lunge"), alex.c, {})
    found, said = nm.faults(m, alex), m.about.get("misses", {})
    print(f"      {nm.check.words(found) or 'good'}; fit says {said or 'nothing'}")
    assert ("sole" in found) == any(k.startswith("sole") for k in said)
    if "sole" in found:
        assert abs(max(v for k, v in said.items() if k.startswith("sole")) - found["sole"][0]) < 0.002
    assert not fit(nm.get("exercise_lunge"), SAM.c, {}).about.get("misses")


def test_fitter_never_stops_the_world():
    """in small pieces, while somebody is on the way; the second time it is there at once, also in the next page that kept the results"""
    from neuralmotion.fit import Fitter
    from neuralmotion.holds import holds

    alex, later, kept = figure.load("alex"), object(), {}
    known = nm.library()
    ready = lambda name: Motion.load(known[name]) if name in known else None
    f = Fitter(alex, ready, holds(), later, {"shower_face": "face_wash"}, kept)
    wishes = [*WISHES, dict(clip="shower_face")]
    assert all(f.load(w) is later for w in wishes) and f.load(dict(clip="fly")) is None
    rounds = 0
    while f.work(0.002):
        rounds += 1
    print(f"      {len(wishes)} wishes in {rounds} rounds, the longest piece {1000 * f.slowest:.1f} ms; a key: {next(iter(kept))}")
    assert all(isinstance(f.load(w), Motion) for w in wishes) and rounds > 100
    assert len(kept) == len(wishes) and Fitter(alex, ready, holds(), later, kept=kept).load(WISHES[0]) is f.load(WISHES[0])


FITTING = """
import sys
from pathlib import Path
sys.modules["scipy.ndimage"] = None  # now importing it fails, as there
sys.path.insert(0, sys.argv[1])
import json
import nce
from nce import Motion
from neuralmotion.fit import fit
folder = Path(sys.argv[2])
notes = json.loads((folder / "holds.json").read_text(encoding="utf-8"))
motion = fit(Motion.load(folder / "sofa_sit.motion.json"), nce.load(sys.argv[3]), dict(seat=[0, 0.5, -0.6]), notes)
assert motion.about["seat"] == [0, 0.5, -0.6] and not motion.about.get("misses"), motion.about
more = sorted(m for m in sys.modules if m.startswith("neuralmotion."))
assert more == ["neuralmotion.fit", "neuralmotion.library", "neuralmotion.plain", "neuralmotion.wishes"], more
print("fitted with", ", ".join(more))
"""


def test_fit_as_in_a_page():
    """with the files that browser.json names for it, and without scipy.ndimage"""
    root, page = Path(__file__).resolve().parents[1], FOLDER / "fitting"
    d = json.loads((root / "browser.json").read_text(encoding="utf-8"))
    (page / "neuralmotion").mkdir(parents=True)
    for f in [f"neuralmotion/{f}" for f in d["python"]["neuralmotion"]["files"]] + [f for f in d["files"]["fitting"] if f.endswith(".py")]:
        (page / f).write_bytes((root / f).read_bytes())
    says = subprocess.run([sys.executable, "-c", FITTING, str(page), str(root / "motions"), figure.example("sam")], capture_output=True, text=True)
    print("      " + says.stdout.strip())
    assert says.returncode == 0, says.stderr


def test_holds():
    """motions/holds.json says what the rules do now. If not: python -m neuralmotion index"""
    from neuralmotion import holds

    kept, now = holds.holds(), json.loads(json.dumps(holds.find()))
    assert set(kept["holds"]) == set(nm.library())
    old = [n for n, v in now["holds"].items() if v != kept["holds"][n]]
    assert not old and kept["made_for"] == now["made_for"], f"motions/holds.json is old, {old}: python -m neuralmotion index"


def test_index():
    """motions/index.json says what lies there now. If not: python -m neuralmotion index"""
    library = importlib.import_module("neuralmotion.library")
    kept = json.loads((library.folder() / "index.json").read_text(encoding="utf-8"))
    assert kept == library.index(), "motions/index.json is old: python -m neuralmotion index"
    assert set(kept["ready"]) == set(library.library())
    assert not set(kept["like"]) & set(kept["ready"]) and set(kept["like"].values()) <= set(kept["ready"])
    assert kept["ready"]["sofa_sit"]["needs"] == "seat" and kept["ready"]["lamp_touch"]["needs"] == "touch"


def test_captured():
    """captured/ holds what its index says, and the dance is as good, and as bad, as docs/capture.md says"""
    folder = Path(__file__).resolve().parents[1] / "captured"
    said = json.loads((folder / "index.json").read_text(encoding="utf-8"))
    files = {n: "sam" for n in said["ready"]} | {f"{n}.alex": "alex" for n in said["alex"]}
    assert {f.name for f in folder.glob("*.motion.json")} == {f"{n}.motion.json" for n in files}
    for file, who in files.items():
        m, about = Motion.load(folder / f"{file}.motion.json"), said["ready"][file.removesuffix(".alex")]
        assert m.about["label"] == about["label"] and m.loop == about["loop"] and round(len(m.hips) / m.fps, 1) == about["seconds"]
        assert "captured" in m.about["origin"] and "captured/LICENSE.txt" in m.about["licence"]
        r = nm.report(m, SAM if who == "sam" else Body(figure.load(who)))
        say(file, r)
        assert r["slide_mm"] < 1 and r["slide_worst_mm"] < 19 and r["under_floor_mm"] < 4 and r["inside_mm"] < (20 if who == "sam" else 1), r
        assert r["beyond_joints_deg"] < 15 and r["jolt_g"] < 12, r


if __name__ == "__main__":
    for name, run in list(globals().items()):
        if name.startswith("test_") and all(w in name for w in sys.argv[1:]):
            t = time.time()
            run()
            print(f"ok    {name} ({time.time() - t:.1f} s)", flush=True)
