"""Cutting, joining, mirroring and blending movements. Everything here gives a new movement and leaves the old one alone."""

import numpy as np
from nce import Motion
from nce.motion import toward

from .turns import back, matrices, quats, ramp, resample, soft, steady, turned, vectors, yaw

SOFT = 9.0  # how fast what is left of the last movement fades: gone after about half a second


def again(motion, turns, hips, **new):
    kept = dict(fps=motion.fps, loop=motion.loop, name=motion.name, parts=dict(motion.parts), about=dict(motion.about))
    kept.update(new)
    return Motion(motion.bones, turns, hips, **kept)


def without(about, *names):
    """notes that no longer hold after a change"""
    return {k: v for k, v in about.items() if k not in names}


def cut(motion, start=0.0, end=None):
    """from `start` to `end` seconds"""
    n, fps = len(motion.hips), motion.fps
    a, b = int(round(start * fps)), n if end is None else min(int(round(end * fps)) + 1, n)
    if b - a < 2:
        raise ValueError(f"nothing is left between {start} and {end} s of a movement of {motion.seconds:.2f} s")
    about = without(motion.about, "feet", "touch", *(("travel",) if motion.loop else ()))
    return again(motion, motion.turns[a:b], motion.hips[a:b], loop=False, parts={}, about=about)


def mirror(motion):
    """left and right changed over"""
    other = lambda r: r[:-1] + {"l": "r", "r": "l"}[r[-1]] if r[-2:] in ("_l", "_r") else r
    about = dict(motion.about)
    if "feet" in about:
        about["feet"] = {{"l": "r", "r": "l"}[s]: v for s, v in about["feet"].items()}
    if "touch" in about:
        flip = lambda t: {k: [-t[k][0], *t[k][1:]] for k in ("at", "palm") if k in t}
        about["touch"] = [dict(t, hand={"l": "r", "r": "l"}[t["hand"]], **flip(t)) for t in about["touch"]]
    if "travel" in about:
        about["travel"] = [-about["travel"][0], about["travel"][1]]
    if "seat" in about:
        about["seat"] = [-about["seat"][0], *about["seat"][1:]]
    if "lie" in about:
        about["lie"] = {"left": "right", "right": "left"}[about["lie"]]
    if "misses" in about:
        about["misses"] = {other(k): v for k, v in about["misses"].items()}
    m = again(motion, motion.turns * [1, -1, -1, 1], motion.hips * [-1, 1, 1], about=about)
    m.bones = [other(r) for r in motion.bones]
    return m


def speed(motion, times):
    """faster (more than 1) or slower. A list of numbers goes evenly over the movement: [1, 2, 1] is quick in the middle"""
    n, times = len(motion.hips), np.atleast_1d(np.asarray(times, float))
    if (times <= 0).any():
        raise ValueError("the speed must be more than 0")
    steps = n if motion.loop else n - 1
    v = np.interp((np.arange(steps) + 0.5) / steps, np.linspace(0, 1, len(times)), times)
    when = np.r_[0, np.cumsum(1 / v)]  # when each of the old pictures is shown, in pictures
    long = max(int(round(when[-1])), 2)
    at = np.interp(np.linspace(0, when[-1], long + 1), when, np.arange(steps + 1))
    at = at[:-1] if motion.loop else at
    new = lambda k: int(round(np.interp(k, np.arange(steps + 1), when) * long / when[-1]))
    parts = {k: [new(a), new(b)] for k, (a, b) in motion.parts.items()}
    about = dict(motion.about)
    if "feet" in about:
        wrap = lambda k: new(k % n) + (k // n) * long if motion.loop else new(min(k, steps))
        about["feet"] = {s: [[wrap(a), wrap(b), *how] for a, b, *how in v] for s, v in about["feet"].items()}
    if "touch" in about:
        about["touch"] = [dict(t, **{k: new(t[k] * motion.fps) / motion.fps for k in ("start", "end") if k in t}) for t in about["touch"]]
    q = motion.turns
    q = np.concatenate((q, np.where((q[:1] * q[-1:]).sum(-1, keepdims=True) < 0, -q[:1], q[:1]))) if motion.loop else q
    h = np.concatenate((motion.hips, motion.hips[:1])) if motion.loop else motion.hips
    return again(motion, resample(q, at), resample(h, at), parts=parts, about=about)


def place(motion, x=0.0, z=0.0, angle=0.0):
    """the movement at another spot (in the measure of the hips), looking another way (radians, to the left)"""
    T = yaw(angle)
    about = dict(motion.about)
    if "travel" in about:
        g = T @ [about["travel"][0], 0, about["travel"][1]]
        about["travel"] = [float(g[0]), float(g[2])]
    return again(motion, quats(T @ matrices(motion.turns)), motion.hips @ T.T + [x, 0, z], about=without(about, "touch", "seat"))


def common(a, b):
    """both with the same bones: a bone that one of them does not name goes along with the one above it"""
    from nce.roles import ALL

    up = dict(spine="hips", chest="spine", neck="chest", head="neck", eye="head", collar="chest", upper_arm="collar", forearm="upper_arm")
    up |= dict(hand="forearm", thigh="hips", shin="thigh", foot="shin", toes="foot")

    def above(r):
        s = r[-2:] if r[-2:] in ("_l", "_r") else ""
        k = r[: len(r) - len(s)]
        if k[-2:-1] == "_" and k[-1].isdigit():
            return f"{k[:-1]}{int(k[-1]) - 1}{s}" if k[-1] != "1" else f"hand{s}"
        u = up[k]
        return u + s if u + s in ALL else u

    names = [r for r in ALL if r in a.bones or r in b.bones]
    out = []
    for m in (a, b):
        q = {r: m.turns[:, k] for k, r in enumerate(m.bones)}
        for r in ALL:
            if r not in q:
                q[r] = q[above(r)] if r != "hips" else np.tile([0, 0, 0, 1.0], (len(m.hips), 1))
        out.append(Motion(names, np.stack([q[r] for r in names], 1), m.hips, m.fps, m.loop, m.name, m.parts, m.about))
    return out


def same_speed(motion, fps):
    """the same movement with another number of pictures a second"""
    if fps == motion.fps:
        return motion
    n = len(motion.hips)
    long = int(round(n / motion.fps * fps)) if motion.loop else int(round((n - 1) / motion.fps * fps)) + 1
    at = np.arange(long) * (n / long if motion.loop else (n - 1) / max(long - 1, 1))
    q = motion.turns
    if motion.loop:
        q = np.concatenate((q, np.where((q[:1] * q[-1:]).sum(-1, keepdims=True) < 0, -q[:1], q[:1])))
    h = np.concatenate((motion.hips, motion.hips[:1])) if motion.loop else motion.hips
    k = fps / motion.fps
    parts = {p: [int(round(x * k)) for x in v] for p, v in motion.parts.items()}
    about = dict(motion.about)
    if "feet" in about:
        about["feet"] = {s: [[int(round(a * k)), int(round(b * k)), *how] for a, b, *how in v] for s, v in about["feet"].items()}
    return again(motion, resample(q, at), resample(h, at), fps=fps, parts=parts, about=about)


def blend(a, b, much=0.5):
    """between two movements that go on at the same time. much: 0 is a, 1 is b; or one number for every picture. Loops of different length
    are brought to the same length first"""
    b = same_speed(b, a.fps)
    if len(a.hips) != len(b.hips):
        b = speed(b, len(b.hips) / len(a.hips)) if a.loop == b.loop else b
    a, b = common(a, b)
    n = min(len(a.hips), len(b.hips))
    w = np.broadcast_to(np.asarray(much, float), (n,))
    about = without(a.about, "feet", "touch")
    if "travel" in a.about or "travel" in b.about:
        u, v = (np.array(m.about.get("travel", (0, 0)), float) for m in (a, b))
        about["travel"] = (u + (v - u) * w.mean()).tolist()
    q = toward(a.turns[:n], b.turns[:n], w[:, None, None])
    return again(a, q, a.hips[:n] * (1 - w[:, None]) + b.hips[:n] * w[:, None], parts=a.parts if n == len(a.hips) else {}, about=about)


def facing(motion, k):
    """which way the hips look in a picture"""
    M = matrices(motion.turns[k, motion.bones.index("hips")]) if "hips" in motion.bones else np.eye(3)
    return float(np.arctan2(M[0, 2], M[2, 2]))


def join(a, b, stay=False):
    """one after the other. The second begins where the first one ends, and what differs between the two poses fades like a spring that
    comes to rest: no jump, no stop, no picture lost. stay: the second one is not brought to the place of the first"""
    from .loops import unroll

    a, b = (unroll(m, 1) if m.loop else m for m in (a, b))
    b = same_speed(b, a.fps)
    a, b = common(a, b)
    if not stay:
        turn = facing(a, -1) - facing(b, 0)
        b = place(b, angle=turn)
        off = a.hips[-1] - b.hips[0]
        b = again(b, b.turns, b.hips + off * [1, 0, 1])
    M, h, fps = matrices(b.turns), b.hips, a.fps
    A = matrices(a.turns[-2:])
    t = np.arange(len(h))[:, None, None] / fps
    # what is left of the first movement, in place and in speed
    x = vectors(A[1] @ back(M[0]))
    v = (vectors(A[1] @ back(A[0])) - vectors(M[1] @ back(M[0]))) * fps
    e = np.exp(-SOFT * t)
    M = turned((x + (v + SOFT * x) * t) * e) @ M
    x, v = a.hips[-1] - h[0], (a.hips[-1] - a.hips[-2] - h[1] + h[0]) * fps
    h = h + ((x + (v + SOFT * x) * t[:, 0]) * e[:, 0])
    q = steady(np.concatenate((a.turns[:-1], quats(M))))
    about = {k: v for k, v in a.about.items() if k in ("licence", "author", "origin") and b.about.get(k) == v}
    return Motion(a.bones, q, np.concatenate((a.hips[:-1], h)), fps, False, f"{a.name} + {b.name}", {}, about)


def vary(motion, seed=0, much=1.0):
    """the same movement as another person, or the same one another time, would do it: a little larger or smaller, quicker or slower, never
    exactly even. Loops stay loops. The feet need `clean` afterwards"""
    rng = np.random.default_rng(seed)
    m = speed(motion, 1 + much * rng.uniform(-0.08, 0.08))
    M, n = matrices(m.turns), len(m.hips)
    names = m.bones
    size = 1 + much * rng.uniform(-0.12, 0.12)
    t = np.arange(n) / n
    drift = lambda k: sum(rng.normal(size=k) / (i + 1) * np.sin(2 * np.pi * (i * t[:, None] + rng.uniform(size=k))) for i in (1, 2, 3))
    legs = ("thigh", "shin", "foot", "toes", "hips")
    mean = quats(M.mean(0))
    base = matrices(mean)
    away = vectors(M @ back(base))
    for k, r in enumerate(names):
        own = 1.0 if r.startswith(legs) else size
        M[:, k] = turned(away[:, k] * own + (0 if r.startswith(legs) else 0.02 * much) * drift(3)) @ base[k]
    hips = m.hips + soft(drift(3), 2, m.loop) * [0.004, 0.0, 0.004] * much if m.loop else m.hips
    return again(m, quats(M), hips, about=dict(m.about, variation=int(seed)))


def within(base, act, name=None):
    """what somebody does while sitting or lying, between the way in and the way out of another movement.
    base has parts; act is a loop that begins and ends in the same pose, or nearly"""
    a, b = base.parts["loop"]
    act = same_speed(act, base.fps)
    base, act = common(base, act)
    n = len(act.hips)
    M, h = matrices(act.turns), act.hips.copy()
    # the first and the last picture of the loop meet the way in and the way out; the difference fades on their side
    w = int(0.5 * base.fps)
    B, g = matrices(base.turns), base.hips.copy()
    d, e = vectors(M[0] @ back(B[a])), h[0] - g[a]
    i = np.arange(max(a - w, 0), a)
    f = ramp((i - a + w) / w)
    B[i], g[i] = turned(d[None] * f[:, None, None]) @ B[i], g[i] + e * f[:, None]
    d, e = vectors(M[0] @ back(B[b])), h[0] - g[b]
    i = np.arange(b, min(b + w, len(g)))
    f = 1 - ramp((i - b) / w)
    B[i], g[i] = turned(d[None] * f[:, None, None]) @ B[i], g[i] + e * f[:, None]
    q, hips = quats(np.concatenate((B[:a], M, B[b:]))), np.concatenate((g[:a], h, g[b:]))
    about = dict(without(base.about, "feet", "touch"), **without(act.about, "feet", "touch"))
    parts = {"in": [0, a], "loop": [a, a + n], "out": [a + n, a + n + len(g) - 1 - b]}
    return Motion(base.bones, q, hips, base.fps, False, name or act.name, parts, about)
