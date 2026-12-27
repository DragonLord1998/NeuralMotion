"""Loops without a seam: finds the stretch of a movement that ends most like it began, and closes what is left of the difference.

A loop that walks stays on the spot. How far it would go in one round stands in its notes, about["travel"]: to the left and ahead, in
the measure of the hips (1 = as high as the hips are)."""

import numpy as np
from nce import Motion

from .turns import back, matrices, quats, ramp, turned, vectors


def alike(motion):
    """numbers of every picture that must be the same at both ends of a loop: the pose, and how it goes on"""
    M = matrices(motion.turns)
    big = [k for k, b in enumerate(motion.bones) if not any(b.startswith(f) for f in ("thumb", "index", "middle", "ring", "little", "eye"))]
    pose = M[:, big][..., :, (0, 1)].reshape(len(M), -1)
    v = np.gradient(pose, axis=0) * motion.fps
    h = np.gradient(motion.hips, axis=0) * motion.fps
    return pose, v * 0.12, np.concatenate((motion.hips[:, 1:2] * 6, h * 0.6), 1)


def find(motion, least=0.8, most=None, start=None, end=None):
    """(from, to): the pictures between which it can go round. In seconds: at least and at most so long, not before `start`, not after `end`"""
    n, fps = len(motion.hips), motion.fps
    a, b = int((start or 0) * fps), min(int(end * fps) if end else n - 1, n - 1)
    least = max(int(least * fps), 4)
    most = min(int(most * fps), b - a) if most else b - a
    if b - a <= least:
        raise ValueError(f"{motion.name or 'this movement'} is too short for a loop of {least / fps:.1f} s")
    x = np.concatenate(alike(motion), 1)
    x2 = (x * x).sum(1)
    cost = np.maximum(x2[:, None] + x2[None] - 2 * x @ x.T, 0)
    i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    ok = (i >= a) & (j <= b) & (j - i >= least) & (j - i <= most)
    # of loops that are about equally good the longer one is nicer
    cost = np.where(ok, cost * (1 + 0.3 * np.exp(-(j - i) / fps)), np.inf)
    i, j = np.unravel_index(int(np.argmin(cost)), cost.shape)
    return int(i), int(j)


def close(motion, a, b):
    """pictures a to b as a loop: what still differs between the ends, in place and in speed, is spread over the whole round"""
    n, bones = b - a, motion.bones
    M, hips = matrices(motion.turns[a : b + 1]), motion.hips[a : b + 1].copy()
    walks = (hips[-1] - hips[0]) * [1, 0, 1]
    travel = walks if np.linalg.norm(walks) > 0.12 else np.zeros(3)
    t = np.arange(n + 1) / n
    hips = hips - travel * t[:, None]
    speed = lambda x, i: x[i + 1] - x[i]
    # f takes away the difference in place and leaves the speed at the ends alone, `bump` the other way round
    f = ramp(t) - 0.5
    d, v = hips[0] - hips[-1], speed(hips, 0) - speed(hips, n - 1)
    hips = hips + d * f[:, None] + v * bump(t, n)[:, None]
    turn = vectors(M[0] @ back(M[-1]))
    M = turned(turn[None] * f[:, None, None]) @ M
    v = vectors(M[1] @ back(M[0])) - vectors(M[-1] @ back(M[-2]))
    M = turned(v[None] * bump(t, n)[:, None, None]) @ M
    about = {k: x for k, x in motion.about.items() if k not in ("feet", "travel")}
    if travel.any():
        about["travel"] = [float(travel[0]), float(travel[2])]
    return Motion(bones, quats(M[:n]), hips[:n], motion.fps, True, motion.name, {}, about)


def meet(motion, wide=0.6):
    """the pictures round the end of the inner loop are bent a little, so that it ends exactly as it began. For movements that are nearly so"""
    if "loop" not in motion.parts:
        return motion
    M, hips = matrices(motion.turns), motion.hips.copy()
    M, hips = tied(M, hips, *motion.parts["loop"], wide * motion.fps)
    return Motion(motion.bones, quats(M), hips, motion.fps, False, motion.name, motion.parts, motion.about)


def tied(M, hips, a, b, wide):
    """turns and hips with the picture b made equal to the picture a, and its neighbours bent less and less"""
    M, hips = M.copy(), hips.copy()
    off, shift = vectors(M[a] @ back(M[b])), hips[a] - hips[b]
    i, f = beside(len(M), a, b, wide)
    M[i] = turned(off[None] * f[:, None, None]) @ M[i]
    hips[i] += shift * f[:, None]
    return M, hips


def beside(n, a, b, wide):
    """the pictures round b, without a, and how much each one follows it"""
    w = max(2, int(wide))
    i = np.arange(max(b - w, a + 1), min(b + w, n - 1))
    return i, ramp(1 - np.abs(i - b) / w)


def bump(t, n):
    """nothing at both ends, but going down at the first and up at the last one: closes a difference in speed of 1 a picture"""
    a, b = np.clip(1 - t / 0.25, 0, 1), np.clip(1 - (1 - t) / 0.25, 0, 1)
    x = -(1 - a) * a * a - (1 - b) * b * b
    return x / ((x[-1] - x[-2]) - (x[1] - x[0]))


def loop(motion, least=0.8, most=None, start=None, end=None):
    return close(motion, *find(motion, least, most, start, end))


def seam(motion):
    """how much more jolt there is at the seam than in the rest of the loop: up to about 1 nobody sees it"""
    M = matrices(motion.turns)
    n = len(M)
    k = np.arange(-2, n + 2)
    R, h = M[k % n], motion.hips[k % n]
    v = vectors(back(R[:-1]) @ R[1:])
    v = np.einsum("nbij,nbj->nbi", R[:-1], v)
    jolt = np.linalg.norm(np.diff(v, axis=0), axis=-1).max(1) + 4 * np.linalg.norm(np.diff(h, 2, axis=0), axis=-1)
    at = np.concatenate((jolt[:2], jolt[-2:]))  # the pictures round the seam, from both sides
    return float(at.max() / max(np.percentile(jolt[2:-2], 95), 1e-4))


def with_parts(motion, coming, going):
    """marks a movement as one with a beginning, a loop in the middle and an end. coming, going: seconds at which the loop begins and
    ends. The loop is closed, the beginning and the end stay as they are"""
    n, fps = len(motion.hips), motion.fps
    a, b = int(round(coming * fps)), int(round(going * fps))
    if not 0 < a < b < n - 1:
        raise ValueError(f"the loop must lie inside the movement of {motion.seconds:.1f} s")
    ring = close(motion, a, b)
    q, h = motion.turns.copy(), motion.hips.copy()
    q[a:b], h[a:b] = ring.turns, ring.hips
    # the first and the last picture of the closed loop have moved a little: beginning and end go along and come back
    w = max(1, int(0.4 * fps))
    M, old = matrices(q), matrices(motion.turns)
    first, shift = vectors(M[a] @ back(old[a])), h[a] - motion.hips[a]
    last, away = vectors(M[a] @ back(old[b])), h[a] - motion.hips[b]
    i = np.arange(max(a - w, 0), a)
    f = ramp((i - (a - w)) / w)
    M[i], h[i] = turned(first[None] * f[:, None, None]) @ old[i], motion.hips[i] + shift * f[:, None]
    i = np.arange(b, min(b + w, n))
    f = 1 - ramp((i - b) / w)
    M[i], h[i] = turned(last[None] * f[:, None, None]) @ old[i], motion.hips[i] + away * f[:, None]
    return Motion(motion.bones, quats(M), h, fps, False, motion.name, {"in": [0, a], "loop": [a, b], "out": [b, n - 1]}, dict(motion.about))


def unroll(motion, rounds=2):
    """a movement with parts, or a loop, as one plain movement: the beginning, so many rounds, the end"""
    go = np.asarray([*motion.about.get("travel", (0, 0))], float)
    n = len(motion.hips)
    if motion.loop:
        k, turn = np.tile(np.arange(n), rounds), np.repeat(np.arange(rounds), n)
        k, turn = np.r_[k, 0], np.r_[turn, rounds]
    else:
        a, b = motion.parts["loop"]
        k = np.r_[np.arange(a), np.tile(np.arange(a, b), rounds), np.arange(b, n)]
        turn = np.zeros(len(k))
    hips = motion.hips[k] + turn[:, None] * [go[0], 0, go[1]]
    if motion.loop:
        hips = hips + (k / n)[:, None] * [go[0], 0, go[1]]
    about = {k: x for k, x in motion.about.items() if k not in ("feet", "travel")}
    return Motion(motion.bones, motion.turns[k], hips, motion.fps, False, motion.name, {}, about)
