"""Keeps arms and legs out of the body, for any character: its own skin says where it begins.

An arm that goes in is turned round its shoulder, just far enough, and early enough that it does not jerk. Movements made for a slim
body fit a heavier one this way."""

import numpy as np
from scipy.ndimage import maximum_filter1d
from scipy.spatial import cKDTree

from .body import SIDES, Body
from .loops import beside
from .turns import soft, turned, unit

ROOM = 0.005  # metres left between an arm and the body; clothes that are not part of the skin need more
DEEP = 0.16  # a point further behind the skin than this is not inside, it is on the other side of the body


def parts(body):
    """the pieces of skin that may meet"""
    if "core" in body.parts:
        return
    c, b = body.c, body
    arms = np.concatenate([b.on(f"upper_arm_{s}", below=True) for s in SIDES])
    legs = {s: b.on(f"thigh_{s}", below=True) for s in SIDES}
    b.part("core", np.setdiff1d(np.arange(len(c.points)), arms), 5000)
    for s in SIDES:
        i = b.on(f"upper_arm_{s}", below=True)
        middle = 0.45 * b.at(f"upper_arm_{s}")[0] + 0.55 * b.at(f"forearm_{s}")[0]  # the upper half always touches the trunk
        i = i[np.abs(c.points[i, 0]) > abs(middle)]
        b.part(f"arm_{s}", i, 420)
        b.part(f"lower_{s}", b.on(f"forearm_{s}", below=True), 700)
        i = legs[s][c.points[legs[s], 1] < 0.72 * b.at("thigh_l")[1]]
        b.part(f"leg_{s}", i, 700)


def gap(body, moving, still, R, P, on=None, blocks=48):
    """for every picture: how far the nearest point of one part is from the skin of another (below zero: inside), that point, and the way out.
    on: look only at these pictures"""
    n = len(R)
    far, at, way = np.full(n, 1.0), np.zeros((n, 3)), np.zeros((n, 3))
    look = np.arange(n) if on is None else np.flatnonzero(on)
    for a in range(0, len(look), blocks):
        k = look[a : a + blocks]
        y = body.skin(moving, R[k], P[k])
        x, looks = body.skin(still, R[k], P[k], True)
        for i, t in enumerate(k):
            low, high, z = y[i].min(0) - 0.09, y[i].max(0) + 0.09, x[i]
            near = np.flatnonzero((z[:, 1] > low[1]) & (z[:, 1] < high[1]))
            near = near[((z[near][:, ::2] > low[::2]) & (z[near][:, ::2] < high[::2])).all(1)]
            if not len(near):
                continue
            xs, ns = z[near], looks[i][near]
            d, j = cKDTree(xs).query(y[i], k=min(3, len(xs)))
            d, j = d.reshape(len(d), -1), j.reshape(len(d), -1)
            out = unit(ns[j].mean(1))
            level = ((y[i][:, None] - xs[j]) * ns[j]).sum(2).max(1)  # inside only if all three neighbours say so: at a heel or a toe one of them errs
            size = np.where((level < 0) & (d[:, 0] < DEEP), -np.minimum(np.abs(level), d[:, 0]), d[:, 0])
            m = int(size.argmin())
            far[t], at[t], way[t] = size[m], y[i][m], out[m]
    return far, at, way


def part_ways(body, R, hips, loop=False, legs=True, room=ROOM, rounds=18, tie=None):
    """the same turns, with arms (and legs) clear of the body and of each other. Pictures where nothing touches stay as they are.
    tie: (a, b, wide) of an inner loop, whose picture b is equal to a and has to remain so"""
    parts(body)
    start, P = R, body.places(R, hips)
    pairs = [(f"arm_{s}", "core", f"upper_arm_{s}", None, room) for s in SIDES]
    pairs.append(("lower_l", "lower_r", "upper_arm_l", "upper_arm_r", 0.0))
    if legs:
        pairs.append(("leg_l", "leg_r", "thigh_l", "thigh_r", 0.0))
    joints = [k for k in dict.fromkeys(j for p in pairs for j in p[2:4] if j)]
    turn = {k: np.zeros((len(R), 3)) for k in joints}
    busy = {p[:2]: None for p in pairs}
    some = np.arange(len(R)) % 3 == 0 if len(R) > 40 else np.ones(len(R), bool)  # at first every third picture is enough
    best, least = None, np.inf  # caught between two parts an arm may go to and fro: then the best try counts, not the last one
    for turn_ in range(rounds):
        some |= turn_ >= rounds - 6
        worst, deep = 0.0, 0.0
        R = start.copy()
        for k in joints:
            if turn[k].any():
                body.turn(R, body.roles[k], turned(turn[k]))
        P = body.places(R, hips)
        for moving, still, first, second, space in pairs:
            on = busy[moving, still]
            if on is not None and not on.any():
                continue
            far, at, way = gap(body, moving, still, R, P, some if on is None else on & some)
            busy[moving, still] = maximum_filter1d((far < space + 0.04).astype(int), 13, mode="wrap" if loop else "nearest") > 0
            need = np.clip(space + 0.001 - far, 0, 0.06)
            worst, deep = max(worst, float(need.max())), deep + float((need**2).sum())
            if not need.any():
                continue
            for joint, sign in ((first, 1.0), (second, -1.0)) if second else ((first, 1.0),):
                arm = at - P[:, body.roles[joint]]
                axis = np.cross(arm, way * sign)
                by = axis * (need / (2 if second else 1) / np.maximum((axis * axis).sum(1), 0.012))[:, None]
                turn[joint] += eased(by, loop) * (1.0 if turn_ < 6 else 0.7)
                if tie:
                    i, f = beside(len(R), *tie)
                    turn[joint][i] += (turn[joint][tie[0]] - turn[joint][tie[1]]) * f[:, None]
        if some.all() and deep < least:
            best, least = R, deep
        if worst < 0.0015:
            if some.all():
                break
            some[:] = True
    return best if best is not None else R, hips


def eased(by, loop, wide=2.5):
    """a push that begins before it is needed and ends after it, but is never weaker where it counts"""
    size = np.linalg.norm(by, axis=1)
    most = maximum_filter1d(size, 5, mode="wrap" if loop else "nearest")
    way = soft(by, wide, loop)
    push = unit(way) * np.maximum(soft(most, wide, loop), 0)[:, None] * (np.linalg.norm(way, axis=1) > 1e-9)[:, None]
    return soft(push, 1.5, loop)  # its direction may turn round from one picture to the next


def apart(motion, character, legs=True, room=ROOM):
    """a movement with limbs that stay out of the body of this character"""
    body = character if isinstance(character, Body) else Body(character)
    R, hips = body.open(motion)
    return body.close(motion, *part_ways(body, R, hips, motion.loop, legs, room))


def depth(motion, character):
    """how deep, in metres, arms go into the body and into each other, and one leg into the other, for every picture"""
    body = character if isinstance(character, Body) else Body(character)
    parts(body)
    R, hips = body.open(motion)
    P = body.places(R, hips)
    pairs = [("arm_l", "core"), ("arm_r", "core"), ("lower_l", "lower_r"), ("leg_l", "leg_r")]
    return {f"{a} in {b}": np.maximum(-gap(body, a, b, R, P)[0], 0) for a, b in pairs}
