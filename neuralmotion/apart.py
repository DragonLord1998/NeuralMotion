"""Keeps arms and legs out of the body, for any character: its own skin says where it begins.

An arm that goes in is turned round its shoulder, just far enough, and early enough that it does not jerk. Movements made for a slim
body fit a heavier one this way. A hand that has something to do stays there: then its elbow goes aside, or the trunk."""

import numpy as np
from scipy.ndimage import maximum_filter1d
from scipy.spatial import cKDTree

from . import limbs, limits
from .body import SIDES, Body
from .loops import beside
from .turns import back, between, soft, turned, unit

ROOM = 0.005  # metres left between an arm and the body; clothes that are not part of the skin need more
NEAR = 0.015  # metres a hand that has something to do may give way
DEEP = 0.10  # a point further behind the skin than this is not inside, it is on the other side of the body, or beside the shoulder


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
        # most of the skin is never near: a few pictures show which points can be, with room for what moves in between
        f = np.unique(np.linspace(0, len(k) - 1, 1 + len(k) // 6).astype(int))
        x = body.skin(still, R[k[f]], P[k[f]])
        could = np.flatnonzero(((x > y[f].min(1)[:, None] - 0.15) & (x < y[f].max(1)[:, None] + 0.15)).all(2).any(0))
        if not len(could):
            continue
        x, looks = body.skin(still, R[k], P[k], True, could)
        for i, t in enumerate(k):
            z = x[i]
            near = np.flatnonzero(((z > y[i].min(0) - 0.09) & (z < y[i].max(0) + 0.09)).all(1))
            if not len(near):
                continue
            xs, ns = z[near], looks[i][near]
            d, j = cKDTree(xs, 24, balanced_tree=False, compact_nodes=False).query(y[i], k=min(3, len(xs)))
            d, j = d.reshape(len(d), -1), j.reshape(len(d), -1)
            out = unit(ns[j].mean(1))
            level = ((y[i][:, None] - xs[j]) * ns[j]).sum(2).max(1)  # inside only if all three neighbours say so: at a heel or a toe one of them errs
            size = np.where((level < 0) & (d[:, 0] < DEEP), -np.minimum(np.abs(level), d[:, 0]), d[:, 0])
            m = int(size.argmin())
            far[t], at[t], way[t] = size[m], y[i][m], out[m]
    return far, at, way


def part_ways(body, R, hips, loop=False, legs=True, room=ROOM, rounds=26, tie=None, keep=None):
    """the same turns, with arms (and legs) clear of the body and of each other. Pictures where nothing touches stay as they are.
    tie: (a, b, wide) of an inner loop, whose picture b is equal to a and has to remain so
    keep: {"l": n numbers, 0 to 1} how much a hand has to stay where it is. Then the elbow gives way, and if that is not enough, the trunk"""
    turns, left = ways(body, R, hips, loop, legs, room, rounds, tie, keep)
    bad = trouble(body, turns, left)
    if bad > 1:  # deep in the middle of the body the nearest way out is now here, now there. To the side of the arm it is always out
        others, left = ways(body, R, hips, loop, legs, room, rounds, tie, keep, True)
        turns = others if trouble(body, others, left) < bad else turns
    return turns, hips


def trouble(body, R, left):
    """more than 1: an arm is still deep in the body, or it got out by a way that no shoulder goes"""
    beyond = 0.0
    for role, j, up in limits.joints(body):
        if role.startswith("upper_arm"):
            axis, low, high = limits.table(role)
            a = limits.apart(back(R[:, up]) @ R[:, j], axis)
            beyond = max(beyond, float(np.maximum(low - a, a - high).max()))
    return max(left / 0.018, beyond / np.radians(12))


def ways(body, R, hips, loop, legs, room, rounds, tie, keep, aside_only=False):
    """one try of part_ways: the turns, and how deep something still goes in. aside_only: no arm goes out of the body towards its other side"""
    parts(body)
    start, P = R, body.places(R, hips)
    keep = {s: w for s, w in (keep or {}).items() if np.any(w)}
    pairs = [(f"arm_{s}", "core", f"upper_arm_{s}", None, room) for s in SIDES]
    pairs.append(("lower_l", "lower_r", "upper_arm_l", "upper_arm_r", 0.0))
    if legs:
        pairs.append(("leg_l", "leg_r", "thigh_l", "thigh_r", 0.0))
    joints = [k for k in dict.fromkeys(j for p in pairs for j in p[2:4] if j)]
    turn = {k: np.zeros((len(R), 3)) for k in (*joints, "trunk")}
    elbow = {s: np.zeros(len(R)) for s in keep}  # by how much it goes round the line from the shoulder to the hand
    palms = {s: P[:, body.roles[f"hand_{s}"]] + R[:, body.roles[f"hand_{s}"]] @ body.palm(s) for s in keep}
    aside = {s: np.zeros((len(R), 3)) for s in keep}  # and what the hand itself gives way
    busy = {p[:2]: None for p in pairs}
    some = np.arange(len(R)) % 3 == 0 if len(R) > 40 else np.ones(len(R), bool)  # at first every third picture is enough
    last, idle = rounds, 0  # rounds in a row that brought next to nothing
    best, least, left, before = (
        None,
        np.inf,
        0.0,
        np.inf,
    )  # caught between two parts an arm may go to and fro: then the best try counts, not the last one
    rounds += 8 * bool(keep)

    def tied(x):
        if tie:
            i, f = beside(len(R), *tie)
            x[i] += (x[tie[0]] - x[tie[1]]) * (f if x.ndim == 1 else f[:, None])

    for turn_ in range(rounds):
        if turn_ >= last - 6 and not some.all():
            some[:], before, idle = True, np.inf, 0  # with more pictures there is more to do
        if turn_ >= last:
            break
        worst, deep = 0.0, 0.0
        R = limbs.leaning(body, start, turn["trunk"]) if turn["trunk"].any() else start.copy()
        for k in joints:
            if turn[k].any():
                body.turn(R, body.roles[k], turned(turn[k]))
        for s, w in keep.items():
            if any(x.any() for x in (elbow[s], aside[s], turn["trunk"], turn[f"upper_arm_{s}"])):
                far = put_back(body, R, hips, s, start, palms[s] + aside[s], w, elbow[s])
                elbow[s] *= 1 - 0.3 * np.clip(soft(far, 1.5, loop) / 0.15 - 0.5, 0, 1)  # no further than a shoulder goes
        P = body.places(R, hips)
        for moving, still, first, second, space in pairs:
            on = busy[moving, still]
            if on is not None and not on.any():
                continue
            far, at, way = gap(body, moving, still, R, P, some if on is None else on & some)
            if aside_only and still == "core":
                out = R[:, body.roles["chest"], :, 0] * (1.0 if moving[-1] == "l" else -1.0)
                much = np.clip(-far / 0.03 - 0.3, 0, 1)
                way = unit(way + out * (much * (0.5 + np.maximum(-(way * out).sum(1), 0)))[:, None])
            busy[moving, still] = maximum_filter1d((far < space + 0.04).astype(int), 13, mode="wrap" if loop else "nearest") > 0
            need = np.clip(space + 0.001 - far, 0, 0.06)
            worst, deep = max(worst, float(need.max())), deep + float((need**2).sum())
            if not need.any():
                continue
            for joint, sign in ((first, 1.0), (second, -1.0)) if second else ((first, 1.0),):
                S, s, much = P[:, body.roles[joint]], joint[-1], need / (2 if second else 1)
                held = keep.get(s, 0 * need) if joint.startswith("upper_arm") else 0 * need
                axis = np.cross(at - S, way * sign)
                by = axis * (much * (1 - held) / np.maximum((axis * axis).sum(1), 0.012))[:, None]
                turn[joint] += eased(by, loop) * (1.0 if turn_ < 6 else 0.7)
                tied(turn[joint])
                if not held.any():
                    continue
                line = unit(P[:, body.roles[f"hand_{s}"]] - S)
                moves = (np.cross(line, at - S) * way * sign).sum(1)  # what a turn of the elbow does for this point
                by = np.clip(much * held * moves / (moves * moves + 0.03**2), -0.3, 0.3)
                elbow[s] = soft(np.clip(elbow[s] + eased(by[:, None], loop)[:, 0], -1.7, 1.7), 0.8, loop)
                tied(elbow[s])
                if turn_ >= 5 or second:  # the elbow alone does not do it
                    aside[s] = aside[s] + eased(way * (sign * 0.7 * much * held)[:, None], loop)
                    aside[s] *= np.minimum(1, NEAR / np.maximum(np.linalg.norm(aside[s], axis=1), 1e-9))[:, None]
                    tied(aside[s])
                if turn_ >= 7 and still == "core":
                    axis = np.cross(at - P[:, body.roles["spine"]], -way)
                    by = axis * (0.5 * much * held / np.maximum((axis * axis).sum(1), 0.04))[:, None]
                    turn["trunk"] += eased(by, loop)
                    turn["trunk"] *= np.minimum(1, 0.35 / np.maximum(np.linalg.norm(turn["trunk"], axis=1), 1e-9))[:, None]
                    tied(turn["trunk"])
        if some.all() and deep < least:
            best, least, left = R, deep, worst
        idle = idle + 1 if deep > 0.97 * before else 0
        before = min(before, deep)
        if worst < 0.0015 or (turn_ >= 12 and idle >= 3):
            if some.all():
                break
            some[:], before, idle, last = True, np.inf, 0, min(last, turn_ + 7)
    return (best, left) if best is not None else (R, worst)


def put_back(body, R, hips, s, start, was, much, elbow):
    """the palm comes back to where it was, with the elbow turned round the line to the shoulder. Gives by how much the upper arm is then
    beyond its range"""
    P = body.places(R, hips)
    a, h = body.roles[f"upper_arm_{s}"], body.roles[f"hand_{s}"]
    pole = limbs.side(body, R, P, limbs.limb(f"hand_{s}"))
    palm = P[:, h] + R[:, h] @ body.palm(s)
    palm = palm + (was - palm) * much[:, None]
    hand = between(R[:, h], start[:, h], much)
    line = unit(palm - hand @ body.palm(s) - P[:, a])
    limbs.set_arm(body, R, P, s, palm, hand, np.einsum("nab,nb->na", turned(line * elbow[:, None]), pole))
    axis, low, high = limits.table(f"upper_arm_{s}")
    own = limits.apart(back(R[:, body.above(body.parent[a], set(body.roles.values()))]) @ R[:, a], axis)
    return np.maximum(np.maximum(low - own, own - high), 0).max(1)


def eased(by, loop, wide=4.0):
    """a push that begins before it is needed and ends after it, but is never weaker where it counts"""
    size = np.linalg.norm(by, axis=1)
    most = maximum_filter1d(size, 9, mode="wrap" if loop else "nearest")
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
    pairs = [("arm_l", "core"), ("arm_r", "core"), ("lower_l", "lower_r"), ("leg_l", "leg_r")]
    return {f"{a} in {b}": depths(body, *body.open(motion), a, b) for a, b in pairs}


def depths(body, R, hips, moving, still):
    parts(body)
    return np.maximum(-gap(body, moving, still, R, body.places(R, hips))[0], 0)
