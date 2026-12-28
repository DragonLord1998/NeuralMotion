"""Blankets, pillows and clothes, for somebody who stands: with both hands, and something soft between them."""

import numpy as np

from .body import SIDES, WAY
from .rules import rule, stands
from .seats import hold, once
from .things import cycle, lasting, looks_at, low
from .turns import ramp, unit


@rule("bed_fold", "Fold the blanket back", touch=(0, 0.58, 0.60))
def fold_back(body, fps, touch, seconds=4.2, at=0.85, over=2.1, far=0.30):
    """both hands take the edge of a blanket, which runs away from the person, and lay it over to the left. at, over: seconds in between"""
    p = stands(body, fps, seconds, much=0.6)
    touch = np.asarray(touch, float)
    w = p.key((0, 0.05, 0), (at, over + 0.55, 1), (seconds - 0.15, 0))
    f = p.key((0, at, 0), (over, 1))
    flat = p.key((0, over, 0), (over + 0.45, 1))  # at the end they lie on it and smooth it
    arc = np.stack((far * 0.5 * (1 - np.cos(np.pi * f)) + 0.05 * flat, 0.03 + 0.20 * np.sin(np.pi * f), 0 * f), 1)
    for s, away in (("l", -0.20), ("r", -0.06)):  # the left one is nearer, so the arms do not cross
        side = np.array([0.03 * WAY[s], 0, away])
        hold(p, s, touch + side + arc, (0.15, -0.25, 0.9), (0, 1, 0.1), w, 0.75 - 0.6 * flat)
        p.works(s, touch, at, over)
        p.arms[s].face = touch, (0, 1, 0)
        p.arms[s].elbow = np.array([0.6, -0.6, -0.1]) * w[:, None]
    low(p, touch, w)
    looks_at(p, touch + [0.2, 0, 0], w)
    p.trunk[:, 1] += w * (0.10 + 0.34 * f)
    p.pelvis[:, 1] += w * 0.22 * f
    p.hips[:, 0] += w * 0.12 * f * p.size
    return p


@rule("pillow_shake", "Shake the pillow", touch=(-0.31, 0.55, 0.39))
def shake(body, fps, touch, stays=5.0, times=4, wide=0.40, leans=(0.17, -0.35, 0)):
    """takes a cushion by the two corners of a short side, shakes it before the chest and puts it back; so the loop begins and ends where the
    cushion lies. touch: the lower corner, for the left hand; wide: from palm to palm; leans: which way it is there from the right hand down to
    the left one"""
    p, w = lasting(body, fps, stays, 1.5, 1.3)
    touch, k, leans = np.asarray(touch, float), p.size, unit(np.array(leans, float))
    place = touch - leans * wide / 2
    up = once(p, (0, 0), (0.03, 0), (0.24, 1), (0.76, 1), (0.97, 0))
    t = np.clip((p.t - p.parts["loop"][0]) / stays, 0, 1)
    beat = np.sin(2 * np.pi * times * np.clip((t - 0.24) / 0.52, 0, 1)) * once(p, (0, 0), (0.24, 0), (0.32, 1), (0.68, 1), (0.76, 0))
    middle = place + (np.array([0, 1.08, 0.36]) * k - place) * up[:, None] + np.stack((0 * up, 0.045 * beat, 0.02 * beat), 1) * k
    side = unit(leans * (1 - up)[:, None] + np.outer(up, [1, 0, 0]))  # from the right hand to the left one
    ahead = np.array([0, -0.25, 1.0]) - side * (side @ [0, -0.25, 1.0])[:, None]
    for s in SIDES:
        hold(p, s, middle + WAY[s] * side * wide / 2, ahead, WAY[s] * side, w, 0.5)
        p.works(s, touch, *p.parts["loop"])
        p.arms[s].elbow = np.array([0.7, -0.7, -0.1]) * w[:, None]
    down = w * (1 - up)
    low(p, touch + [0, 0.05, 0], down)
    p.head[:, 0] -= 0.12 * down  # or the face would be near the upper hand
    looks_at(p, place, w)
    turn = np.clip(place[0], -0.4, 0.4) * down  # towards the cushion
    p.trunk[:, 1] += turn
    p.pelvis[:, 1] += 0.25 * turn
    p.hips[:, 0] += 0.12 * turn
    p.trunk[:, 0] -= 0.02 * beat
    return p


@rule("clothes_fold", "Fold clothes")
def fold(body, fps, stays=6.0):
    """before the belly: one side is laid over, then the other, then the hands smooth it"""
    p, w = lasting(body, fps, stays)
    k = p.size
    turns = dict(r=once(p, (0, 0), (0.04, 0), (0.18, 1), (0.24, 1), (0.38, 0)), l=once(p, (0, 0), (0.38, 0), (0.52, 1), (0.58, 1), (0.72, 0)))
    pull = once(p, (0, 0), (0.72, 0), (0.80, 1), (0.92, 1), (0.99, 0))
    for s in SIDES:
        u, side = turns[s], WAY[s]
        other = turns["l" if s == "r" else "r"]
        x = side * (0.155 - 0.205 * u + 0.03 * other - 0.02 * pull)  # over the middle, and back
        at = np.stack((x, 1.03 + 0.09 * np.sin(np.pi * u) + 0.07 * u - 0.02 * other, 0.37 + 0.05 * u - 0.02 * other + 0.03 * pull), 1) * k
        palm = np.stack((side * (0.80 - 0.75 * u), 0.55 + 0.45 * u, 0.1 + 0 * u), 1)
        hold(p, s, at, (-side * 0.30, 0.0, 0.95), palm, w, 0.45 - 0.25 * u)
    looks_at(p, np.array([0, 1.0, 0.36]) * k, w)
    p.trunk[:, 1] += 0.10 * w * (turns["r"] - turns["l"])
    p.head[:, 2] += 0.03 * w * np.sin(cycle(p, 1))
    return p


@rule("jacket_on", "Put on a jacket")
def jacket(body, fps, seconds=6.8):
    """one arm goes back into its sleeve while the other hand holds the collar, then the other arm; then both pull the front together"""
    p = stands(body, fps, seconds, much=0.6)
    k = p.size
    sleeve = dict(r=p.key((0, 1.0, 0), (1.9, 2.0, 1), (2.75, 0)), l=p.key((0, 2.5, 0), (3.45, 3.55, 1), (4.3, 0)))
    begin = p.key((0, 0.1, 0), (0.95, 1.0, 1), (1.6, 0))  # it is held out in front
    for s in SIDES:
        a, u, side = p.arms[s], sleeve[s], WAY[s]
        o = "l" if s == "r" else "r"
        collar = sleeve[o]
        front = p.key((0, 4.0, 0), (4.75, 5.2, 1), (6.1, 6.15, 1), (seconds - 0.05, 0))
        holds = 1 - (1 - collar) * (1 - front)  # one goes over into the other
        on = np.clip((1 - (1 - begin) * (1 - holds)) * (1 - u), 0, 1)
        slide = p.key((0, 4.85, 0), (6.0, 1))
        a.v = a.v + (np.array([0.50, -0.66, -0.50]) - a.v) * ramp(u)[:, None]  # out and back, down the sleeve
        a.elbow = np.array([0.6, -0.4, -0.6]) * u[:, None]
        hold(p, s, np.array([side * 0.17, 1.18, 0.36]) * k, (-side * 0.45, 0.35, 0.8), (side * 0.6, 0.3, 0.7), on, 0.7)
        high = 0.74 - 0.05 * u - 0.49 * slide
        a.near = [("chest", body.front("chest", side * (0.10 - 0.05 * slide), high, 0.045), holds * (1 - u))]
        a.elbow = a.elbow + np.array([0.7, -0.7, 0.1]) * (holds * (1 - u))[:, None]
    p.trunk[:, 1] += -0.22 * sleeve["r"] + 0.22 * sleeve["l"]
    p.trunk[:, 0] += 0.05 * (sleeve["r"] + sleeve["l"])
    p.head[:, 0] += 0.16 * p.key((0, 4.2, 0), (4.8, 5.8, 1), (seconds - 0.1, 0)) + 0.10 * begin
    p.head[:, 1] += -0.30 * sleeve["r"] + 0.30 * sleeve["l"]
    return p


@rule("coat_look", "Look at the coat", touch=(0, 1.61, 0.45))
def look(body, fps, touch, stays=8.0, wide=0.30, lift=0.03):
    """takes a coat by its shoulders off the hook, holds it before the chest, looks at it from top to bottom, turns it a little and hangs it
    back; so the loop begins and ends at the hook. touch: between its shoulders; wide: from palm to palm; lift: over the hook"""
    p, w = lasting(body, fps, stays, 1.6, 1.3)
    touch = np.asarray(touch, float)
    off = lift * once(p, (0, 0), (0.05, 1), (0.95, 1), (0.99, 0))
    near = once(p, (0, 0), (0.05, 0), (0.22, 1), (0.78, 1), (0.95, 0))
    turn = 0.45 * once(p, (0, 0), (0.45, 0), (0.55, 1), (0.61, 1), (0.71, 0))
    middle = touch + ([0, body.shoulder - 0.05, 0.43] - touch) * near[:, None] + np.outer(off, [0, 1, 0])
    side = np.stack((np.cos(turn), 0 * turn, np.sin(turn)), 1)  # from the right hand to the left one
    ahead = np.stack((-np.sin(turn), 0 * turn, np.cos(turn)), 1)
    for s in SIDES:
        hold(p, s, middle + WAY[s] * side * wide / 2, ahead, WAY[s] * side, w, 0.5)
        p.works(s, touch, *p.parts["loop"])
        p.arms[s].elbow = np.array([0.6, -0.8, -0.1]) * w[:, None]
    down = once(p, (0, 0.1), (0.22, 0), (0.44, 1), (0.55, 0.5), (0.72, 0.2), (0.9, 0.1))
    looks_at(p, middle - np.outer(down, [0, 0.60, 0]), w)
    return p
