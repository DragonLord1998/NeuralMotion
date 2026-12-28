"""Blankets, pillows and clothes, for somebody who stands: with both hands, and something soft between them. What is held before the body is held
at the height of the belly, and the hands stay 15 cm away from the trunk, also when nobody can see what they hold. Where about["before"] is true,
check.py looks after that during the loop."""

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
    """takes a cushion by the two corners of a short side, shakes it before the belly and puts it back; so the loop begins and ends where the
    cushion lies. touch: the lower corner, for the left hand; wide: from palm to palm; leans: which way it is there from the right hand down to
    the left one"""
    p, w = lasting(body, fps, stays, 1.5, 1.3)
    touch, k, leans = np.asarray(touch, float), p.size, unit(np.array(leans, float))
    place = touch - leans * wide / 2
    rise = once(p, (0, 0), (0.02, 0), (0.17, 1), (0.83, 1), (0.98, 0))  # first it comes up, then before the body; and back the other way round
    up = once(p, (0, 0), (0.06, 0), (0.24, 1), (0.76, 1), (0.94, 0))
    t = np.clip((p.t - p.parts["loop"][0]) / stays, 0, 1)
    beat = np.sin(2 * np.pi * times * np.clip((t - 0.24) / 0.52, 0, 1)) * once(p, (0, 0), (0.24, 0), (0.32, 1), (0.68, 1), (0.76, 0))
    middle = place + (body.before() - place) * np.stack((up, rise, up), 1) + np.stack((0 * up, 0.045 * beat, 0.02 * beat), 1) * k
    middle[:, 2] += 0.20 * k * up * (1 - up)  # in a curve round the body
    side = unit(leans * (1 - up)[:, None] + np.outer(up, [1, 0, 0]))  # from the right hand to the left one
    ahead = np.array([0, -0.25, 1.0]) - side * (side @ [0, -0.25, 1.0])[:, None]
    for s in SIDES:
        hold(p, s, middle + WAY[s] * side * wide / 2, ahead, WAY[s] * side, w, 0.5)
        p.works(s, touch, *p.parts["loop"])
        p.arms[s].elbow = np.array([0.7, -0.7, -0.1]) * w[:, None]
    down = w * (1 - rise)
    low(p, touch + [0, 0.05, 0], down)
    p.head[:, 0] -= 0.12 * down  # or the face would be near the upper hand
    looks_at(p, place, w)
    turn = np.clip(place[0], -0.4, 0.4) * down  # towards the cushion
    p.trunk[:, 1] += turn
    p.pelvis[:, 1] += 0.25 * turn
    p.hips[:, 0] += 0.12 * turn
    p.hips[:, 2] -= 0.10 * p.size * down  # and back from it: the upper corner is as high as the chest is then
    p.trunk[:, 0] -= 0.02 * beat
    p.about["before"] = True
    return p


@rule("clothes_fold", "Fold clothes")
def fold(body, fps, stays=6.0):
    """before the belly: one side is laid over, then the other, then the hands smooth it"""
    p, w = lasting(body, fps, stays)
    k, belly = p.size, body.before()
    turns = dict(r=once(p, (0, 0), (0.04, 0), (0.18, 1), (0.24, 1), (0.38, 0)), l=once(p, (0, 0), (0.38, 0), (0.52, 1), (0.58, 1), (0.72, 0)))
    pull = once(p, (0, 0), (0.72, 0), (0.80, 1), (0.92, 1), (0.99, 0))
    for s in SIDES:
        u, side = turns[s], WAY[s]
        other = turns["l" if s == "r" else "r"]
        x = side * (0.155 - 0.205 * u + 0.03 * other - 0.02 * pull)  # over the middle, and back
        at = belly + np.stack((x, 0.06 * np.sin(np.pi * u) + 0.05 * u - 0.02 * other - 0.03, 0.02 + 0.05 * u - 0.02 * other + 0.03 * pull), 1) * k
        palm = np.stack((side * (0.80 - 0.75 * u), 0.55 + 0.45 * u, 0.1 + 0 * u), 1)
        hold(p, s, at, (-side * 0.30, 0.0, 0.95), palm, w, 0.45 - 0.25 * u)
    looks_at(p, belly, w)
    p.trunk[:, 1] += 0.10 * w * (turns["r"] - turns["l"])
    p.head[:, 2] += 0.03 * w * np.sin(cycle(p, 1))
    p.about["before"] = True
    return p


@rule("jacket_on", "Put on a jacket")
def jacket(body, fps, seconds=6.8):
    """one arm goes back into its sleeve while the other hand holds the jacket out in front, then the other arm; then both hands bring the two
    sides together"""
    p = stands(body, fps, seconds, much=0.6)
    k, belly = p.size, body.before()
    sleeve = dict(r=p.key((0, 1.0, 0), (1.9, 2.0, 1), (2.75, 0)), l=p.key((0, 2.5, 0), (3.45, 3.55, 1), (4.3, 0)))
    held = p.key((0, 0.1, 0), (0.95, 6.2, 1), (seconds - 0.05, 0))
    close = p.key((0, 4.75, 0), (5.35, 5.9, 1), (6.5, 0))  # the sides come together,
    down = p.key((0, 5.35, 0), (6.0, 1))  # and the hands go down along them
    for s in SIDES:
        a, u, side = p.arms[s], sleeve[s], WAY[s]
        a.v = a.v + (np.array([0.50, -0.66, -0.50]) - a.v) * ramp(u)[:, None]  # out and back, down the sleeve
        a.elbow = np.array([0.6, -0.4, -0.6]) * u[:, None]
        at = belly + np.stack((side * (0.19 - 0.14 * close), 0.05 * close - 0.10 * down, 0.02 + 0.04 * close), 1) * k
        hold(p, s, at, (-side * 0.45, 0.1, 0.9), (side * -0.75, 0.3, 0.3), held * (1 - u), 0.7)
        a.elbow = a.elbow + np.array([0.7, -0.7, 0.1]) * (held * (1 - u))[:, None]
    p.trunk[:, 1] += -0.22 * sleeve["r"] + 0.22 * sleeve["l"]
    p.trunk[:, 0] += 0.05 * (sleeve["r"] + sleeve["l"])
    p.head[:, 0] += 0.10 * held + 0.08 * close * held
    p.head[:, 1] += -0.30 * sleeve["r"] + 0.30 * sleeve["l"]
    return p


@rule("coat_look", "Look at the coat", touch=(0, 1.61, 0.45))
def look(body, fps, touch, stays=8.0, wide=0.38, lift=0.03):
    """takes a coat by its shoulders off the hook, holds it before the belly, looks at it from top to bottom, turns it a little and hangs it
    back; so the loop begins and ends at the hook. touch: between its shoulders; wide: from palm to palm; lift: over the hook"""
    p, w = lasting(body, fps, stays, 1.6, 1.3)
    touch = np.asarray(touch, float)
    off = lift * once(p, (0, 0), (0.05, 1), (0.95, 1), (0.99, 0))
    sinks, near = once(p, (0, 0), (0.05, 0), (0.20, 1), (0.80, 1), (0.95, 0)), once(p, (0, 0), (0.12, 0), (0.24, 1), (0.76, 1), (0.88, 0))
    turn = 0.28 * once(p, (0, 0), (0.45, 0), (0.55, 1), (0.61, 1), (0.71, 0))
    middle = touch + (body.before() + [0, 0, 0.01] - touch) * np.stack((near, sinks, near), 1) + np.outer(off, [0, 1, 0])
    middle += np.outer(np.sin(turn), [0, 0, wide / 2])  # one side goes away from the body, and the other stays where it is
    side = np.stack((np.cos(turn), 0 * turn, np.sin(turn)), 1)  # from the right hand to the left one
    ahead = np.stack((-np.sin(turn), 0 * turn, np.cos(turn)), 1)
    for s in SIDES:
        hold(p, s, middle + WAY[s] * side * wide / 2, ahead, WAY[s] * side, w, 0.5)
        p.works(s, touch, *p.parts["loop"])
        p.arms[s].elbow = np.array([0.6, -0.8, -0.1]) * w[:, None]
    down = once(p, (0, 0.1), (0.22, 0), (0.44, 1), (0.55, 0.5), (0.72, 0.2), (0.9, 0.1))
    looks_at(p, middle - np.outer(down, [0, 0.45, 0]), w)
    p.about["before"] = True
    return p
