"""Using things while standing: handles, switches, taps, drawers, cloths, spoons, brooms. More of the movements made by rules, see rules.py.

`touch` is where the hand goes: x, y, z in metres from the spot between the feet, looking along +z, x to the left. The hand on that side
is taken. What is done once has no parts; what lasts as long as one likes has "in", "loop" and "out"."""

import numpy as np

from .body import SIDES, WAY
from .grips import BLADE, BRISTLES, END, KNIFE, OPEN, STICK, bites, drinks, held_along, palm_for
from .puppet import Puppet
from .rules import beside_hips, hang, rule, stands
from .seats import hold, once, step, to_mouth, turn_of
from .turns import ramp

FORWARD, FLAT = (0, 0.05, 1), (0, 1, 0)


def low(p, touch, w):
    """knees and back for what is far down: the hips sink, the trunk does the rest by itself"""
    deep = np.clip(0.80 * p.size - touch[1], 0, 0.75 * p.size)
    p.hips[:, 1] -= 0.55 * deep * w
    p.pelvis[:, 0] += 0.55 * deep / p.size * w
    p.trunk[:, 0] += 0.25 * deep / p.size * w
    p.head[:, 0] -= 0.25 * deep / p.size * w
    for s in SIDES:
        p.legs[s].knee[:, 0] += 1.5 * min(deep, 0.5) * w
        a = p.arms[s]  # a free arm hangs beside the knee, not between knee and chest, with its elbow out
        a.v, a.elbow = a.v + np.outer(deep * w, [1.4, 0.05, 0.35]), a.elbow + np.outer(deep * w * (1 - a.on), [2.0, 0, 0])


def looks_at(p, place, w):
    p.eyes[:], p.looks = place, np.maximum(p.looks, 0.85 * w)


def near_hand(touch):
    return "l" if touch[0] > 0.03 else "r"


# ---- once ----
@rule("door_open", "Open a door", touch=(-0.35, 1.02, 0.60), seconds=3.8, at=1.35, pull=(1.8, 2.45, (0.05, 0, -0.32)), press=(1.42, 1.75, -0.035))
@rule("door_close", "Close a door", touch=(-0.35, 1.02, 0.60), seconds=3.4, at=1.0, pull=(1.1, 2.2, (0, 0, 0.10)), start=(0.05, 0, -0.30))
@rule("door_slide", "Slide a door open", touch=(-0.15, 1.05, 0.41), seconds=3.6, at=1.25, pull=(1.4, 2.6, (-0.42, 0, 0)), way="bar", aside=True)
@rule(
    "window_open",
    "Open a window",
    touch=(0.14, 1.42, 0.42),
    seconds=4.4,
    at=1.2,
    pull=(1.8, 3.1, (0.22, 0, -0.14)),
    way="bar",
    press=(1.3, 1.7, -0.06),
)
@rule(
    "window_close",
    "Close a window",
    touch=(0.14, 1.42, 0.42),
    seconds=3.8,
    at=0.95,
    pull=(1.1, 2.4, (-0.22, 0, 0.14)),
    start=(0.22, 0, -0.14),
    way="bar",
)
@rule(
    "curtains_open",
    "Draw the curtains open",
    touch=(0, 1.45, 0.38),
    seconds=3.4,
    at=1.05,
    pull=(1.2, 2.5, (0.37, 0, -0.04)),
    start=(0.10, 0, 0),
    way="bar",
    both=True,
)
@rule(
    "curtains_close",
    "Draw the curtains",
    touch=(0, 1.45, 0.38),
    seconds=3.4,
    at=1.05,
    pull=(1.2, 2.5, (-0.36, 0, 0.04)),
    start=(0.46, 0, -0.04),
    way="bar",
    both=True,
)
@rule("switch_press", "Press a switch", touch=(0.46, 1.10, 0.14), seconds=2.1, at=0.95, pull=(0.98, 1.08, (0, 0, 0.012)), leave=1.15, grip=0.35)
@rule("lamp_touch", "Switch the bedside lamp", touch=(-0.07, 0.80, 0.43), seconds=3.2, at=1.55, pull=(1.8, 1.9, (0, -0.012, 0)), leave=2.0, grip=0.35)
@rule("lamp_tall", "Switch the floor lamp", touch=(0.03, 1.25, 0.73), seconds=3.0, at=1.45, pull=(1.7, 1.8, (0, -0.02, 0)), leave=1.9, grip=0.5)
@rule("tap_turn", "Turn a tap", touch=(-0.31, 1.00, 0.63), seconds=3.2, at=1.4, pull=(1.7, 2.0, (0.03, 0.03, 0)), leave=2.1, grip=0.5)
@rule("toilet_flush", "Flush", touch=(-0.06, 1.00, 0.67), seconds=3.0, at=1.5, pull=(1.8, 1.9, (0, -0.015, 0)), leave=2.0, grip=0.35)
@rule("toilet_lid", "Lift or lower the lid", touch=(-0.08, 0.62, 0.42), seconds=3.4, at=1.25, pull=(1.4, 2.3, (0, 0.18, 0.14)), grip=0.5)
@rule(
    "drawer_open",
    "Open a drawer and close it",
    touch=(-0.12, 0.76, 0.43),
    seconds=5.6,
    at=1.3,
    pull=(1.4, 2.3, (0, 0, -0.26)),
    again=(3.4, 4.5),
    inside=True,
)
@rule(
    "drawer_low", "Open a low drawer", touch=(-0.12, 0.38, 0.44), seconds=7.0, at=2.2, pull=(2.4, 3.5, (0, 0, -0.17)), again=(4.5, 5.7), inside=True
)
@rule(
    "cupboard_open",
    "Open a cupboard and close it",
    touch=(0.10, 1.52, 0.42),
    seconds=5.8,
    at=1.45,
    pull=(1.6, 2.6, (0.16, 0, -0.18)),
    again=(3.4, 4.7),
    way="bar",
)
@rule(
    "cupboard_low",
    "Open a low cupboard",
    touch=(-0.25, 0.60, 0.40),
    seconds=6.9,
    at=2.3,
    pull=(2.5, 3.5, (-0.16, 0, -0.16)),
    again=(4.4, 5.7),
    way="bar",
)
@rule("oven_open", "Open the oven", touch=(0, 0.76, 0.44), seconds=7.0, at=1.9, pull=(2.1, 3.3, (0, -0.34, -0.12)), again=(4.4, 5.8))
@rule(
    "shelf_take",
    "Take something from the shelf",
    touch=(0, 1.32, 0.42),
    seconds=3.2,
    at=1.2,
    pull=(1.5, 2.1, (0.12, -0.04, -0.12)),
    leave=2.0,
    way="bar",
)
@rule(
    "shelf_put",
    "Put something on the shelf",
    touch=(0, 1.28, 0.42),
    seconds=3.2,
    at=1.1,
    pull=(1.1, 1.6, (-0.10, -0.04, 0.10)),
    start=(0.10, 0.04, -0.10),
    leave=1.8,
    way="bar",
)
@rule("towel_take", "Take the towel", touch=(0.02, 1.05, 0.48), seconds=3.0, at=1.2, pull=(1.4, 1.9, (0, 0.05, -0.2)), leave=1.9, way="bar")
@rule("coat_take", "Take the coat", touch=(0, 1.62, 0.49), seconds=3.2, at=1.25, pull=(1.5, 2.0, (0.12, 0.0, -0.12)), leave=2.0)
@rule("table_set", "Set the table", touch=(0, 0.77, 0.42), seconds=3.2, at=1.2, pull=(1.2, 1.6, (0, -0.04, 0)), start=(0, 0.06, -0.03), leave=1.8)
@rule("pick_up", "Pick something up", touch=(-0.05, 0.09, 0.42), seconds=3.8, at=1.55, pull=(1.8, 2.6, (0, 0.30, -0.06)), leave=2.5)
def handle(
    body,
    fps,
    touch,
    seconds=3.5,
    at=1.2,
    pull=None,
    press=None,
    start=(0, 0, 0),
    again=None,
    leave=None,
    way="lever",
    grip=0.68,
    both=False,
    inside=False,
    aside=False,
):
    """a hand goes to a place, does something there, and comes back

    at      second at which it gets there; leave: at which it lets go
    pull    (from, to, (outwards, up, ahead)): the way it takes the thing along; again: seconds in which it brings it back
    aside   the elbow is out to the side all the time
    start   how far from `touch` it takes hold; press: (from, to, how far down) for a handle that is pressed first"""
    p = stands(body, fps, seconds, much=0.6)
    touch = np.asarray(touch, float)
    s = near_hand(touch)
    end = leave or (again[1] + 0.05 if again else pull[1] + 0.05)
    hands = SIDES if both else (s,)
    w = p.key((0, 0.15, 0), (at, end, 1), (min(end + 0.95, seconds - 0.05), 0))
    f = p.key((0, pull[0], 0), (pull[1], 1)) if not again else p.key((0, pull[0], 0), (pull[1], again[0], 1), (again[1], 0))
    for h in hands:
        side = np.array([WAY[h], 1, 1])
        go = (touch if not both else touch * [0, 1, 1]) + np.asarray(start) * side + f[:, None] * np.asarray(pull[2]) * side
        if press:  # down, and up again while it is pulled
            go[:, 1] += press[2] * p.key((0, press[0], 0), (press[1], 1), (press[1] + 0.35, 0))
        # comes from below and in front, not through the thing
        go[:, 2] -= 0.10 * (1 - p.key((0, 0.15, 0), (at, 1)))
        closed = grip * p.key((0, at - 0.25, 0.25), (at + 0.12, end - 0.05, 1), (end + 0.25, 0.25))
        hold(p, h, go, *(((0, 0.12, 1), (WAY[h], 0.1, 0)) if way == "bar" else (FORWARD, FLAT)), w, closed)
        near = w * (1 if aside else ramp((0.36 * p.size - go[:, 2]) / (0.12 * p.size)))  # close to the chest the elbow goes out, not through the ribs
        p.arms[h].elbow = p.arms[h].elbow + (np.array([0.95, -0.40, 0.0]) - p.arms[h].elbow) * near[:, None]
        over = np.clip(-WAY[h] * go[:, 0] / p.size - 0.04, 0, 0.35) * (not both)  # a hand that goes past the middle takes its shoulder along
        p.trunk[:, 1] += -WAY[h] * (0.12 * (not both) + 1.6 * over) * w
    low(p, touch + [0, min(pull[2][1], 0) if again else 0, 0], w)
    looks_at(p, touch + [0, -0.12 * inside, 0], w)
    p.trunk[:, 0] -= 0.08 * f * (pull[2][2] < -0.1) * w  # leans back a little while it pulls
    p.legs[s].load = 0.5 + 0.10 * w
    if inside and again:  # the other hand looks for something in the meantime
        o = "l" if s == "r" else "r"
        a, b = pull[1] - 0.1, again[0] + 0.1
        u = p.key((0, a - 0.5, 0), (a + 0.35, b - 0.45, 1), (b + 0.4, 0))
        spot = touch + np.array([WAY[o] * 0.16, 0.035, -0.10])
        hold(p, o, spot + np.outer(np.sin((p.t - a) * 5), [0.03, 0, 0.02]), (0, -0.55, 0.8), (0, 0.8, 0.5), u, 0.3)
    if not both and touch[1] < 0.6 and touch[2] > 0.5:  # low and far away, as on a sofa table: a small step ahead with the other foot
        o, far = "l" if s == "r" else "r", min(touch[2] - 0.5, 0.2)
        step(p, o, max(at - 1.2, 0.1), far)
        step(p, o, end + 0.3, -far)
        p.hips[:, 2] += 0.5 * far * w
    chest = float((body.front("chest", 0.06, 0.7, 0) + body.at("chest"))[2])
    near = chest + 0.045 - touch[2] - min(pull[2][2], 0)  # a drawer comes out towards the chest
    if again and near > 0.04:
        makes_room(p, near, pull[0], again[0])
    near = chest + 0.235 - touch[2] - 0.8 * min(pull[2][2], 0)  # also when it is drawn close
    between = body.at("hips")[1] - 0.05 < touch[1] < body.at("chest")[1] - 0.10 and abs(touch[0]) < 0.2
    if between and near > 0.08 and not both and not again:  # just before the chest, where the upper arm would go through it
        makes_room(p, near, 0.05, end - 0.1)
    near = 0.33 - touch[2] - start[2]
    before = touch[1] > body.at("chest")[1] and start[2] < 0 and abs(touch[0] + start[0]) < 0.2
    if before and near > 0.04:  # what is put on a near shelf would be brought past the face
        makes_room(p, near, 0.05, end - 0.1)
    for h in hands:
        p.works(h, touch, at, end)
    return p


def makes_room(p, away, comes, goes, long=0.85):
    """one step back, so that the arms have room between a thing and the chest, and forwards again.
    away: how far, in metres; comes, goes: the seconds at which the steps begin; long: how long they take"""
    p.hips[:, 2] -= away * p.key((0, max(comes - 0.10, 0), 0), (comes + 0.9 * long, goes + 0.15, 1), (goes + 1.15 * long, 0))
    for n, s in enumerate("rl"):
        step(p, s, comes + 0.47 * long * n, -away)
        step(p, s, goes + 0.15 + 0.49 * long * n, away)


# ---- as long as one likes ----
def lasting(body, fps, stays, coming=1.4, going=1.2):
    p = Puppet(body, coming + stays + going, fps)
    a, b = coming, coming + stays
    p.parts = {"in": [0, a], "loop": [a, b], "out": [b, p.seconds]}
    for s in SIDES:
        p.arms[s].v, p.arms[s].heavy = hang(body, 0.06 + 0 * p.t, 0.26, 0.13), 0.9
    p.alive(0.7, max(1, round(stays / 4)))
    return p, p.key((0, 0.12, 0), (a - 0.05, b + 0.05, 1), (p.seconds - 0.1, 0))


def cycle(p, times):
    return 2 * np.pi * times * turn_of(p)


@rule("fridge_open", "Look into the fridge", touch=(0.17, 1.10, 0.58), pull=(1.6, 2.8), shut=(0.4, 1.5))
@rule("wardrobe_open", "Look into the wardrobe", touch=(0.05, 1.05, 0.36), pull=(1.4, 2.5), shut=(0.3, 1.5))
@rule("washer_open", "Fill the washing machine", touch=(0.10, 0.52, 0.42), pull=(2.7, 3.7), shut=(0.5, 1.6))
def look_into(body, fps, touch, pull=(1.6, 2.8), shut=(0.4, 1.5), stays=5.0):
    """opens a door, looks for something as long as one likes, and closes it. pull: seconds in "in", shut: seconds in "out" """
    p, _ = lasting(body, fps, stays, pull[1] + 0.35, shut[1] + 1.0)
    touch, (a, b) = np.asarray(touch, float), p.parts["loop"]
    s = near_hand(touch)
    o, side = ("r" if s == "l" else "l"), np.array([WAY[s], 1, 1])
    w = p.key((0, 0.2, 0), (pull[0] - 0.15, b + shut[1], 1), (p.seconds - 0.1, 0))
    f = p.key((0, pull[0], 0), (pull[1], b + shut[0], 1), (b + shut[1], 0))
    turn = f * (1.15 if touch[1] > 0.7 * p.size else 0.5)  # the handle goes round the hinge; low down the knee is in the way
    wide = 0.30 * p.size
    go = touch + np.stack((wide * (1 - np.cos(turn)), 0 * f, -wide * np.sin(turn)), 1) * side
    hold(
        p,
        s,
        go,
        np.stack((WAY[s] * (0.1 - np.sin(turn / 2)), 0.1 + 0 * f, np.cos(turn / 2)), 1),  # goes round the bar, so the elbow comes out beside the body
        np.stack((WAY[s] * np.cos(turn / 2), 0.1 + 0 * f, np.sin(turn / 2)), 1),
        w,
        0.66 * p.key((0, pull[0] - 0.3, 0.3), (pull[0], b + shut[1], 1), (p.seconds - 0.4, 0.3)),
    )
    u = p.key((0, pull[1] - 0.2, 0), (a, b, 1), (b + 0.7, 0))
    c = cycle(p, 1)
    find = touch + np.stack(
        (WAY[o] * (max(0.20, 0.29 - WAY[s] * touch[0]) + 0.05 * np.sin(c)), 0.06 + 0.10 * np.sin(2 * c), 0.02 + 0.03 * np.cos(c) + 0 * f), 1
    )
    hold(p, o, find, (0, 0.0, 1), FLAT, u, 0.3)
    low(p, touch, w)
    looks_at(p, touch + [WAY[o] * 0.15, 0, 0.35], w)
    p.head[:, 1] += 0.12 * u * np.sin(c)
    room = p.key((0, pull[0] - 0.7, 0), (pull[0] + 0.2, b + shut[1] - 0.1, 1), (p.seconds - 0.2, 0))
    aside = -WAY[s] * room * np.clip((0.5 - touch[2]) / 0.14, 0, 1) * (touch[1] > 0.7 * p.size)  # a door that opens close by needs room
    p.legs[s].load = 1 - 0.75 * np.abs(aside)  # so the weight goes to the other leg
    p.trunk[:, 2] -= 0.10 * aside
    p.works(s, touch, pull[0], b + shut[1])
    p.works(o, touch, a, b)
    return p


def circles(p, times, x, y=0.0, z=0.0):
    c = cycle(p, times)
    return np.stack((x * np.sin(c), y * np.sin(c), z * np.cos(c)), 1) + 0.0


@rule("table_wipe", "Wipe the table", touch=(0, 0.75, 0.45), x=0.17, z=0.08)
@rule("low_wipe", "Wipe the low table", touch=(0, 0.40, 0.45), x=0.15, z=0.07)
@rule("counter_wipe", "Wipe the worktop", touch=(0, 0.93, 0.49), x=0.20, z=0.06)
@rule("shelf_dust", "Dust the shelf", touch=(0, 1.10, 0.42), x=0.22, z=0.02, times=2)
@rule("window_clean", "Clean the window", touch=(0, 1.30, 0.43), x=0.17, y=0.13, upright=True)
@rule("mirror_clean", "Clean the mirror", touch=(0, 1.45, 0.45), x=0.15, y=0.12, upright=True)
@rule("tub_scrub", "Scrub the bath", touch=(0, 0.50, 0.45), x=0.14, z=0.09, times=5)
@rule("stove_cook", "Stir the pot", touch=(0, 1.06, 0.45), x=0.045, z=0.045, times=5, grip=0.65, tool=True)
def wipe(body, fps, touch, x=0.17, y=0.0, z=0.08, times=3, stays=4.0, upright=False, grip=0.2, tool=False):
    """a hand goes round on a surface. x, y, z: how far, in metres"""
    touch = np.asarray(touch, float)
    down = float(np.clip(0.80 * body.stands / 0.88 - touch[1], 0, 0.6))
    p, w = lasting(body, fps, stays, 1.4 + 0.8 * down, 1.2 + 0.8 * down)
    s, c = "l" if touch[0] > 0.12 else "r", cycle(p, times)
    slow = np.sin(cycle(p, 1))
    at = touch + np.stack((WAY[s] * 0.05 + 0.75 * x * np.sin(c) + 0.25 * x * slow, 0.018 + y * np.cos(c), z * np.cos(c) * (not upright)), 1)
    way, up = ((WAY[s] * -0.15, 0.95, 0.25), (0, 0.25, -1)) if upright else ((0.45, -0.35, 0.8), (-0.6, 0.7, 0.2)) if tool else (FORWARD, FLAT)
    hold(p, s, at, way, up, w, grip)
    if not tool:
        p.arms[s].face = touch, (0, 0, -1) if upright else (0, 1, 0)
    low(p, touch, w)
    p.trunk[:, 1] += w * (0.06 * np.sin(c - 0.4) * x / 0.17 - WAY[s] * 0.06)
    p.hips[:, 0] += w * 0.018 * np.sin(c - 0.6) * x / 0.17
    looks_at(p, touch, w)
    if tool or touch[1] < 0.6:  # the other hand holds the pan, or leans on the edge
        o = "l" if s == "r" else "r"
        hold(p, o, touch + [WAY[o] * max(0.21, 0.17 + x), 0.02 if not tool else -0.06, -0.10 * (not tool)], FORWARD, FLAT, w, 0.35)
        if not tool:
            p.arms[o].face = touch, (0, 1, 0)
    p.works(s, touch, *p.parts["loop"])
    if tool or touch[1] < 0.6:
        p.works(o, touch, *p.parts["loop"])
    if touch[1] < 0.6:  # down there the elbow goes out, or the shoulder would have to turn too far
        p.arms[s].elbow = np.array([0.6, -0.6, -0.1]) * w[:, None]
    return p


@rule("board_chop", "Chop vegetables", touch=(0, 0.94, 0.45))
def chop(body, fps, touch, stays=4.0, times=12):
    p, w = lasting(body, fps, stays)
    touch, c = np.asarray(touch, float), cycle(p, times)
    beat, along = 0.5 + 0.5 * np.cos(c), np.sin(cycle(p, 1))
    # the blade points ahead and to the left; its tip stays low while the handle goes up and down
    way, up = held_along("r", *BLADE, np.stack((0.75 + 0 * beat, -0.10 - 0.13 * beat, 0.65 + 0 * beat), 1), (0, -1, 0))
    tip = touch + np.stack((0.05 + 0.03 * along, 0.001 + 0.008 * beat, 0.05 - 0.03 * along + 0.006 * np.sin(c)), 1)
    hold(p, "r", palm_for(body, "r", tip, KNIFE[2], way, up), way, up, w, 0.68)
    # the other hand holds what is cut, on the left of the blade, with the fingertips drawn back
    hold(p, "l", touch + np.stack((0.13 + 0.03 * along, 0.03 + 0 * c, -0.04 - 0.03 * along), 1), (-0.45, -0.35, 0.8), (0.1, 1, 0.2), w, 0.55)
    p.arms["l"].face = touch + [0, 0.012, 0], (0, 1, 0)
    p.head[:, 0] += 0.006 * w * beat
    looks_at(p, touch, w)
    for s in "rl":
        p.works(s, touch, *p.parts["loop"])
    return p


@rule("kettle_tea", "Pour the tea", touch=(-0.08, 1.05, 0.48))
@rule("plant_water", "Water the plant", touch=(-0.20, 0.95, 0.42))
def pour(body, fps, touch, stays=4.0):
    p, w = lasting(body, fps, stays)
    touch, tip = np.asarray(touch, float), once(p, (0, 0), (0.25, 1), (0.70, 1))
    s = near_hand(touch)
    at = touch + np.stack((0.03 * np.sin(cycle(p, 1)), 0.05 + 0.05 * tip, 0 * tip), 1)
    a = p.arms[s]
    hold(p, s, at, (0, 0, 1), FLAT, w, 0.68)
    a.way = np.stack((0 * tip, -0.45 * tip + 0.05, 1 + 0 * tip), 1)
    a.up = np.stack((WAY[s] * (1 - 0.1 * tip), 0.25 + 0.2 * tip, 0 * tip), 1)
    p.trunk[:, 2] += -WAY[s] * 0.05 * w * tip
    low(p, touch, w)
    looks_at(p, touch, w)
    p.works(s, touch, *p.parts["loop"])
    return p


@rule("hands_wash", "Wash the hands", touch=(0, 0.95, 0.40))
@rule("sink_wash", "Wash up", touch=(0, 0.95, 0.48))
def wash(body, fps, touch, stays=4.0, times=7):
    p, w = lasting(body, fps, stays)
    touch, c = np.asarray(touch, float), cycle(p, times)
    for s in SIDES:
        rub = np.stack((WAY[s] * (0.050 + 0.006 * np.cos(2 * c)), 0.015 + 0.012 * WAY[s] * np.cos(c), 0.026 * WAY[s] * np.sin(c)), 1)
        hold(p, s, touch + rub, (-WAY[s] * 0.35, -0.25, 0.9), (WAY[s], 0.45, 0.1), w, 0.32 + 0.08 * np.sin(c))
        p.works(s, touch, *p.parts["loop"])
    p.pelvis[:, 0] += 0.10 * w
    looks_at(p, touch, w)
    return p


@rule("face_wash", "Wash the face", touch=(0, 0.95, 0.40))
def face_wash(body, fps, touch, stays=5.0):
    p, w = lasting(body, fps, stays)
    touch, lift = np.asarray(touch, float), once(p, (0, 0), (0.14, 0), (0.30, 1), (0.66, 1), (0.84, 0))
    rub = np.sin(cycle(p, 9)) * lift
    p.pelvis[:, 0] += w * 0.45
    p.trunk[:, 0] += w * (0.30 + 0.12 * lift)
    p.head[:, 0] += w * (0.10 + 0.12 * lift)
    for s in SIDES:
        a = p.arms[s]
        hold(p, s, touch + [WAY[s] * 0.045, 0, 0], (-WAY[s] * 0.3, 0, 1), (WAY[s] * 0.3, -1, 0), w, 0.35)
        p.works(s, touch, *p.parts["loop"])
        a.near = [("head", body.mouth() + np.stack((WAY[s] * 0.040 + 0 * rub, 0.035 + 0.022 * rub, 0.030 + 0 * rub), 1), w * lift)]
        f = lift[:, None]
        a.way = a.way * (1 - f) + np.array([-WAY[s] * 0.25, 1, 0.1]) * f
        a.up = a.up * (1 - f) + np.array([WAY[s] * 0.25, 0.2, 1]) * f
        a.elbow = np.array([0.45, -0.9, 0.3]) * w[:, None]
    return p


@rule("shower_soap", "Soap the body")
def soap(body, fps, stays=5.0):
    p, w = lasting(body, fps, stays)
    for s, late in (("l", 0.0), ("r", 0.5)):
        c = cycle(p, 4) + 2 * np.pi * late
        slow = np.sin(cycle(p, 1) + np.pi * late)
        a, off = p.arms[s], body.front("chest", -WAY[s] * (0.02 + 0.05 * np.sin(c)), 0.51 + 0.20 * slow + 0.055 * np.cos(c), 0.034)
        hold(p, s, (0, 1, 0.3), (-WAY[s] * 0.9, 0.35, 0.1), (WAY[s] * 0.1, 0, 1), w, 0.15)
        a.near = [("chest", off, w)]
        a.elbow = np.array([0.85, -0.5, 0.1]) * w[:, None]
    p.head[:, 0] -= 0.10 * w  # the chin is out of the way
    p.trunk[:, 1] += 0.06 * w * np.sin(cycle(p, 2))
    return p


@rule("shower_hair", "Wash the hair")
@rule("towel_dry", "Dry the hair", quick=9)
def hair(body, fps, stays=5.0, quick=6):
    p, w = lasting(body, fps, stays)
    top, deep = body.crown() - 0.041, body.mouth()[2] - 0.094
    for s, late in (("l", 0.0), ("r", 0.5)):
        c = cycle(p, quick) + 2 * np.pi * late
        a, slow = p.arms[s], np.sin(cycle(p, 1) + late)
        off = np.stack(
            (WAY[s] * (0.140 + 0.006 * np.sin(c)), top + 0.012 * slow + 0.012 * np.cos(c), deep + 0.02 + 0.035 * slow + 0.02 * np.sin(c)), 1
        )
        hold(p, s, (0, 1, 0.3), (-WAY[s] * 0.30, 0.85, -0.55), (WAY[s] * 0.75, 0.55, 0.35), w, 0.38 + 0.1 * np.sin(c))
        a.near = [("head", off, w)]
        a.elbow = np.array([0.9, 0.0, 0.45]) * w[:, None]
    p.head[:, 0] += 0.18 * w
    p.head[:, 2] += 0.05 * w * np.sin(cycle(p, 2))
    return p


@rule("teeth_brush", "Brush the teeth", times=14, x=0.014)
@rule("hair_brush", "Brush the hair", times=3, what="hair")
def brush(body, fps, stays=5.0, times=14, x=0.014, what="teeth"):
    p, w = lasting(body, fps, stays)
    a, c = p.arms["r"], cycle(p, times)
    hold(p, "r", (0, 1, 0.3), (0.75, 0.5, -0.2), (-0.4, 0.2, 0.9), w, 0.6)
    if what == "teeth":
        # the bristles are at the teeth and look at them, from below: so the hand is beside the chin, not in front of the mouth. The handle goes
        # out to the right and ahead, away from the cheek
        a.way[:], a.up[:] = way, up = held_along("r", *BRISTLES[1:], (-0.35, 0.5, -0.8), (-1, -0.2, 0.5))
        a.beside = palm_for(body, "r", (0, 0, 0), BRISTLES[0], way, up)[0]
        off = body.mouth() + np.stack((x * np.sin(c) + 0.02 * np.sin(cycle(p, 1)), 0.004 * np.cos(c), -0.006 + 0 * c), 1)
        p.head[:, 0] += 0.08 * w
        a.elbow = np.array([0.8, -0.6, 0.3]) * w[:, None]
    else:  # from the top down the side of the head, and back up a little further out
        u = 0.5 - 0.5 * np.cos(c)
        top, deep = body.crown() - 0.029, body.mouth()[2] - 0.104
        low = body.at("upper_arm_r")[1] + 0.11 - body.at("head")[1]  # as far as the shoulder leaves room
        off = np.stack((-0.145 - 0.03 * np.sin(c), top - (top - low) * u, deep + 0 * u), 1)
        lift = ramp(np.minimum(w * 1.6, 1))[:, None]  # hanging, the hand points the opposite way: it comes round by way of ahead
        a.way, a.up = np.array([0.3, -0.5, 0.8]) * (1 - lift) + np.array([0.40, 0.65, -0.65]) * lift, np.tile([-0.8, 0.55, 0.25], (p.n, 1))
        a.elbow = np.array([0.9, -0.3, 0.4]) * w[:, None]
        p.head[:, 2] += 0.14 * w
    a.near = [("head", off, w)]
    return p


@rule("drink", "Drink", what="drink")
@rule("eat_apple", "Eat an apple", what="eat", stays=5.0)
def snack(body, fps, stays=6.0, what="drink"):
    p, w = lasting(body, fps, stays)
    drink = what == "drink"
    lift = once(p, (0, 0), (0.14, 0), (0.36, 1), (0.56, 1), (0.80, 0)) if drink else once(p, (0, 0), (0.22, 1), (0.34, 1), (0.60, 0))
    rest = np.array([-0.15, 1.05, 0.33]) * p.size
    to_mouth(p, "r", w, lift, rest, (0.45, 0.15, 0.9), (-0.9, 0.3, 0.1), 0.6, drinks if drink else bites)
    sip = once(p, (0, 0), (0.32, 0), (0.42, 1), (0.52, 1), (0.62, 0)) if drink else 0 * lift
    p.head[:, 0] += w * ((0.0 if drink else 0.012) * np.sin(cycle(p, 11)) * (1 - lift) - 0.26 * sip)
    return p


LONG = 1.405  # metres from the floor to the upper hand, along a broom or a mop


@rule("broom_sweep", "Sweep the floor", x=0.26, z=0.05, lean=0.02)
@rule("mop_floor", "Mop the floor", x=0.30, z=0.10, lean=0.03, times=2)
@rule("vacuum_clean", "Vacuum", x=0.05, z=0.24, lean=0.20, times=2, one=True)
def stick(body, fps, stays=4.0, x=0.26, z=0.05, times=3, lean=0.02, one=False):
    """both hands on a long handle, or one on that of the vacuum cleaner"""
    p, w = lasting(body, fps, stays)
    k, c = body.arm("l") / 0.481, cycle(p, times)  # by the arms: with long legs and usual arms one would have to bend down to the stick
    if one:
        go = np.stack((x * np.sin(c), 0.02 * np.cos(2 * c), z * np.cos(c)), 1) * k
        hold(p, "r", np.array([-0.22 * k, body.shoulder - 0.40 * k, 0.36 * k]) + go, (0.25, -0.25, 1), (-0.9, 0.5, 0.1), w, 0.68)
    else:  # one stick runs through both hands down to the floor, so they are where it is
        # the upper hand is below the breastbone, so the face stays free. Somebody tall takes the stick at its end all the same
        high = min(body.shoulder - 0.22 * k, 0.88 * LONG)
        top = np.array([0.09 * k, high, 0.30 * k]) + np.stack((0.30 * x * np.sin(c), 0.015 * np.cos(2 * c), 0.4 * z * np.cos(c)), 1) * k
        out = np.sqrt(LONG**2 - top[:, 1] ** 2)  # how far its lower end is from below its upper one
        side = -0.62 + 1.9 * x * np.sin(c)  # which way it goes: ahead and to the right, and to and fro
        foot = top * [1, 0, 1] + np.stack((np.sin(side), 0 * side, np.cos(side)), 1) * out[:, None]
        stick = (top - foot) / LONG
        way, up = held_along("l", END[1], (1, 0, 0), stick, (-0.75, 0.1, 0.7))
        hold(p, "l", palm_for(body, "l", top, END[0], way, up), way, up, w, 0.68)
        way, up = held_along("r", STICK[1], (1, 0, 0), stick, (0.5, -0.2, 0.9))
        hold(p, "r", palm_for(body, "r", top - stick * (0.28 + 0.4 * z * np.cos(c))[:, None] * k, STICK[0], way, up), way, up, w, 0.68)
        for s, out in (("l", [1.0, -0.15, 0.1]), ("r", [1.0, -0.45, 0.1])):  # the elbows stay beside the body when the stick comes close
            p.arms[s].elbow = np.array(out) * w[:, None]
    p.pelvis[:, 0] += lean * 0.5 * w
    p.trunk[:, 0] += lean * w * (1 + 0.5 * z / 0.24 * np.cos(c))
    p.trunk[:, 1] += 0.42 * w * np.sin(c) * x / 0.26
    p.hips[:, 0] += 0.035 * w * np.sin(c) * x / 0.26
    p.hips[:, 2] += 0.05 * w * np.cos(c) * z / 0.24
    p.legs["l"].at[:, 2], p.legs["r"].at[:, 2] = 0.0, 0.0
    looks_at(p, (0, 0, 1.0) if one else foot.mean(0) + 0.7 * (foot - foot.mean(0)), w)
    return p


@rule("mirror_look", "Look in the mirror", what="mirror")
@rule("window_look", "Look out of the window", what="window")
@rule("breathe", "Breathe deeply", what="breathe", stays=8.0)
@rule("pose_hip", "Hands on the hips", what="hips")
@rule("dress_smooth", "Smooth the clothes", what="smooth", stays=4.0)
@rule("fan_self", "Fan oneself", what="fan", stays=4.0)
@rule("rail_lean", "Lean on the railing", what="rail")
@rule("carry", "Hold a box", what="box", stays=4.0)
def stay(body, fps, stays=6.0, what="mirror", touch=(0, 1.05, 0.29)):
    p, w = lasting(body, fps, stays)
    k, c = p.size, cycle(p, 1)
    if what == "mirror":
        p.head[:, 1] += w * once(p, (0, 0), (0.2, 0.42), (0.38, 0.42), (0.58, -0.40), (0.80, -0.40))
        p.trunk[:, 1] += 0.10 * w * np.sin(c)
        p.head[:, 2] += 0.08 * w * np.sin(c)
    elif what == "window":
        p.head[:, 1] += w * once(p, (0, 0), (0.3, 0.35), (0.55, 0.30), (0.8, -0.20))
        p.legs["l"].load, p.legs["r"].load = 0.5 + 0.25 * w, 0.5 - 0.25 * w
        p.pelvis[:, 2], p.trunk[:, 2] = p.pelvis[:, 2] + 0.05 * w, p.trunk[:, 2] - 0.07 * w
    elif what == "breathe":
        u = (0.5 - 0.5 * np.cos(cycle(p, 2))) * w
        for s in SIDES:
            p.arms[s].v = p.arms[s].v + (np.array([0.66, -0.62, 0.02]) - p.arms[s].v) * u[:, None]
            p.arms[s].twist = 0.8 * u
        p.trunk[:, 0] -= 0.13 * u
        p.head[:, 0] -= 0.16 * u
    elif what == "hips":
        for s in SIDES:
            a = p.arms[s]
            hold(p, s, (0, 1, 0), (-WAY[s] * 0.35, -0.55, 0.75), (WAY[s], 0.3, 0.2), w, 0.3)
            a.near = [("hips", beside_hips(body, s), w)]
            a.elbow = np.array([1.0, 0.1, -0.35]) * w[:, None]
        p.pelvis[:, 2] += 0.08 * w
        p.trunk[:, 2] -= 0.10 * w
        p.legs["l"].load, p.legs["r"].load = 0.5 + 0.28 * w, 0.5 - 0.28 * w
        p.head[:, 1] += 0.2 * w * np.sin(c)
    elif what == "smooth":
        u = 0.5 - 0.5 * np.cos(cycle(p, 2))
        for s in SIDES:
            a = p.arms[s]
            hold(p, s, (0, 1, 0), (-WAY[s] * 0.2, -0.95, 0.25), (WAY[s] * 0.7, 0, 0.7), w, 0.1)
            high = body.trunk(0.307) - body.at("hips")[1]
            a.near = [("hips", np.stack((WAY[s] * (0.13 + 0.03 * u), high - 0.30 * u, 0.11 - 0.03 * u), 1), w)]
            a.elbow = np.array([0.9, 0.0, -0.45]) * w[:, None]
        p.head[:, 0] += w * (0.30 + 0.08 * u)
        p.trunk[:, 0] += 0.06 * w * u
    elif what == "fan":
        f = np.sin(cycle(p, 9))
        hold(p, "r", (0, 1, 0.3), (0.35, 0.9, 0.1), (0, 0.1, 1), w, 0.4)
        a = p.arms["r"]
        a.near = [("head", body.mouth() + np.stack((-0.10 + 0.05 * f, -0.03 + 0 * f, 0.15 + 0.02 * f), 1), w)]
        a.elbow = np.array([0.7, -0.8, 0.2]) * w[:, None]
        p.head[:, 0] -= 0.08 * w
    elif what == "rail":
        for s in SIDES:
            hold(p, s, np.asarray(touch) + [WAY[s] * 0.24 * k, 0.015, 0], (WAY[s] * 0.15, 0, 1), FLAT, w, 0.55)
            p.works(s, touch, *p.parts["loop"])
        p.pelvis[:, 0] += 0.16 * w
        p.trunk[:, 0] += 0.14 * w
        p.head[:, 0] -= 0.22 * w
        p.head[:, 1] += 0.35 * w * np.sin(c)
    else:
        for s in SIDES:
            way, up = (0, 0.1, 1), (WAY[s], 0, 0)  # flat against the sides of a box that is 30 cm wide, whoever carries it
            hold(p, s, palm_for(body, s, (WAY[s] * 0.15, 1.02 * k, 0.12 + 0.24 * k), OPEN, way, up), way, up, w, 0.1)
        p.trunk[:, 0] -= 0.06 * w
        p.legs["l"].load, p.legs["r"].load = 0.5 + 0.12 * w * np.sin(c), 0.5 - 0.12 * w * np.sin(c)
    return p
