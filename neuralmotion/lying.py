"""Lying down on a bed, a sofa or in a bath, what one does there, and getting up; sitting on the floor. See rules.py.

`seat` is where the lowest point of the hips lies in the end: x, y, z in metres from the spot between the feet, x to the left. The head
comes to lie on the left; for a bed that is the other way round there is `mirror`."""

import numpy as np

from .body import SIDES, WAY
from .puppet import RELAXED, Puppet
from .rules import hang, rule
from .seats import hold, once, place, step
from .turns import ramp

FLAT = np.pi / 2


def free(p, s, w, *keys):
    """a leg in the air or lying: (second, where the ankle is from the hip, as the hips see it: outwards, up, ahead, in leg lengths)"""
    g = p.legs[s]
    g.free, g.v = np.asarray(w, float), p.key(*keys)


@rule("bed_sleep", "Sleep", what="sleep")
@rule("sleep_stretch", "Stretch in bed", what="stretch")
@rule("sleep_side", "Sleep on the side", what="side")
@rule("bed_read", "Read in bed", what="read", prop=0.55, stays=8.0)
@rule("blanket_up", "Pull up the blanket", what="cover", stays=7.0)
@rule("blanket_off", "Throw the blanket off", what="uncover", stays=7.0)
@rule("sofa_lie", "Lie on the sofa", at=(0.30, 0.43, -0.59), what="behind", prop=0.12)
def lie(body, fps, seat=None, at=(0.19, 0.52, -0.68), what="sleep", prop=0.06, coming=6.0, stays=6.0, going=5.6):
    """prop: how far the back is raised by a pillow, or by the end of the bath, in radians"""
    spot = place(at if seat is None else seat, at)
    p = Puppet(body, coming + stays + going, fps)
    a, b, k, end = coming, coming + stays, p.size, p.seconds
    p.parts = {"in": [0, a], "loop": [a, b], "out": [b, end]}
    edge = min(-0.44 * k, spot[2] + 0.12)  # one sits down on the edge first
    # 1.6 s: sits; 1.9 to 3.6 s: legs up, turning to the side; to 5.4 s: back down
    sits = p.key((0, 0.15, 0), (1.75, end - 1.75, 1), (end - 0.4, 0))
    turn = p.key((0, 2.2, 0), (3.9, b + 1.3, 1), (b + 3.0, 0))
    down = p.key((0, 2.3, 0), (5.2, b + 0.35, 1), (b + 2.9, 0))
    p.balance = 1 - p.key((0, 0.15, 0), (1.6, end - 1.6, 1), (end - 0.45, 0))
    p.hips[:, 0] = spot[0] * turn
    p.hips[:, 2] = edge * sits + (spot[2] - edge) * turn - body.at("hips")[2] * sits
    p.hips[:, 1] = -(body.stands - spot[1] - 0.10 * k) * sits
    p.face = -FLAT * turn
    dip = p.key((0, 0.1, 0), (0.85, 0.95, 1), (1.7, 0)) + p.key((0, end - 1.75, 0), (end - 1.05, end - 0.95, 1), (end - 0.4, 0))
    p.pelvis[:, 0] = 0.52 * dip - (FLAT - 0.35 * prop) * down
    p.trunk[:, 0] = 0.38 * dip + 0.65 * prop * down + 0.45 * np.sin(np.pi * down) ** 2
    p.head[:, 0] = -0.40 * dip + 0.10 * down + 0.55 * np.sin(np.pi * down) ** 2
    sat = p.key((0, 0.9, 0), (1.75, end - 1.7, 1), (end - 0.95, 0))
    p.rests = [("seat", spot[1], sat)]
    p.alive(0.25, max(1, round(stays / 3)))
    p.hips[:, 0] -= (p.hips[:, 0] - spot[0]) * down  # what lies does not sway
    p.hips[:, 2] -= (p.hips[:, 2] - spot[2] + body.at("hips")[2]) * down
    raised = [0.03, -0.55, 0.52]
    for n, s in enumerate("lr"):  # the right leg goes first and comes last
        late = 0.18 * (s == "l")
        w = p.key((0, 1.75 + late, 0), (2.25 + late, b + 3.0 - late, 1), (b + 3.6 - late, 0))
        flat, up = [0.075 + 0.02 * n, -0.985, 0.04 * k], np.array([0.04, -0.30, 0.62])
        free(
            p,
            s,
            w,
            (0, raised),
            (1.9 + late, raised),
            (2.9 + late, 3.3 + late, up),
            (4.9 + late, b + 0.2, flat),
            (b + 1.6, b + 2.2, up),
            (b + 3.2 - late, raised),
        )
        ankle = body.ankle(s)  # the feet are over the edge before the body turns
        p.legs[s].least = p.key((0, 1.75 + late, ankle), (2.55 + late, b + 2.7 - late, spot[1] + 0.055 * k), (b + 3.5 - late, ankle))
        p.legs[s].point = p.key((0, 0.15), (2.0, 0.25), (4.6, b, 0.55), (b + 2.6, 0.15))
        p.legs[s].knee[:] = [0.22, 0, 1]
        arm = p.arms[s]
        arm.heavy = 0.9 * (1 - turn[:, None])
        arm.v = hang(body, 0.06 + 0.42 * dip + 0.25 * np.sin(np.pi * down) ** 2, 0.30, 0.16 + 0.10 * down)
        arm.lap = p.key((0, 1.1, 0), (1.65, 1.75, 1), (2.35, 0)) + p.key((0, b + 3.2, 0), (b + 3.8, end - 1.5, 1), (end - 0.9, 0))
    away = max(0.0, -edge - 0.44 * k)  # half a step back first, or short legs would not reach the floor
    for s in SIDES:
        step(p, s, 0.25 + 0.32 * (s == "l"), -away)
        step(p, s, end - 1.07 + 0.38 * (s == "r"), away)
    p.about["seat"], p.about["lie"] = [round(float(x), 3) for x in spot], "left"
    # an elbow and a hand hold the trunk on the way down and up
    prop_up = p.key((0, 2.20, 0), (3.2, 3.9, 1), (4.9, 0)) + p.key((0, b + 0.5, 0), (b + 1.4, b + 2.0, 1), (b + 3.1, 0))
    a_ = p.arms["l"]
    x = spot[0] - 0.5 * (spot[0] - np.clip(spot[0], -0.44, 0.44))  # far across the bed: within reach while the body is still on its way
    a_.goal[:], a_.on = np.array([x + 0.13 * k, spot[1] + 0.03, spot[2] + 0.31 * k]), prop_up
    p.leans = False
    ACTS[what](p, p.key((0, a - 1.3, 0), (a - 0.1, b + 0.05, 1), (b + 1.1, 0)), spot, down)
    return p


ACTS = {}


def act(name):
    def add(f):
        ACTS[name] = f
        return f

    return add


@act("sleep")
def sleep(p, w, spot, down):
    """on the back, one hand on the belly"""
    p.head[:, 1] += w * (0.22 + 0.03 * p.wave(1))
    a = p.arms["r"]
    hold(p, "r", spot, [0.95, -0.25, 0.1], [0, 0.15, 1], w, 0.25)
    a.near = [("spine", p.body.front("spine", -0.03, 0.20) + np.outer(p.wave(2), [0, 0, 0.004]), w)]
    a.elbow = np.array([1.0, -0.3, -0.3]) * w[:, None]
    p.arms["l"].v = p.arms["l"].v + (np.array([0.42, -0.86, 0.02]) - p.arms["l"].v) * w[:, None]
    p.legs["l"].v[:] += np.outer(w, [0.05, 0.02, 0.03])


@act("stretch")
def _(p, w, spot, down):
    u = w * once(p, (0, 0), (0.10, 0), (0.38, 1), (0.58, 1), (0.86, 0))
    for s in SIDES:
        a = p.arms[s]
        a.v = a.v + (np.array([0.42, -0.86, 0.02]) - a.v) * w[:, None]
        a.v = a.v + (np.array([0.42, 0.82, 0.10]) - a.v) * u[:, None]
        a.grip = RELAXED + 0.4 * u
        p.legs[s].point += 0.45 * u
    p.trunk[:, 0] -= 0.14 * u
    p.head[:, 0] -= 0.12 * u
    p.head[:, 1] += 0.2 * w * once(p, (0, 0), (0.3, 1), (0.7, -1))


@act("side")
def _(p, w, spot, down):
    """rolls on the left side; the upper leg is drawn up and lies before the lower one"""
    a, b = p.parts["loop"]
    roll = p.key((0, a - 1.5, 0), (a - 0.05, b, 1), (b + 1.0, 0))
    p.roll = FLAT * 0.94 * roll
    for s in SIDES:
        g = p.legs[s]
        low = s == "l"
        g.v = g.v + (np.array([-0.02 if low else -0.20, -0.80 if low else -0.52, 0.16 if low else 0.50]) - g.v) * roll[:, None]
        g.knee[:, 0] = 0.22 * (1 - roll) + (0.02 if low else -0.10) * roll
        arm = p.arms[s]
        arm.v = arm.v + (np.array([0.0 if low else 0.02, 0.10 if low else -0.36, 0.78 if low else 0.70]) - arm.v) * roll[:, None]
        arm.elbow = np.array([0.1, -0.9, 0.2]) * roll[:, None]
    p.head[:, 0] += 0.22 * w
    p.head[:, 2] -= 0.16 * roll
    p.trunk[:, 0] += 0.20 * roll


@act("behind")
def _(p, w, spot, down):
    """the hands on the belly, one knee up"""
    for s in SIDES:
        a = p.arms[s]
        hold(p, s, a.goal.copy(), [-WAY[s] * 0.95, -0.2, 0.1], [0, 0.15, 1], w, 0.25)
        at = p.body.front("spine", WAY[s] * 0.045, 0.20 if s == "l" else 0.08)
        a.near = [("spine", at + np.outer(p.wave(2), [0, 0, 0.004]), w)]
        a.elbow = np.array([1.0, -0.3, -0.3]) * w[:, None]
    g = p.legs["r"]
    g.v = g.v + (np.array([0.08, -0.72, 0.13]) - g.v) * w[:, None]
    g.knee[:, 0] = 0.22 - 0.1 * w
    g.point = g.point + (0.75 - g.point) * w
    p.head[:, 1] += 0.12 * w * p.wave(1)
    p.head[:, 0] += 0.12 * w


@act("read")
def _(p, w, spot, down):
    line = once(p, (0, 1), (0.42, -1), (0.52, 1), (0.94, -1))
    for s in SIDES:
        a = p.arms[s]
        hold(p, s, a.goal.copy(), [WAY[s] * -0.35, 0.95, 0.1], [WAY[s] * 0.45, 0.35, 0.9], w, 0.3)
        a.near = [("chest", p.body.front("chest", WAY[s] * 0.0895, 0.45, 0.19), w)]
        a.firm = True
        a.elbow = np.array([0.55, -0.85, 0.1]) * w[:, None]
    p.head[:, 0] += 0.46 * w
    p.head[:, 1] += 0.05 * w * line


def blanket(p, w, low, high, u):
    """both hands hold the edge of a blanket on the body: at `low` of the belly, or, as far as u says, at `high` of the chest"""
    for s in SIDES:
        a = p.arms[s]
        hold(p, s, a.goal.copy(), [-WAY[s] * 0.75, 0.30, 0.15], [0, 0.10, 1], w, 0.78)
        a.near = [
            ("spine", p.body.front("spine", WAY[s] * 0.155, low, 0.045), w),
            ("chest", p.body.front("chest", WAY[s] * 0.155, high, 0.045), w * u),
        ]
        a.elbow = np.array([1.0, -0.5, -0.2]) * w[:, None]


@act("cover")
def _(p, w, spot, down):
    """pulls it from the belly up to the chest; there it lies a while, then the hands go down for the next time"""
    u = once(p, (0, 0), (0.26, 1), (0.80, 1), (0.97, 0))
    blanket(p, w, 0.06, 0.62, u)
    p.head[:, 0] += w * (0.10 + 0.14 * once(p, (0, 1), (0.25, 0.6), (0.45, 0), (0.8, 0), (0.95, 1)))
    p.head[:, 1] += 0.06 * w * p.wave(1)


@act("uncover")
def _(p, w, spot, down):
    """pushes it down from the chest with both hands, and a knee helps"""
    u = once(p, (0, 1), (0.05, 1), (0.23, 0), (0.70, 0), (0.92, 1))
    blanket(p, w, 0.02, 0.60, u)
    kick = w * once(p, (0, 0), (0.18, 1), (0.42, 0), (0.95, 0))
    g = p.legs["r"]
    g.v = g.v + (np.array([0.08, -0.78, 0.16]) - g.v) * kick[:, None]
    p.head[:, 0] += w * (0.08 + 0.18 * once(p, (0, 0.6), (0.2, 1), (0.45, 0), (0.75, 0)))


# ---- on the floor ----
@rule("floor_sit", "Sit on the floor", what="rest")
@rule("floor_calm", "Sit still on the floor", what="calm", stays=8.0)
@rule("bath_lie", "Lie in the bath", what="bath", at=(0, 0.0, -0.25), stays=8.0)
def floor(body, fps, seat=None, at=(0, 0.0, -0.10), what="rest", coming=4.4, stays=6.0, going=4.2):
    """half a step ahead, down into a squat, the hands take the weight, and then the legs are crossed; up again the same way.
    In a bath the hands are on its edges and the legs are stretched. There the person stands with the back to the end it leans on"""
    spot, bath = place(at if seat is None else seat, at), what == "bath"
    if not bath:  # there is room on a floor: one stands where the legs need it, and about["seat"] says so
        spot = np.array([0, spot[1], at[2]])
    slower = max(1, body.tall / 0.88)  # long legs have a longer way down
    p = Puppet(body, coming + stays + going, fps * slower)
    a, b, k, end = coming, coming + stays, p.size, p.seconds
    p.parts = {"in": [0, a], "loop": [a, b], "out": [b, end]}
    down = p.key((0, 0.70, 0), (2.65, end - 2.55, 1), (end - 0.65, 0))
    p.hips[:, 1] = -(body.stands - spot[1] - 0.10 * k) * down
    p.hips[:, 2] = (spot[2] - body.at("hips")[2]) * down
    late = np.clip((down - 0.45) / 0.55 if bath else (down - 0.35) / 0.65, 0, 1)
    p.balance = 1 - ramp(late)
    p.rests = [("ground", spot[1], ramp(np.clip((down - 0.75) / 0.25 if bath else (down - 0.6) / 0.4, 0, 1)))]
    mid = np.sin(np.pi * down) ** 2
    crossed = p.key((0, 2.6, 0), (3.6, b + 0.65, 1), (b + 1.65, 0))
    p.pelvis[:, 0] = 0.12 * mid - 0.12 * (down - crossed)
    p.trunk[:, 0] = 0.70 * mid + 0.14 * down
    p.head[:, 0] = -0.40 * mid
    p.alive(0.3, max(1, round(stays / 4)))
    for s in SIDES:
        g, arm = p.legs[s], p.arms[s]
        ankle = body.ankle("l")
        step(p, s, 0.28 if s == "l" else 0.66, 0.34 * k, 0.45 * k)
        step(p, s, end - 1.12 if s == "l" else end - 0.74, -0.34 * k, 0.45 * k)
        g.pitch = g.pitch + 0.35 * mid
        w = crossed if s == "r" else p.key((0, 3.15, 0), (4.25, b + 0.1, 1), (b + 1.1, 0))
        g.free = ramp(np.clip(w * 2.5, 0, 1))
        flat = np.array([0.0, (ankle - spot[1] - 0.09 * k) / body.leg(s), (0.34 * k + body.at("foot_l")[2] - spot[2]) / body.leg(s)])
        over = np.array([-0.27, -0.035, 0.54]) if s == "l" else np.array([-0.24, -0.035, 0.325])
        if bath:
            over, flat[0] = np.array([0.07, -0.05, 0.93]), 0.02
        g.v = flat + (over - flat) * w[:, None]
        if s == "r" and not bath:  # the lower foot goes round behind the other shin, not through it
            g.v = g.v + np.outer(4 * w * (1 - w), [0, -0.03, -0.08])
        g.least = spot[1] + (0.095 if bath else 0.075) * k * ramp(np.minimum(w * (6 if bath else 4), 1)) + 1e-3
        g.knee = np.array([0.14, 0, 1.0]) + (np.array([0.58, 0, 0.80]) - [0.14, 0, 1.0]) * w[:, None] * (not bath)
        g.yaw = g.yaw + 0.2 * mid
        g.point = 0.10 + 0.50 * w
        arm.heavy = 0.9
        arm.v = hang(body, 0.06 + 0.15 * mid, 0.30 + 0.2 * mid, 0.20)
        on = p.key((0, 1.5, 0), (2.4, end - 2.35, 1), (end - 1.5, 0))  # first the floor, then the knees
        knee = p.key((0, 3.2, 0), (a - 0.1, b + 0.05, 1), (b + 0.75, 0))
        hold(p, s, [WAY[s] * 0.32 * k, spot[1] + 0.04, spot[2] - 0.16 * k], [WAY[s] * 0.75, -0.1, 0.6], [0, 1, 0], on, 0.12)
        arm.near = [(f"shin_{s}", (0, 0.085 * k, 0.055 * k), knee)]
        if bath:
            arm.goal[:] = np.array([WAY[s] * 0.34, spot[1] / k + 0.38, spot[2] / k + 0.22]) * k
            arm.near = [(f"thigh_{s}", (WAY[s] * 0.02 * k, -0.26 * k, 0.11 * k), knee)]
            arm.elbow = np.array([0.25, -0.35, -0.9]) * np.maximum(on, knee)[:, None]
            arm.way = arm.way + (np.array([-0.1 * WAY[s], -0.3, 1]) - arm.way) * knee[:, None]  # along the leg, not into the side of the tub
        if what == "calm":  # the backs of the hands on the knees
            arm.up = np.stack((WAY[s] * np.sin(np.pi * knee), np.cos(np.pi * knee), 0 * knee), 1)
    p.leans = False
    p.about["seat"] = [round(float(x), 3) for x in spot]
    calm = p.key((0, a - 1.2, 0), (a, b, 1), (b + 1.0, 0))
    if what == "calm":
        p.trunk[:, 0] -= calm * (0.12 + 0.02 * p.wave(3))
    elif bath:
        back_ = p.key((0, 3.2, 0), (a, b, 1), (b + 1.1, 0))
        p.pelvis[:, 0] -= 0.62 * back_
        co, si = np.cos(0.62 * back_), np.sin(-0.62 * back_)
        for g in p.legs.values():  # the hips lean back, the legs stay down
            g.v = np.stack((g.v[:, 0], co * g.v[:, 1] + si * g.v[:, 2], co * g.v[:, 2] - si * g.v[:, 1]), 1)
        p.trunk[:, 0] -= 0.05 * back_
        p.head[:, 0] -= 0.05 * back_
        p.head[:, 1] += 0.10 * calm * p.wave(1)
    else:
        p.head[:, 1] += calm * 0.35 * once(p, (0, 0), (0.25, 1), (0.45, 1), (0.7, -0.8), (0.88, -0.8))
    p.fps, p.seconds, p.parts = fps, p.seconds * slower, {n: [t * slower for t in part] for n, part in p.parts.items()}
    return p
