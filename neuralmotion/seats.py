"""Sitting down, what one does there, and getting up again; lying down. More of the movements made by rules, see rules.py.

All of them have three parts: "in" ends when the person sits, "loop" goes round as long as one likes, "out" ends standing where it began.
`seat` is where the lowest point of the hips comes to lie: x, y, z in metres from the spot between the feet, or only its height."""

import numpy as np

from .body import SIDES, WAY
from .grips import NECK, PEN, drinks, held_along, palm_for
from .puppet import RELAXED, Puppet
from .rules import hang, rule
from .turns import ramp, soft

ACTS = {}


def act(name):
    def add(f):
        ACTS[name] = f
        return f

    return add


def place(seat, usual):
    seat = np.atleast_1d(np.asarray(seat, float))
    return seat if len(seat) == 3 else np.array([usual[0], seat[0], usual[2]])


# ---- sitting ----
SOFA, CHAIR, BED = (0, 0.43, -0.64), (0, 0.46, -0.45), (0, 0.52, -0.56)


@rule("chair_sit", "Sit on a chair", at=CHAIR)
@rule("toilet_sit", "Sit on the toilet", at=(0, 0.42, -0.42), lean=0.12)
@rule("edge_sit", "Sit on the edge of the bath", at=(0, 0.55, -0.31), what="edge")
@rule("bed_sit", "Sit on the bed", at=BED, what="edge")
@rule("bench_shoes", "Put on shoes", at=(0, 0.46, -0.41), what="shoes", stays=5.0)
@rule("chair_eat", "Eat at the table", at=CHAIR, what="eat", stays=8.0)
@rule("chair_drink", "Drink at the table", at=CHAIR, what="drink")
@rule("desk_study", "Study", at=CHAIR, what="study", stays=8.0)
@rule("desk_write", "Write", at=CHAIR, what="write")
@rule("desk_type", "Type", at=CHAIR, what="type")
@rule("desk_think", "Think", at=CHAIR, what="think")
@rule("desk_yawn", "Yawn and stretch", at=CHAIR, what="yawn")
@rule("sofa_sit", "Sit on the sofa", at=SOFA, lean=-0.22)
@rule("sofa_look", "Look around on the sofa", at=SOFA, lean=-0.12, what="look")
@rule("sofa_tv", "Watch television", at=SOFA, lean=-0.26, what="watch")
@rule("tv_remote", "Change the channel", at=SOFA, lean=-0.20, what="remote")
@rule("sofa_read", "Read on the sofa", at=SOFA, lean=-0.18, what="read", stays=8.0)
@rule("sofa_phone", "Look at the phone", at=SOFA, lean=-0.18, what="phone")
@rule("sofa_drink", "Drink on the sofa", at=SOFA, lean=-0.10, what="drink")
@rule("sofa_laugh", "Laugh on the sofa", at=SOFA, lean=-0.10, what="laugh")
@rule("sofa_wave", "Wave from the sofa", at=SOFA, lean=-0.10, what="wave")
@rule("cushion_hug", "Hug a cushion", at=SOFA, lean=-0.18, what="hug")
@rule("ukulele_play", "Play the ukulele", at=SOFA, lean=-0.05, what="strum", stays=4.8)
def sit(body, fps, seat=None, touch=None, at=CHAIR, what="rest", lean=0.0, coming=3.2, stays=6.0, going=2.8):
    """touch: where the hand works, for acts at a table; lean: how far the back is bent forwards while sitting"""
    spot = place(at if seat is None else seat, at)
    p = Puppet(body, coming + stays + going, fps)
    a, b = coming, coming + stays
    p.parts = {"in": [0, a], "loop": [a, b], "out": [b, p.seconds]}
    k = p.size
    away = max(0.0, -spot[2] - 0.47 * k)
    away = away if away > 0.05 else 0.0
    wait = 0.60 if away else 0.0
    down = p.key((0, 0.15 + wait, 0), (a - 0.9, b + 0.30, 1), (p.seconds - 0.45 - wait, 0))
    rest = p.key((0, 0.9, 0), (a - 0.85, b + 0.35, 1), (b + 1.15, 0))
    there = p.key((0, a - 1.5, 0), (a - 0.1, b + 0.05, 1), (b + 1.1, 0))  # leaning, hands
    p.hips[:, 0], p.hips[:, 2] = (
        spot[0] * down,
        spot[2] * p.key((0, 0.1 + wait, 0), (a - 0.95, b + 0.45, 1), (p.seconds - 0.4 - wait, 0)) - body.at("hips")[2] * down,
    )
    p.hips[:, 1] = -(body.stands - spot[1] - 0.10 * k) * down
    p.balance = 1 - p.key((0, 0.15 + wait, 0), (a - 1.1, b + 0.55, 1), (p.seconds - 0.5 - wait, 0))
    p.rests = [("seat", spot[1], rest)]
    # the trunk goes forwards while the weight is on the feet and not yet, or no longer, on the seat
    dip = p.key((0, 0.1 + wait, 0), (0.52 * a, 0.58 * a, 1), (a - 0.65, 0)) + p.key(
        (0, b + 0.05, 0), (b + 0.65, b + 0.80, 1), (p.seconds - 0.5 - wait, 0)
    )
    bent = lean * (there if lean < 0 else p.key((0, a - 0.9, 0), (a - 0.1, b + 0.05, 1), (b + 0.5, 0)))
    p.pelvis[:, 0] = 0.52 * dip + 0.5 * bent
    p.trunk[:, 0] = 0.38 * dip + 0.5 * bent
    p.head[:, 0] = -0.42 * dip - 0.55 * bent
    p.alive(0.35, max(1, round(stays / 4)))
    for s in SIDES:
        g, h = p.arms[s], p.legs[s]
        g.v, g.heavy = hang(body, 0.06 + 0.42 * dip, 0.28 + 0.15 * dip, 0.13) + (g.v - g.v[0]), 0.9 * (1 - there[:, None])
        g.lap = there.copy()
        g.grip[:] = RELAXED
        if away:  # a step back to a deep seat, and forwards again in the end
            step(p, s, 0.25 + 0.32 * (s == "l"), -away)
            step(p, s, p.seconds - 1.07 + 0.38 * (s == "r"), away)
        h.knee[:] = [0.16, 0, 1]
    p.about["seat"] = [round(float(x), 3) for x in spot]
    ACTS[what](p, there, spot, touch)
    return p


def step(p, s, start, z, long=0.42, x=0.0):
    """one foot is lifted and put down somewhere else"""
    g, u = p.legs[s], np.clip((p.t - start) / long, 0, 1)
    g.at[:, 2] += z * ramp(u)
    g.at[:, 0] += x * ramp(u)
    g.at[:, 1] += 0.035 * p.size * np.sin(np.pi * u) ** 2
    g.pitch = g.pitch + 0.22 * np.sin(np.pi * u) ** 2
    g.load = np.maximum(g.load - 0.47 * soft(((u > 0) & (u < 1)).astype(float), 0.10 * p.fps), 0.03)  # the weight goes over before the foot leaves


def turn_of(p):
    """0 to 1 over the loop, and before and after it as if it went on"""
    a, b = p.parts["loop"]
    return (p.t - a) / (b - a)


def once(p, *keys):
    """a value that goes through the keys (phase, value) once a round, and is the same at both ends"""
    from .rules import round_

    a, b = p.parts["loop"]
    inside = (p.t >= a) & (p.t <= b)
    return np.where(inside, round_(np.clip(turn_of(p), 0, 1), *keys), round_(0.0, *keys))


def desk(p, spot, touch, high=0.75):
    """where the hands lie on a table in front of the seat. If that is to one side of it, the trunk turns there"""
    d = np.array(touch, float) if touch is not None else np.array([spot[0], high, spot[2] + 0.42 * p.size])
    a, b = p.parts["loop"]
    p.trunk[:, 1] += np.clip(np.arctan2(d[0] - spot[0], d[2] - spot[2]), -0.6, 0.6) * p.key((0, a - 1.3, 0), (a - 0.1, b + 0.05, 1), (b + 1.0, 0))
    return d


def looks_up(p, w):
    """the same, but over sooner: the head comes up before the back bends to get up, or the face would meet the hands"""
    b = p.parts["loop"][1]
    return w * p.key((0, b, 1), (b + 0.4, 0))


def on_table(p, d, hands="rl", thick=0.0):
    """these hands work on a table, or on something so thick that lies there"""
    for s in hands:
        p.works(s, d, *p.parts["loop"])
        p.arms[s].face = d + [0, thick, 0], [0, 1, 0]


def hold(p, s, at, way, up, w, grip=0.5):
    """a hand at a place of the room: at may change over time"""
    a = p.arms[s]
    a.goal[:] = at
    a.on, a.lap = 1 - (1 - a.on) * (1 - w), a.lap * (1 - w)
    a.way[:], a.up[:], a.held = way, up, 1 - (1 - a.held) * (1 - w)
    a.grip = RELAXED + (np.asarray(grip) - RELAXED) * w
    if not a.elbow.any():
        a.elbow = np.array([0.30, -0.80, -0.35]) * 0.3 * w[:, None]  # it hangs


@act("rest")
def _(p, w, spot, touch):
    p.head[:, 1] += 0.10 * w * p.wave(1, 0.2)


@act("look")
def _(p, w, spot, touch):
    turn = once(p, (0, 0), (0.18, 0.55), (0.34, 0.60), (0.52, 0.05), (0.68, -0.55), (0.86, -0.50))
    p.head[:, 1] += w * turn
    p.trunk[:, 1] += 0.15 * w * soft(turn, 5)
    p.head[:, 0] -= 0.06 * w * np.abs(turn)


@act("watch")
def _(p, w, spot, touch):
    p.head[:, 2] += 0.07 * w
    p.head[:, 0] += w * once(p, (0, 0), (0.5, 0.05), (0.62, -0.03), (0.75, 0.04))


@act("edge")
def _(p, w, spot, touch):
    """the hands on the edge beside the hips"""
    p.leans = False
    for s in SIDES:
        hold(p, s, [spot[0] + WAY[s] * 0.27 * p.size, spot[1] + 0.02, spot[2] + 0.05], [WAY[s] * 0.35, -0.75, 0.6], [WAY[s] * 0.2, 0.6, 0.8], w, 0.45)
    p.head[:, 1] += 0.18 * w * p.wave(1, 0.1)


@act("shoes")
def _(p, w, spot, touch):
    bent = w * once(p, (0, 0), (0.26, 1), (0.72, 1))
    first = w * once(p, (0, 0), (0.17, 1), (0.81, 1))  # the hands go down before the trunk follows
    p.pelvis[:, 0] += 0.50 * bent
    p.trunk[:, 0] += 0.72 * bent
    for s in SIDES:
        pull = 0.03 * np.sin(2 * np.pi * (7 * turn_of(p) + (0.5 if s == "r" else 0))) * bent
        a, foot = p.arms[s], p.body.at(f"foot_{s}")
        a.goal[:] = np.stack((foot[0] + WAY[s] * 0.075 * p.size + 0 * bent, 0.17 * p.size + pull, 0.065 * p.size + 0 * bent), 1)
        a.goal[:, 0] += WAY[s] * 0.8 * first * (1 - first)  # round the knee, not through it
        a.on, a.lap = first, a.lap * (1 - first)
        a.elbow = np.array([1.0, 0.1, 0.0]) * first[:, None]
        a.way[:], a.up[:], a.held = [0, -0.85, 0.5], [WAY[s], 0.2, 0.2], first
        a.grip = RELAXED + 0.35 * bent


@act("eat")
def _(p, w, spot, touch):
    d = desk(p, spot, touch)
    lift = once(p, (0, 0), (0.10, 0), (0.22, 1), (0.28, 1), (0.42, 0), (0.58, 0), (0.70, 1), (0.76, 1), (0.92, 0))
    to_mouth(p, "r", w, lift, d + [-0.10, 0.045, 0], [0.35, 0.35, 0.8], [-0.7, 0.6, 0], 0.6)
    hold(p, "l", d + [0.18, 0.03, -0.02], [-0.55, 0, 0.8], [0, 1, 0], w, 0.3)
    on_table(p, d)
    chew = np.sin(2 * np.pi * 10 * turn_of(p)) * (1 - lift)
    p.head[:, 0] += w * (0.24 - 0.10 * lift + 0.012 * chew)
    p.pelvis[:, 0] += 0.10 * w
    p.trunk[:, 0] += w * (0.10 + 0.05 * lift)


@act("drink")
def _(p, w, spot, touch):
    rest = np.array(touch, float) + [0, 0.05, 0] if touch is not None else spot + np.array([-0.16, 0.24, 0.34]) * p.size
    lift = once(p, (0, 0), (0.16, 0), (0.36, 1), (0.56, 1), (0.78, 0))
    sip = once(p, (0, 0), (0.34, 0), (0.42, 1), (0.52, 1), (0.60, 0))
    to_mouth(p, "r", w, lift, rest, [0.45, 0.15, 0.9], [-0.9, 0.3, 0.1], 0.62, drinks)
    p.head[:, 0] -= w * 0.24 * sip
    p.trunk[:, 0] -= w * 0.05 * sip


def to_mouth(p, s, w, lift, rest, way, up, grip=0.6, thing=None):
    """a hand that goes from its place to the mouth and back. lift: 0 to 1. thing: what it holds, drinks or bites of grips.py; then not the hand
    is at the lips, but the rim of the cup or the apple"""
    a, mouth = p.arms[s], p.body.mouth()
    hold(p, s, rest, way, up, w, grip)
    to, back = np.array([-WAY[s] * 0.75, 0.45, -0.15]), np.array([WAY[s] * 0.35, 0.15, 0.9])
    if thing:
        a.beside = thing(p.body, s, to, back)
    a.near = [("head", mouth + (0 if thing else np.array([WAY[s] * 0.045, -0.035, 0.055])), w * lift)]
    f = lift[:, None]
    a.way = a.way * (1 - f) + to * f
    a.up = a.up * (1 - f) + back * f
    a.elbow = np.array([0.55, -0.75, 0.25]) * (w * lift)[:, None]


@act("study")
def _(p, w, spot, touch):
    write(p, w, spot, touch, up=once(p, (0, 0), (0.60, 0), (0.70, 1), (0.88, 1), (0.98, 0)))


@act("write")
def write(p, w, spot, touch, up=0.0):
    d = desk(p, spot, touch)
    u = turn_of(p)
    line = once(p, (0, 0), (0.42, 1), (0.50, 0), (0.92, 1))  # two lines, and back to the left
    small = np.sin(2 * np.pi * 24 * u) * np.where((u > 0) & (u < 1), 1, 0) * (1 - up)
    # the pen is on the paper, and beside it the edge of the hand
    tip = d + np.stack((0.06 - 0.14 * line, 0.001 + 0.002 * np.abs(small) + 0.015 * up, 0.04 + 0.02 * np.cos(2 * np.pi * u) + 0.004 * small), 1)
    way, back = [0.55, -0.22, 0.80], [-0.42, 0.78, 0.46]
    hold(p, "r", palm_for(p.body, "r", tip, PEN, way, back), way, back, w, 0.55)
    hold(p, "l", d + [0.17, 0.02, -0.02], [-0.6, 0, 0.8], [0, 1, 0], w, 0.15)
    on_table(p, d)
    b = p.parts["loop"][1]
    push = p.key((0, b, 0), (b + 0.5, 1))  # who gets up leans over the hands: they go out and ahead, or the arms would be in the ribs
    for s in SIDES:
        p.arms[s].goal = p.arms[s].goal + np.outer(push, [WAY[s] * 0.10, 0, 0.05])
    p.head[:, 0] += looks_up(p, w) * (0.42 - 0.40 * up)
    p.head[:, 1] += w * (0.05 * (1 - line) - 0.05 + 0.22 * up)
    p.pelvis[:, 0] += 0.12 * w
    p.trunk[:, 0] += 0.16 * w * (1 - 0.5 * up)


@act("type")
def _(p, w, spot, touch):
    d, u = desk(p, spot, touch), turn_of(p)
    for s, late in (("l", 0.0), ("r", 0.37)):
        beat = np.sin(2 * np.pi * (15 * u + late)) * (0.6 + 0.4 * np.sin(2 * np.pi * (3 * u + late)))
        at = d + np.stack((WAY[s] * 0.10 + 0.012 * np.sin(2 * np.pi * (4 * u + late)), 0.055 + 0.004 * beat, -0.06 + 0 * u), 1)
        hold(p, s, at, [-WAY[s] * 0.30, -0.08, 1], [0, 1, 0], w, 0.34 + 0.07 * beat)
        on_table(p, d, s, 0.014)  # the keys
    p.head[:, 0] += 0.20 * w + 0.03 * w * p.wave(2)
    p.pelvis[:, 0] += 0.06 * w
    p.trunk[:, 0] += 0.08 * w


@act("think")
def _(p, w, spot, touch):
    d = desk(p, spot, touch)
    hold(p, "l", d + [0.10, 0.02, -0.05], [-0.9, 0, 0.35], [0, 1, 0], w, 0.2)
    on_table(p, d, "l")
    a = p.arms["r"]
    hold(p, "r", d + [-0.05, 0.3, -0.1], [0.45, 0.8, 0.1], [-0.4, -0.2, 1], w, 0.6)
    a.near = [("head", p.body.mouth() + [-0.02, -0.075, 0.035], w)]
    a.elbow = np.array([0.35, -0.9, 0.4]) * w[:, None]
    p.pelvis[:, 0] += 0.12 * w
    p.trunk[:, 0] += 0.20 * w
    look = once(p, (0, 0), (0.25, 1), (0.55, 1), (0.75, 0))
    p.head[:, 0] += w * (0.05 - 0.22 * look)
    p.head[:, 1] += 0.25 * w * look
    p.head[:, 2] += 0.05 * w


@act("yawn")
def _(p, w, spot, touch):
    u = once(p, (0, 0), (0.12, 0), (0.42, 1), (0.60, 1), (0.88, 0)) * w
    for s in SIDES:
        a = p.arms[s]
        a.lap = a.lap * (1 - ramp(u * 2.2))
        a.v = a.v + (np.array([0.50, 0.66, 0.05]) - a.v) * u[:, None]
        a.elbow = np.array([0.55, -0.30, -0.75]) * u[:, None]  # never where the hand is, or it would not know its side
        a.grip = RELAXED + 0.45 * u
    p.trunk[:, 0] -= 0.26 * u
    p.head[:, 0] -= 0.30 * u


@act("remote")
def _(p, w, spot, touch):
    press = once(p, (0, 0), (0.22, 0), (0.26, 1), (0.30, 0), (0.60, 0), (0.64, 1), (0.68, 0))
    at = spot + np.array([-0.13, 0.36, 0.40]) * p.size + np.outer(press, [0, -0.012, 0.015])
    hold(p, "r", at, [0.10, 0.05, 1], [-0.25, 0.95, 0], w, 0.5 + 0.12 * press)
    p.head[:, 0] += 0.03 * w


@act("read")
def _(p, w, spot, touch):
    page = once(p, (0, 0), (0.40, 0), (0.48, 1), (0.56, 0.6), (0.64, 0))
    line = once(p, (0, 1), (0.30, -1), (0.42, 1), (0.64, 1), (0.94, -1))
    base = spot + np.array([0, 0.34, 0.36]) * p.size
    hold(p, "l", base + [0.10, 0, 0], [-0.55, 0.45, 0.7], [0.75, -0.62, 0.25], w, 0.4)
    at = base + np.stack((-0.10 + 0.11 * page, 0.05 * np.sin(np.pi * page), 0.02 * page), 1)
    hold(p, "r", at, [0.55, 0.45, 0.7], [-0.75, -0.62, 0.25], w, 0.4 - 0.15 * page)
    p.head[:, 0] += 0.42 * w
    p.head[:, 1] += 0.05 * w * line


@act("phone")
def _(p, w, spot, touch):
    tap = np.sin(2 * np.pi * 9 * turn_of(p)) * np.clip(np.sin(2 * np.pi * turn_of(p)), 0, 1) ** 0.5
    hold(p, "r", spot + np.array([-0.05, 0.40, 0.30]) * p.size, [0.45, 0.75, 0.45], [-0.25, -0.55, 0.8], w, 0.45 + 0.05 * tap)
    p.head[:, 0] += 0.40 * looks_up(p, w) + 0.03 * w * p.wave(1)


@act("laugh")
def _(p, w, spot, touch):
    much = once(p, (0, 0.25), (0.14, 1), (0.55, 1), (0.85, 0.3)) * w
    shake = np.sin(2 * np.pi * round(4.6 * p.parts["loop"][1] - 4.6 * p.parts["loop"][0]) * turn_of(p))
    p.trunk[:, 0] += much * (0.10 + 0.035 * shake)
    p.pelvis[:, 0] += 0.06 * much
    p.head[:, 0] -= much * (0.26 + 0.05 * shake)
    p.head[:, 2] += 0.08 * much
    for s in SIDES:
        p.arms[s].v[:, 1] += 0.01 * much * shake
    a = p.arms["r"]
    a.near = [("chest", p.body.front("chest", -0.06, 0.45), much * 0.9)]
    a.lap = a.lap * (1 - np.clip(much, 0, 1))


@act("wave")
def _(p, w, spot, touch):
    from .rules import bent_arm

    s = "r"
    f = once(p, (0, 0), (0.06, 0), (0.22, 1), (0.74, 1), (0.92, 0)) * w
    sway = np.sin(2 * np.pi * 12 * turn_of(p)) * f
    a, upper = p.arms[s], np.array([0.80, -0.42, 0.42])
    v = bent_arm(p.body, upper, np.stack((0.22 + 0.34 * sway, 0.95 + 0 * f, 0.22 + 0 * f), 1))
    a.v, a.elbow = a.v + (v - a.v) * f[:, None], upper * f[:, None]
    a.lap = a.lap * (1 - ramp(f * 1.6))
    a.way, a.up[:], a.held = np.stack((WAY[s] * (0.10 + 0.4 * sway), 1 + 0 * f, 0.05 + 0 * f), 1), [0, 0, -1], f
    a.grip = RELAXED * (1 - 0.8 * f)


@act("hug")
def _(p, w, spot, touch):
    rock, (a_, b_) = 0.03 * p.wave(1), p.parts["loop"]
    # the lower hand comes last and goes first, or the forearms would meet
    when = dict(
        l=p.key((0, a_ - 1.6, 0), (a_ - 0.5, b_ + 0.15, 1), (b_ + 1.0, 0)), r=p.key((0, a_ - 1.0, 0), (a_ - 0.1, b_ + 0.02, 1), (b_ + 0.6, 0))
    )
    # the cushion lies against what stands out most, and is 9 cm thick
    ahead = max(p.body.front("spine", x, h)[2] for x in (-0.06, 0.06) for h in (0.1, 0.3, 0.5, 0.7)) + 0.08
    rises = p.key((0, b_, 0), (b_ + 0.35, b_ + 0.75, 1), (b_ + 1.3, 0))
    for s in SIDES:
        a, w = p.arms[s], when[s]
        hold(p, s, spot, [-WAY[s] * 0.95, 0.25, 0.1], [WAY[s] * 0.1, 0.1, 1], w, 0.35)
        at = p.body.front("spine", -WAY[s] * 0.06, 0.50 if s == "l" else 0.10)
        at[2] = ahead  # the hands lie on the cushion, not on the body, and one arm well above the other
        # comes and goes in an arc ahead of the body, a wider one while the chest leans forward to get up
        a.near = [("spine", at + np.outer((1 - w) * 0.16 * p.size + rises * 0.10, [0, 0, 1]), w)]
        a.elbow = np.array([1.0, -0.35, 0.15]) * w[:, None]
    w = when["r"]
    p.head[:, 2] += 0.16 * w
    p.head[:, 0] += 0.10 * w
    p.trunk[:, 2] += rock * w


@act("strum")
def _(p, w, spot, touch):
    beat = np.sin(2 * np.pi * 8 * turn_of(p))
    b = p.parts["loop"][1]
    along = np.outer(ramp((p.t - b) / 0.9), [0, 0.03, 0.34])  # who leans forwards to stand up takes it along
    middle = spot + (np.array([-0.05, 0.28, 0.27]) + along) * p.size
    at = middle + np.stack((0.01 * beat, 0.045 * beat, 0 * beat), 1) * p.size
    # the neck goes up to the left, between the thumb behind it and the fingers, which come from below and lie on the strings
    neck, front = np.array([0.82, 0.54, -0.20]), np.array([0.15, 0.12, 1.0])
    way, up = held_along("l", *NECK[1:], neck, front)
    hold(p, "l", palm_for(p.body, "l", middle - [0, 0, 0.03] + 0.30 * neck, NECK[0], way, up), way, up, w, 0.55 + 0.05 * p.wave(4))
    a, lift = p.arms["l"], ramp(np.minimum(w * 1.6, 1))[:, None]  # hanging, the hand points the opposite way: it comes round by way of ahead
    a.way, a.up = np.array([-0.2, 0.0, 1.0]) * (1 - lift) + way * lift, np.array([0.6, 0.8, 0.0]) * (1 - lift) + up * lift
    a.elbow = np.array([0.25, -0.8, -0.2]) * w[:, None]
    hold(p, "r", at, [0.85, -0.25, 0.2], [0.1, 0.2, 1], w, 0.45)
    p.arms["r"].elbow = np.array([0.8, -0.5, 0.0]) * w[:, None]
    p.head[:, 0] += w * (0.12 + 0.03 * np.sin(2 * np.pi * 4 * turn_of(p)))
    p.head[:, 1] += 0.15 * w
