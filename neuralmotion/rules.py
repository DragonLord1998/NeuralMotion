"""Movements made by rules: no recording, no model, nothing but numbers that say where feet, hips and hands go.

    make("walk", character, speed=1.2)
    make("chair_sit", character, seat=0.46)

They are made for the character that is given, so its feet stand still, its hands reach the handle and its seat lies on the chair. Places
are metres from the spot where it stands at the start, looking along +z: x to its left, y up. Names and heights are those of the flat in
NeuralHome."""

import inspect

import numpy as np
from scipy.interpolate import PchipInterpolator

from .body import SIDES, WAY, Body
from .puppet import RELAXED, Puppet
from .turns import course, ramp, soft, unit

MADE = {}  # name: (function, what it is called, options)
AHEAD, UPWARDS = (0, 0, 1), (0, 1, 0)


def rule(name, label, **options):
    def add(f):
        MADE[name] = f, label, options
        return f

    return add


def every():
    """{name: label} of all rules"""
    from . import linen, lying, seats, things  # noqa: F401 (they add their own to the list)

    return {k: v[1] for k, v in MADE.items()}


def make(name, character=None, fps=30, **options):
    """a movement of the list MADE for this character (the example character if none is given)"""
    from .figure import load

    every()
    if name not in MADE:
        raise ValueError(f"there is no rule for {name!r}, only for: {', '.join(sorted(MADE))}")
    f, label, usual = MADE[name]
    known = inspect.signature(f).parameters
    if wrong := [k for k in options if k not in known]:
        raise ValueError(f"{name} does not know {', '.join(wrong)}, only {', '.join(k for k in list(known)[2:])}")
    body = character if isinstance(character, Body) else Body(character if character is not None else load())
    p = f(body, fps, **{**usual, **options})
    p.name = name
    p.about = {"label": label, "origin": "made by rules, NeuralMotion", "licence": "CC0 1.0", **p.about}
    return p.motion()


# ---- arms as two angles ----
def hang(body, forwards, elbow=0.2, out=0.12):
    """the wrist of an arm that swings forwards by one angle and is bent by another"""
    a, b = body.long("upper_arm_l", "forearm_l"), body.long("forearm_l", "hand_l")
    f, e = np.broadcast_arrays(np.asarray(forwards, float), elbow)
    out = np.broadcast_to(out, f.shape)
    way = lambda t: np.stack((np.sin(out), -np.cos(t) * np.cos(out), np.sin(t) * np.cos(out)), -1)
    return (a * way(f) + b * way(f + e)) / (a + b)


def spread(up, bent=0.93, ahead=0.08):
    """the wrist of an arm that goes up sideways: 0 hangs, 90 degrees is level, 180 is above the head"""
    up = np.asarray(up, float)
    return np.stack((np.sin(up), -np.cos(up), ahead + 0 * up), -1) * np.asarray(bent)[..., None]


def beside_hips(body, s):
    """where a hand on the hip lies, as the hips see it"""
    return np.array([WAY[s] * (body.c.points[body.on("hips"), 0].max() + 0.02), body.trunk(0.097) - body.at("hips")[1], 0.02])


def bent_arm(body, upper, fore):
    """the wrist of an arm whose two bones point these ways (outwards, up, ahead)"""
    a, b = body.long("upper_arm_l", "forearm_l"), body.long("forearm_l", "hand_l")
    return (a * unit(np.asarray(upper, float)) + b * unit(np.asarray(fore, float))) / (a + b)


def round_(phase, *keys):
    """a value that goes round with a step: (phase, value), ..., phases from 0 to 1"""
    x, y = np.array([k[0] for k in keys], float), np.array([k[1] for k in keys], float)
    f = PchipInterpolator(np.concatenate((x - 1, x, x + 1)), np.tile(y, 3))
    return f(np.asarray(phase) % 1.0)


# ---- standing ----
@rule("idle_calm", "Stand")
@rule("idle_weight", "Shift weight", weight=1.0)
@rule("idle_look", "Look around", look=1.0)
def idle(body, fps, seconds=8.0, weight=0.0, look=0.0):
    """standing and breathing; weight: from one leg to the other; look: round the room"""
    p = Puppet(body, seconds, fps, loop=True)
    w = weight * np.tanh(2.2 * p.wave(1)) / np.tanh(2.2)
    p.legs["l"].load, p.legs["r"].load = 0.5 + 0.36 * w, 0.5 - 0.36 * w
    p.pelvis[:, 2], p.trunk[:, 2] = 0.075 * w, -0.10 * w
    p.pelvis[:, 1], p.trunk[:, 1] = -0.05 * w, 0.03 * w
    for s in SIDES:
        p.arms[s].v = hang(body, 0.06 + 0.03 * p.wave(1, 0.15), 0.26, 0.13 + 0.015 * WAY[s] * w)
    if look:
        turn = p.key((0, 0.6, 0), (1.3, 2.7, 0.62), (3.4, 3.9, 0.15), (4.9, 6.2, -0.60), (7.4, 8, 0)) if seconds == 8 else 0.6 * p.wave(1)
        nod = p.key((0, 0.8, 0), (1.5, 2.6, -0.10), (3.6, 4.0, 0.12), (5.1, 6.2, -0.04), (7.3, 8, 0)) if seconds == 8 else 0 * turn
        late = soft(np.roll(turn, int(0.18 * fps)), 0.12 * fps, True)  # the shoulders follow the eyes
        p.head[:, 1], p.head[:, 0] = look * (turn - 0.25 * late), look * nod
        p.trunk[:, 1] += look * 0.25 * late
    p.alive()
    return p


# ---- walking ----
@rule("walk", "Walk")
@rule("walk_slow", "Stroll", speed=0.75)
@rule("walk_brisk", "Walk briskly", speed=1.65)
@rule("walk_cup", "Walk with a cup", speed=0.95, bounce=0.8, cup=True)
def walk(body, fps, speed=1.2, width=1.0, bounce=1.0, arms=1.0, cup=False):
    """two steps on the spot, the floor runs under them; speed in metres a second for an average adult. cup: the right hand carries one and
    keeps it steady while the body goes up and down"""
    k = body.tall / 0.88
    v = speed * k**0.5
    step = 0.62 * k * (speed / 1.2) ** 0.55
    p = Puppet(body, max(round(2 * step / v * fps), 8) / fps, fps, loop=True)
    v, p.gentle = 2 * step / p.seconds, 0.8
    thick = body.stout() / (0.62 * abs(body.at("foot_l")[0]))
    width = max(width, 1 + 1.4 * (thick - 1.17))  # legs thicker than Sam's need a wider track to pass each other
    stand = np.clip(0.64 - 0.02 * (speed - 1.2), 0.58, 0.68)  # share of the round in which a foot is on the floor
    f = p.t / p.seconds
    c, much = 2 * np.pi, np.clip(speed / 1.2, 0.5, 1.5)
    p.balance[:] = 0
    for s, late in (("l", 0.0), ("r", 0.5)):
        g, h = p.legs[s], (f + late) % 1.0
        first, last = 0.54 * step, 0.54 * step - 2 * step * stand
        on = h < stand
        u = (h - stand) / (1 - stand)
        z = np.where(on, first - 2 * step * h, glide(np.clip(u, 0, 1), last, first, -2 * step * (1 - stand), -2 * step * (1 - stand)))
        g.at[:, 2] = z
        lift = 0.052 * k * np.clip(0.75 + 0.25 * much, 0.7, 1.2)
        g.at[:, 1] = np.where(on, 0, lift * np.sin(np.pi * np.clip(u, 0, 1)) ** 2 * (1.35 - 0.7 * np.clip(u, 0, 1)))
        g.at[:, 0] = -WAY[s] * (1 - 0.62 * width) * abs(body.at("foot_l")[0])
        off = 0.92 * np.clip(0.8 + 0.2 * much, 0.7, 1.15)
        g.pitch = round_(
            h, (0, -0.30 * much), (0.09, 0.0), (0.36, 0.0), (0.50, 0.33 * off), (stand, off), (stand + 0.07, off), (0.86, -0.12), (0.95, -0.28 * much)
        )
        g.pitch = np.where((h > 0.09) & (h < 0.36), 0, g.pitch)
        g.yaw[:] = 0.09
        g.knee[:] = [0.04, 0.0, 1.0]
        swing = arms * (0.05 - 0.36 * much * np.cos(c * (h - 0.03)))
        p.arms[s].v = hang(body, swing, 0.24 + 0.10 * much + 0.20 * much * (0.5 - 0.5 * np.cos(c * (h - 0.05))), 0.10)
        p.arms[s].flex = 0.06 - 0.08 * np.cos(c * (h - 0.12))
    a = lambda shift: np.cos(c * (f - shift))
    p.hips[:, 1] = k * bounce * (-0.030 * much + 0.017 * much * np.cos(2 * c * (f - 0.32)))
    p.hips[:, 0] = 0.020 * k * a(0.30)
    p.hips[:, 2] = 0.006 * k * np.cos(2 * c * (f - 0.10))
    p.pelvis[:, 0], p.pelvis[:, 1], p.pelvis[:, 2] = 0.03 + 0.02 * much, -0.085 * much * a(0.02), 0.045 * a(0.17)
    p.trunk[:, 0], p.trunk[:, 1], p.trunk[:, 2] = 0.02 * much, 0.165 * much * a(0.04), -0.055 * a(0.17)
    p.head[:, 0], p.head[:, 1], p.head[:, 2] = -0.03 * much + 0.008 * np.cos(2 * c * (f - 0.2)), -0.08 * much * a(0.04), 0.012 * a(0.17)
    p.about["travel"] = [0.0, 2 * step / body.tall]
    if cup:
        from .seats import hold

        p.trunk[:, 1] *= 0.5
        hold(p, "r", np.array([-0.17, 1.03, 0.30]) * p.size, (0.45, 0.15, 0.9), (-0.9, 0.3, 0.1), np.ones(p.n), 0.6)
    return p


def glide(u, a, b, va, vb):
    """from a to b while u goes from 0 to 1, beginning and ending with these speeds and without a jolt"""
    d = b - a
    return a + va * u + (10 * d - 6 * va - 4 * vb) * u**3 + (-15 * d + 8 * va + 7 * vb) * u**4 + (6 * d - 3 * va - 3 * vb) * u**5


@rule("jog", "Jog")
@rule("exercise_jog", "Jog on the spot", speed=0.0)
def jog(body, fps, speed=2.5, rate=2.7):
    """running with a moment in the air; rate: steps a second"""
    k = body.tall / 0.88
    p = Puppet(body, round(2 / rate * fps) / fps, fps, loop=True)
    go, stand = speed * k**0.5 * p.seconds, 0.36
    p.gentle = 0.8
    f, c = p.t / p.seconds, 2 * np.pi
    p.balance[:] = 0
    fast = np.clip(speed / 2.5, 0, 1.3)
    for s, late in (("l", 0.0), ("r", 0.5)):
        g, h = p.legs[s], (f + late) % 1.0
        on, u = h < stand, np.clip((h - stand) / (1 - stand), 0, 1)
        first, last = 0.42 * go * stand, -0.58 * go * stand
        g.at[:, 2] = np.where(on, first - go * h, glide(u, last, first, -go * (1 - stand), -go * (1 - stand)))
        g.at[:, 2] -= (1 - fast) * 0.10 * k * np.sin(np.pi * u) ** 2 * ~on
        g.at[:, 1] = np.where(on, 0, k * (0.20 + 0.08 * fast) * np.sin(np.pi * u ** (0.8 + 0.15 * fast)) ** 2)
        g.at[:, 0] = -WAY[s] * 0.35 * abs(body.at("foot_l")[0])
        g.pitch = round_(
            h, (0, 0.05 - 0.10 * fast), (0.08, 0.0), (0.20, 0.0), (stand, 0.75), (0.55, 0.95 + 0.1 * fast), (0.80, 0.35), (0.95, 0.08 - 0.12 * fast)
        )
        g.pitch = np.where((h > 0.08) & (h < 0.20), 0, g.pitch)
        g.yaw[:] = 0.05
        p.arms[s].v = hang(body, -0.12 - (0.35 + 0.18 * fast) * np.cos(c * (h - 0.02)), 1.55 + 0.12 * np.cos(c * h), 0.16)
        p.arms[s].grip[:] = 0.45
    a = lambda shift: np.cos(c * (f - shift))
    p.hips[:, 1] = k * (-0.055 - 0.036 * np.cos(2 * c * (f - 0.17)))
    p.hips[:, 0] = 0.010 * k * a(0.18)
    p.pelvis[:, 0], p.pelvis[:, 1], p.pelvis[:, 2] = 0.05 + 0.05 * fast, -0.10 * fast * a(0.0), 0.035 * a(0.15)
    p.trunk[:, 0], p.trunk[:, 1], p.trunk[:, 2] = 0.04 + 0.05 * fast, 0.10 * (1 + fast) * a(0.0), -0.04 * a(0.15)
    p.head[:, 0], p.head[:, 1] = -0.06 * fast, -0.08 * (1 + 0.3 * fast) * a(0.0)
    if go:
        p.about["travel"] = [0.0, go / body.tall]
    return p


@rule("turn_left", "Turn left", angle=90.0)
@rule("turn_right", "Turn right", angle=-90.0)
@rule("turn_around", "Turn round", angle=180.0)
def turn(body, fps, angle=90.0):
    """turning on the spot in small steps; degrees, to the left"""
    a, side = np.radians(angle), 1 if angle > 0 else -1
    order = SIDES if side > 0 else SIDES[::-1]
    pairs = max(1, int(np.ceil(abs(angle) / 95)))
    one = 0.46  # seconds a step
    p = Puppet(body, 0.5 + 2 * pairs * one + 0.75, fps)
    k = p.size
    long = 0.35 + 2 * pairs * one
    p.face = p.key((0, 0.22, 0), (long + 0.15, a))
    p.head[:, 1] = soft(p.key((0, 0.05, 0), (0.40, 0.55, 0.42 * side), (long + 0.3, 0)), 2)
    p.trunk[:, 1] = p.key((0, 0.1, 0), (0.6, 0.12 * side), (long + 0.35, 0))
    for n, s in enumerate(order):
        g, home = p.legs[s], body.home(s)
        g.room = np.zeros(p.n)
        for m in range(pairs):
            start = 0.35 + (2 * m + n) * one
            # the first foot goes a little ahead of the turn, the second one follows
            before, after = a * m / pairs, a * (m + 1) / pairs
            w = ramp((p.t - start) / one)
            spot = lambda q: np.array([np.cos(q) * home[0] + np.sin(q) * home[2], 0, np.cos(q) * home[2] - np.sin(q) * home[0]])
            g.at += (spot(after) - spot(before)) * w[:, None]
            g.at[:, 1] += 0.045 * k * np.sin(np.pi * np.clip((p.t - start) / one, 0, 1)) ** 2
            g.pitch += 0.40 * np.sin(np.pi * np.clip((p.t - start + 0.12) / one, 0, 1)) ** 2 * (p.t < start + one)
            g.room += (after - before) * w
            up = np.clip((p.t - start + 0.06) / (one + 0.10), 0, 1)
            g.load -= 0.46 * np.sin(np.pi * up) ** 0.8
        g.load = np.maximum(soft(g.load, 0.05 * fps), 0.02)
        p.arms[s].v = hang(body, 0.07 - 0.10 * side * WAY[s] * np.sin(np.pi * np.clip(p.t / p.seconds, 0, 1)) ** 2, 0.26, 0.13)
    p.balance[:] = 0.85
    return p


# ---- gestures ----
def stands(body, fps, seconds, loop=False, much=1.0):
    p = Puppet(body, seconds, fps, loop)
    for s in SIDES:
        p.arms[s].v, p.arms[s].heavy = hang(body, 0.06 + 0 * p.t, 0.26, 0.13), 0.9
    p.alive(much, max(1, round(seconds / 4)))
    return p


@rule("wave", "Wave")
def wave(body, fps, hand="r", times=4):
    s = hand
    long = 0.9 + times * 0.42
    p = stands(body, fps, long + 0.9)
    a, rest = p.arms[s], p.arms[s].v[0].copy()
    w = p.key((0, 0.1, 0), (0.80, long, 1), (long + 0.80, 0))
    sway = np.sin(2 * np.pi * (p.t - 0.70) / 0.42) * p.key((0, 0.6, 0), (0.95, long - 0.2, 1), (long + 0.1, 0))
    upper = np.array([0.80, -0.42, 0.42])
    fore = np.stack((0.22 + 0.34 * sway, 0.95 + 0 * w, 0.22 + 0 * w), 1)
    a.v = rest + (bent_arm(body, upper, fore) - rest) * w[:, None]
    a.elbow = upper * w[:, None]
    late = np.sin(2 * np.pi * (p.t - 0.76) / 0.42) * w  # the hand follows the arm
    a.way, a.up[:], a.held = np.stack((WAY[s] * (0.10 + 0.45 * late), 1 + 0 * w, 0.05 + 0 * w), 1), [0, 0, -1], w
    a.grip = RELAXED * (1 - 0.8 * w)
    p.trunk[:, 2] += -0.05 * w * WAY[s]
    p.head[:, 2] += -0.07 * w * WAY[s]
    p.legs[s].load = 0.5 - 0.12 * w
    return p


@rule("nod", "Nod")
def nod(body, fps, times=3):
    p = stands(body, fps, 1.0 + 0.55 * times)
    w = p.key((0, 0.2, 0), (0.5, 0.2 + 0.55 * times, 1), (0.8 + 0.55 * times, 0))
    p.head[:, 0] += w * (0.10 + 0.17 * np.sin(2 * np.pi * (p.t - 0.35) / 0.55))
    return p


@rule("head_shake", "Shake the head")
def head_shake(body, fps, times=3):
    p = stands(body, fps, 1.0 + 0.6 * times)
    w = p.key((0, 0.15, 0), (0.55, 0.2 + 0.6 * times, 1), (0.85 + 0.6 * times, 0))
    p.head[:, 1] += w * 0.34 * np.sin(2 * np.pi * (p.t - 0.3) / 0.6)
    p.head[:, 0] += 0.05 * w
    return p


@rule("shrug", "Shrug")
def shrug(body, fps):
    p = stands(body, fps, 2.6)
    w = p.key((0, 0.2, 0), (0.75, 1.45, 1), (2.3, 0))
    for s in SIDES:
        a = p.arms[s]
        a.v = a.v + (np.array([0.42, -0.42, 0.44]) - a.v) * w[:, None]
        a.twist, a.flex, a.grip, a.swivel = 1.15 * w, -0.35 * w, RELAXED * (1 - 0.5 * w), -0.10 * w
    p.head[:, 2] += 0.17 * w
    p.head[:, 0] -= 0.05 * w
    p.trunk[:, 0] -= 0.04 * w
    return p


@rule("clap", "Clap")
def clap(body, fps, times=6, every=0.36):
    long = 0.8 + times * every
    p = stands(body, fps, long + 0.9)
    w = p.key((0, 0.1, 0), (0.7, long, 1), (long + 0.8, 0))
    k = p.size
    beat = np.cos(np.pi * (p.t - 0.8) / every) ** 2 * w
    chest = body.at("chest")[1] + 0.09 * k
    for s in SIDES:
        a = p.arms[s]
        a.goal[:] = np.stack((WAY[s] * (0.145 * k - 0.112 * k * beat), chest + 0.02 * k * beat, 0.36 * k + 0 * beat), 1)
        a.on = w
        a.way[:], a.up[:], a.held = [-WAY[s] * 0.15, 0.62, 0.80], [WAY[s], 0.1, 0.25], w
        a.grip = RELAXED * (1 - 0.8 * w)
    p.head[:, 0] += 0.05 * w
    p.rests = []
    return p


@rule("bow", "Bow")
def bow(body, fps, deep=0.95):
    p = stands(body, fps, 3.2)
    w = p.key((0, 0.2, 0), (1.15, 1.7, 1), (2.9, 0))
    p.pelvis[:, 0], p.trunk[:, 0] = 0.55 * deep * w, p.trunk[:, 0] + 0.45 * deep * w
    p.head[:, 0] += 0.22 * deep * w
    for s in SIDES:
        a = p.arms[s]
        a.v = a.v + (hang(body, 0.10 * deep * w, 0.22, 0.10) - a.v) * w[:, None]
    return p


@rule("stretch", "Stretch")
def stretch(body, fps):
    p = stands(body, fps, 6.0)
    w = p.key((0, 0.2, 0), (1.5, 4.4, 1), (5.7, 0))
    side = p.key((0, 1.8, 0), (2.5, 2.8, 1), (3.6, 3.9, -1), (4.6, 0))
    for s in SIDES:
        a = p.arms[s]
        a.v = spread(0.14 + 2.72 * w, 0.95 - 0.02 * np.sin(np.pi * w), 0.06 + 0.12 * w)
        a.twist, a.grip, a.flex = 0.8 * w, RELAXED * (1 - 0.9 * w), -0.15 * w
        p.legs[s].pitch = 0.0 * w
    p.trunk[:, 2] += 0.36 * side * w
    p.pelvis[:, 2] = -0.05 * side * w
    p.trunk[:, 0] -= 0.10 * w
    p.head[:, 0] -= 0.12 * w
    return p


@rule("stretch_down", "Touch the toes")
def stretch_down(body, fps):
    p = stands(body, fps, 5.0)
    w = p.key((0, 0.2, 0), (1.9, 2.9, 1), (4.7, 0))
    p.pelvis[:, 0], p.trunk[:, 0] = 0.95 * w, p.trunk[:, 0] + 0.95 * w
    p.head[:, 0] += 0.30 * w
    for s in SIDES:
        a = p.arms[s]
        a.v = a.v + (hang(body, 0.06 * w, 0.10, 0.05) - a.v) * w[:, None]
        a.grip = RELAXED * (1 - 0.8 * w)
    return p


# ---- exercise ----
@rule("squat", "Squats")
@rule("exercise", "Squats")
def squat(body, fps, seconds=2.8, deep=0.46):
    """deep: how far the hips go down, as a share of their height"""
    p = Puppet(body, seconds, fps, loop=True)
    w = ramp(p.t / (0.42 * seconds)) - ramp((p.t - 0.50 * seconds) / (0.42 * seconds))
    p.hips[:, 1] = -deep * body.stands * w
    p.pelvis[:, 0], p.trunk[:, 0] = 0.50 * w, 0.02 + 0.20 * w
    p.head[:, 0] = -0.38 * w
    for s in SIDES:
        g, a = p.legs[s], p.arms[s]
        g.at[:, 0], g.yaw[:], g.knee[:] = WAY[s] * 0.075 * p.size, 0.34, [0.42, 0.0, 1.0]
        # on the way down the arms come up ahead against the weight behind the feet; the elbows bend outwards, and the hands meet before the chest
        t, out, long = 0.06 + 2.0 * w, 0.13 - 0.29 * w, 0.985 - 0.06 * w
        level = np.sqrt(long**2 - out**2)
        a.v, a.heavy = np.stack((out, -np.cos(t) * level, np.sin(t) * level), -1), 0.0
        a.elbow, a.grip = np.array([1.0, -0.5, 0.0]) * w[:, None], RELAXED * (1 - 0.6 * w)
    return p


@rule("jumping_jack", "Jumping jacks")
def jumping_jack(body, fps, seconds=1.2):
    p = Puppet(body, seconds, fps, loop=True)
    f, k = p.t / seconds, p.size
    p.balance[:] = 0
    apart_ = round_(f, (0.0, 0), (0.14, 0), (0.44, 1), (0.64, 1), (0.94, 0))
    flat = [(0.94, 1.14), (0.44, 0.64)]  # when the feet are on the floor
    air = np.zeros(p.n)
    for a, b in ((0.14, 0.44), (0.64, 0.94)):
        u = np.clip((f - a) / (b - a), 0, 1)
        air += np.sin(np.pi * u) ** 2
        apart_ = np.where((f >= a) & (f <= b), (ramp(u) if a < 0.3 else 1 - ramp(u)), apart_)
    held = np.zeros(p.n, bool)
    for a, b in flat:
        held |= ((f >= a) & (f <= b)) | ((f + 1 >= a) & (f + 1 <= b))
    down = 1 - soft(np.clip(air * 1.3, 0, 1), 1.2, True)
    p.hips[:, 1] = k * (0.050 * air - 0.060 * down)
    arms_ = soft(round_(f, (0.04, 0), (0.50, 1), (0.56, 1), (0.98, 0)), 1.0, True)
    for s in SIDES:
        g, a = p.legs[s], p.arms[s]
        g.at[:, 0], g.at[:, 1] = WAY[s] * (0.24 * apart_ + 0.01) * k, 0.055 * k * air
        g.pitch, g.yaw[:], g.knee[:] = 0.42 * np.clip(air * 1.2, 0, 1), 0.16, [0.25, 0, 1.0]
        a.v = spread(0.20 + 2.45 * arms_, 0.95, 0.06 + 0.10 * arms_)
        a.twist, a.grip = 0.9 * arms_, np.full(p.n, 0.10)
    p.trunk[:, 0], p.head[:, 0] = 0.04 + 0.03 * down, -0.03
    return p


@rule("dance_easy", "Step and touch")
def step_touch(body, fps, seconds=2.0, wide=0.30):
    """one step to the left, the other foot touches, and back again; two beats a second"""
    p = Puppet(body, seconds, fps, loop=True)
    f, k, c = p.t / seconds, p.size, 2 * np.pi
    p.balance[:] = 0.0
    w = wide * k
    left = round_(f, (0.02, 0), (0.20, 1), (0.54, 1), (0.77, 1), (0.95, 0))  # where the left foot is
    left = np.where(f < 0.02, 0, np.where(f < 0.22, ramp((f - 0.02) / 0.20), np.where(f < 0.77, 1, 1 - ramp((f - 0.77) / 0.20))))
    right = np.where(f < 0.27, 0, np.where(f < 0.47, ramp((f - 0.27) / 0.20), np.where(f < 0.52, 1, 1 - ramp((f - 0.52) / 0.20))))
    lift = lambda a: np.sin(np.pi * np.clip((f - a) / 0.20, 0, 1)) ** 2
    for s, x, ups in (("l", left, (0.02, 0.77)), ("r", right, (0.27, 0.52))):
        g, a = p.legs[s], p.arms[s]
        g.at[:, 0], g.at[:, 1] = (x - 0.5) * w, 0.050 * k * sum(lift(u) for u in ups)
        touch = (np.clip((f - 0.45) / 0.05, 0, 1) * (f < 0.54)) if s == "r" else 1.0 * ((f > 0.95) | (f < 0.04))
        g.pitch = soft(0.45 * touch, 1.5, True) + 0.25 * sum(lift(u) for u in ups)
        g.yaw[:] = 0.14
        beat = np.cos(c * 2 * f)
        a.v = hang(body, 0.35 + 0.28 * np.sin(c * f + (0 if s == "l" else np.pi)), 1.35 + 0.20 * beat, 0.20 + 0.08 * beat)
        a.grip[:], a.twist = 0.55, 0.2 + 0.3 * beat
    middle = soft(np.where(f < 0.5, ramp((f - 0.02) / 0.36), 1 - ramp((f - 0.52) / 0.36)), 1.5, True) - 0.5
    p.hips[:, 0] = 0.92 * middle * w
    p.hips[:, 1] = k * (-0.045 + 0.022 * np.cos(c * 4 * (f - 0.12)))
    p.pelvis[:, 2] = 0.09 * np.sin(c * f)
    p.trunk[:, 2] = -0.13 * np.sin(c * f) - 0.02 * np.cos(c * f)
    p.trunk[:, 1] = 0.12 * np.sin(c * (f + 0.05))
    p.head[:, 1], p.head[:, 0] = -0.09 * np.sin(c * (f + 0.05)), 0.03 * np.cos(c * 4 * f)
    p.head[:, 2] = 0.04 * np.sin(c * f)
    return p


@rule("jump", "Jump")
def jump(body, fps, high=0.24):
    """high: metres that the hips rise in the air"""
    fly = 2 * np.sqrt(2 * high / 9.81)
    off = 0.95
    p = stands(body, fps, off + fly + 1.35, much=0.4)
    k, land = p.size, off + fly
    u = np.clip((p.t - off) / fly, 0, 1)
    air = (p.t > off) & (p.t < land)
    rise = 0.085 * k  # on the tips of the feet when it takes off
    crouch = p.key((0, 0.1, 0), (0.62, 0.66, 1), (off + 0.04, 0))
    soften = p.key((0, land - 0.03, 0), (land + 0.26, land + 0.34, 1), (land + 1.15, 0))
    tip = np.where(p.t <= off, ramp((p.t - 0.72) / (off - 0.72)), np.where(p.t < land, 1, 1 - ramp((p.t - land) / 0.14)))
    speed = 4 * high / fly  # the legs bring the hips to this speed before the feet leave the floor, and take it away after they are back
    down, up = -0.27 * k, -0.23 * k
    before = course(p.t, (0.1, 0, 0, 0), (0.62, down, 0, 0), (0.66, down, 0, 0), (off, rise, speed, -9.81))
    after = course(p.t, (land, rise, -speed, -9.81), (land + 0.30, up, 0, 1.5), (land + 1.15, 0, 0, 0))
    p.hips[:, 1] = np.where(p.t <= off, before, np.where(p.t < land, rise + 4 * high * u * (1 - u), after))
    p.balance = 1 - ramp((p.t - 0.68) / 0.2) + ramp((p.t - land - 0.05) / 0.35)
    p.pelvis[:, 0], p.trunk[:, 0] = 0.42 * crouch + 0.30 * soften, p.trunk[:, 0] + 0.30 * crouch + 0.22 * soften - 0.05 * air
    p.head[:, 0] -= 0.30 * crouch + 0.20 * soften
    swing = p.key((0, 0.1, 0.06), (0.56, 0.58, -0.54), (off + 0.09, off + 0.12, 2.1), (land + 0.10, 0.75), (land + 0.9, 0.06))
    for s in SIDES:
        g, a = p.legs[s], p.arms[s]
        g.at[:, 1] = np.where(air, 4 * high * u * (1 - u) + 0.05 * k * np.sin(np.pi * u) ** 2, 0)
        g.pitch = 0.78 * tip * np.where(air, 1 - 0.55 * ramp((u - 0.5) / 0.45), 1)
        a.v = hang(body, swing, 0.30 + 0.45 * np.sin(np.pi * u) ** 2, 0.14)
        a.grip[:] = 0.35
    return p


@rule("jump_joy", "Jump for joy", high=0.28)
def jump_joy(body, fps, high=0.24):
    """the same with the arms thrown up"""
    p = jump(body, fps, high)
    off, fly = 0.95, 2 * np.sqrt(2 * high / 9.81)
    w = p.key((0, off - 0.15, 0), (off + 0.6 * fly, off + fly + 0.25, 1), (off + fly + 1.0, 0))
    for s in SIDES:
        a = p.arms[s]
        a.v = a.v + (spread(2.55 + 0 * w, 0.93, 0.18) - a.v) * w[:, None]
        a.heavy, a.twist, a.grip = 0.9 * (1 - w[:, None]), 0.8 * w, RELAXED + 0.4 * w
    p.head[:, 0] -= 0.15 * w
    return p


@rule("exercise_lunge", "Lunges")
def lunge(body, fps, seconds=5.6, long=0.70, deep=0.35):
    """a long step ahead, down, and back; left, then right"""
    from .seats import hold

    p = Puppet(body, seconds, fps, loop=True)
    k, half = p.size, seconds / 2
    p.balance[:] = 0
    for n, s in enumerate(SIDES):
        g, o, u = p.legs[s], p.legs["r" if s == "l" else "l"], (p.t - n * half) / half
        ahead = ramp((u - 0.06) / 0.24) - ramp((u - 0.70) / 0.24)
        air = np.sin(np.pi * np.clip((u - 0.06) / 0.24, 0, 1)) ** 2 + np.sin(np.pi * np.clip((u - 0.70) / 0.24, 0, 1)) ** 2
        w = ramp((u - 0.20) / 0.26) - ramp((u - 0.54) / 0.26)
        g.at[:, 2], g.at[:, 1] = long * k * ahead, 0.07 * k * air
        g.pitch -= 0.20 * air
        o.pitch += 0.95 * w
        p.hips[:, 1] -= deep * k * w + 0.05 * k * ahead
        p.hips[:, 2] += 0.5 * long * k * ahead
        p.hips[:, 0] += -WAY[s] * 0.05 * k * air
        p.trunk[:, 0] += 0.05 * w
    for s in SIDES:
        a = p.arms[s]
        hold(p, s, (0, 1, 0), (-WAY[s] * 0.35, -0.55, 0.75), (WAY[s], 0.3, 0.2), np.ones(p.n), 0.3)
        a.near = [("hips", beside_hips(body, s), np.ones(p.n))]
        a.elbow[:] = [1.0, 0.1, -0.35]
    return p


@rule("yoga_tree", "Tree pose")
def tree(body, fps, coming=3.0, stays=6.0, going=2.8):
    """on the left leg, the other foot at its calf, the hands together"""
    from .seats import hold

    p = Puppet(body, coming + stays + going, fps)
    a, b, k = coming, coming + stays, p.size
    p.parts = {"in": [0, a], "loop": [a, b], "out": [b, p.seconds]}
    first = p.key((0, 0.15, 0), (0.95, b + going - 1.0, 1), (b + going - 0.2, 0))  # the weight first, then the foot
    up = p.key((0, 0.8, 0), (2.1, b + 0.5, 1), (b + going - 0.9, 0))
    palms = p.key((0, 1.3, 0), (a - 0.1, b + 0.05, 1), (b + 1.3, 0))
    p.legs["l"].load, p.legs["r"].load = 0.5 + 0.47 * first, 0.5 - 0.47 * first
    g, L = p.legs["r"], body.leg("r")
    side = body.at("thigh_l")[0]
    calf = body.long("thigh_l", "shin_l") + 0.42 * body.long("shin_l", "foot_l")
    flat = np.array([0, -0.985, 0.02])
    inside = np.array([-(2 * side - 0.180 * k), -calf, 0.02 * k]) / L
    g.free, g.v = ramp(np.clip(up * 4, 0, 1)), flat + (inside - flat) * up[:, None] + np.outer(np.sin(np.pi * up), [0.05, 0, 0.12])
    g.knee = np.array([0.1, 0, 1.0]) + np.outer(up, [0.9, 0, -0.72])
    g.point, g.least = 0.10 + 0.70 * up**2, np.full(p.n, body.ankle("l") + 0.002) + 0.14 * k * ramp(np.clip(up * 2.5, 0, 1))
    p.pelvis[:, 2] -= 0.05 * up
    p.alive(0.5, round(stays / 4))
    for s in SIDES:
        arm = p.arms[s]
        arm.v, arm.heavy = hang(body, 0.06 + 0 * p.t, 0.26, 0.13 + 0.35 * np.sin(np.pi * np.clip(up, 0, 1)) ** 2), 0.9
        hold(p, s, (0, 1, 0), (-WAY[s] * 0.25, 0.95, 0.15), (WAY[s], 0.2, 0.1), palms, 0.03)
        arm.near = [("chest", body.front("chest", WAY[s] * 0.012, 0.56, 0.063), palms)]
        arm.elbow = np.array([0.95, -0.35, 0.1]) * palms[:, None]
    return p


@rule("yoga_warrior", "Warrior pose")
def warrior(body, fps, coming=3.2, stays=6.0, going=3.0, wide=0.31):
    """a wide stance, one knee bent, the arms level"""
    p = Puppet(body, coming + stays + going, fps)
    a, b, k, end = coming, coming + stays, p.size, p.seconds
    p.parts = {"in": [0, a], "loop": [a, b], "out": [b, end]}
    w = p.key((0, 1.5, 0), (a - 0.1, b + 0.1, 1), (end - 1.5, 0))
    p.balance[:] = 0
    for n, s in enumerate(SIDES):
        g, arm = p.legs[s], p.arms[s]
        for start, way in ((0.15 + 0.62 * n, 1), (end - 1.42 + 0.62 * n, -1)):
            u = np.clip((p.t - start) / 0.55, 0, 1)
            g.at[:, 0] += WAY[s] * wide * k * ramp(u) * way
            g.at[:, 1] += 0.04 * k * np.sin(np.pi * u) ** 2
            p.hips[:, 0] -= WAY[s] * 0.075 * k * np.sin(np.pi * np.clip((p.t - start + 0.14) / 0.83, 0, 1)) ** 2
        g.yaw[:] = 0.10
        g.knee = np.array([0.10, 0, 1.0]) + np.outer(w, [0.75, 0, -0.25] if s == "l" else [0.1, 0, 0])
        g.yaw = g.yaw + (0.75 if s == "l" else 0.0) * p.key((0, 0.15, 0), (0.70, end - 1.42, 1), (end - 0.87, 0))
        arm.v = hang(body, 0.06, 0.26, 0.13) * (1 - w[:, None]) + spread(1.57, 0.97, 0.0) * w[:, None]
        arm.grip = RELAXED * (1 - 0.85 * w)
    out = p.key((0, 0.2, 0), (1.35, end - 1.45, 1), (end - 0.25, 0))
    p.hips[:, 1] = -0.10 * k * out - 0.11 * k * w
    p.hips[:, 0] += 0.10 * k * w
    p.head[:, 1] = 1.05 * w
    p.alive(0.4, round(stays / 4))
    return p


@rule("dance_groove", "Dance on the spot")
def groove(body, fps, seconds=4.0, beats=8):
    """knees and hips go with the beat, the arms swing; both feet stay on their balls"""
    p = Puppet(body, seconds, fps, loop=True)
    f, k, c = p.t / seconds, p.size, 2 * np.pi
    p.balance[:] = 0
    beat, sway, slow = np.cos(c * beats * f), np.sin(c * beats / 4 * f), np.sin(c * f)
    p.hips[:, 1] = k * (-0.060 + 0.024 * beat)
    p.hips[:, 0] = 0.060 * k * sway
    p.pelvis[:, 2], p.pelvis[:, 1] = -0.15 * sway, 0.16 * np.sin(c * beats / 4 * f + 0.7)
    p.trunk[:, 2], p.trunk[:, 1] = 0.21 * sway, -0.22 * np.sin(c * beats / 4 * f + 0.7) + 0.08 * slow
    p.trunk[:, 0] = 0.05 - 0.03 * beat
    p.head[:, 0], p.head[:, 2], p.head[:, 1] = 0.05 * beat, -0.07 * sway, 0.10 * slow
    for s in SIDES:
        g, a = p.legs[s], p.arms[s]
        g.at[:, 0], g.yaw[:], g.knee[:] = WAY[s] * 0.06 * k, 0.22, [0.2, 0, 1]
        g.pitch = 0.34 * np.clip(-WAY[s] * sway, 0, 1) ** 1.5
        turn = c * beats / 4 * f + (0 if s == "l" else np.pi)
        a.v = hang(body, 0.55 + 0.42 * np.sin(turn), 1.35 + 0.25 * np.cos(turn), 0.30 + 0.12 * np.cos(turn))
        a.twist, a.grip[:] = 0.2 + 0.3 * np.sin(turn), 0.42
    return p


@rule("tub_step", "Step into the bath")
def step_over(body, fps, ahead=0.65, up=0.125, edge=0.56):
    """over an edge, one foot after the other, on to a floor of another height. It ends there: about["ends"] says where"""
    p = Puppet(body, 3.6, fps)
    k = p.size
    for n, s in enumerate(("r", "l")):
        g = p.legs[s]
        u = np.clip((p.t - 0.45 - 1.25 * n) / 1.25, 0, 1)
        g.at[:, 2] = ahead * ramp(np.clip((u - 0.18 + 0.14 * n) / 0.64, 0, 1))
        over_ = np.sin(np.pi * u) ** 0.9 * (edge + 0.05)
        g.at[:, 1] = np.maximum(over_, up * ramp((u - 0.5) / 0.5)) * (u > 0) * (u < 1) + up * (u >= 1)
        g.at[:, 1] = soft(g.at[:, 1], 1.2)
        g.pitch = 0.25 * np.sin(np.pi * u) ** 2
        g.load = 0.5 - 0.48 * soft(((u > 0) & (u < 1)).astype(float), 0.10 * fps) + 0.0
        p.arms[s].v = hang(body, 0.20 * np.sin(np.pi * u) ** 2 + 0.06, 0.35, 0.22 + 0.25 * np.sin(np.pi * p.t / p.seconds) ** 2)
        g.knee[:] = [0.25, 0, 1]
    p.hips[:, 1] = up * p.key((0, 1.3, 0), (2.7, 1)) - 0.05 * k * p.key((0, 0.2, 0), (0.6, 1.4, 1), (2.0, 0))
    p.pelvis[:, 2] = 0.15 * p.key((0, 1.7, 0), (2.1, 2.5, 1), (2.95, 0))  # for the last leg that side goes up
    p.pelvis[:, 0] = p.key((0, 0.2, 0), (0.8, 1.2, -0.06), (1.9, 2.4, 0.30), (3.2, 0))
    p.trunk[:, 0] = p.trunk[:, 0] + p.key((0, 1.2, 0), (1.9, 2.4, 0.10), (3.2, 0))
    p.about["ends"] = [0.0, up, ahead]
    return p
