"""Whether a movement is good enough to be shown on a body, and if not, why.

    faults(motion, character)      {} if it is good, else {"arm": (0.072, 0.02)}: how much it is, and how much it may be
    words(faults)                  the same for people
    worst(faults)                  one number to compare two movements: 0 is good, 2 is twice as much as may be

What is made for a body and a place need not be good: a drawer can come out so far that there is no room for the arms. Then the ready
movement may be the better one."""

import numpy as np
from scipy.ndimage import maximum_filter1d, minimum_filter1d
from scipy.spatial import cKDTree

from .apart import DEEP
from .body import SIDES, Body

# metres, degrees, g
LIMITS = dict(hand=0.02, arm=0.02, leg=0.02, seat=0.015, foot=0.01, sole=0.008, floor=0.01, joint=15.0, jolt=4.0, face=0.10, trunk=0.15, bone=0.008)
LEAST = ("face", "trunk")  # here less is worse
PASSING = 0.5  # of that distance are enough for a moment
WORDS = dict(
    hand="a hand is {} beside its place",
    arm="an arm goes {} into the body",
    leg="a leg goes {} into the other one",
    seat="it sits {} beside the height of the seat",
    foot="a foot slides {} in a step",
    sole="a foot that should stand hangs {} above the floor",
    floor="it goes {} into the floor",
    joint="a joint goes {} beyond its range",
    jolt="the hardest jolt is {}",
    face="a hand or a forearm is {} from the face",
    trunk="a hand that holds something is {} from the trunk",
    bone="the bone of an upper arm is {} under the skin of the trunk",
)
QUICK = 12.0  # g, for walking and jumping, where feet strike the floor


def faults(motion, character, wish=None, **limits):
    """what is wrong with this movement on this body. wish: {"seat": (x, y, z), "touch": (x, y, z), "up": y}, where they really are, and how
    high the floor on which it ends, for a movement that was made for other places: a person can stand elsewhere, but the heights stay.
    limits: others than LIMITS, by their names"""
    from .apart import depth
    from .clean import jolts, noted, sliding, under_floor
    from .limits import over

    body, about = character if isinstance(character, Body) else Body(character), motion.about
    R, hips = body.open(motion)
    P = body.places(R, hips)
    deep = {k: float(v.max()) for k, v in depth(motion, body).items()}
    legs = deep.pop("leg_l in leg_r")
    # the rules say what a hand misses at worst; where it has to be when it begins can be seen
    off = [v for k, v in about.get("misses", {}).items() if k.startswith("hand")]
    for t in about.get("touch", ()):
        k, j = min(round(t["start"] * motion.fps), len(R) - 1), body.roles[f"hand_{t['hand']}"]
        if "palm" in t:
            off.append(float(np.linalg.norm(P[k, j] + R[k, j] @ body.palm(t["hand"]) - t["palm"])))
    seat, touch = ([np.subtract(wish[k], there)] if wish and k in wish and there else [] for k, there in places(about).items())
    off += [np.linalg.norm(t - s) for t in touch for s in seat] or [abs(t[1]) for t in touch]
    stands = noted(motion) or {}
    much = dict(
        hand=float(max(off, default=0.0)),
        arm=max(deep.values()),
        leg=legs,
        foot=sliding(motion, body)["worst"] / 1000,
        sole=max((hangs(body, s, R, P, on, motion.fps) for s, on in stands.items()), default=0.0),
        floor=max(under_floor(body, R, P), abs(wish["up"] - about["ends"][1]) if wish and "up" in wish and "ends" in about else 0),
        joint=max(over(motion, body).values(), default=0.0),
        jolt=max(jolts(motion, body).values()),
    )
    near = from_the_face(motion, body, R, P)
    lasts = float(maximum_filter1d(near, 3).min())  # for a quarter of a second at least
    if "seat" in about and "loop" in motion.parts:
        k = slice(*motion.parts["loop"])
        off = body.lowest(body.skin_of("seat" if about["seat"][1] > 0.2 else "ground"), R[k], P[k]) - about["seat"][1]
        much["seat"] = float(np.abs(off).max()) + sum(abs(s[1]) for s in seat)
    most = {**LIMITS, **({} if {"seat", "touch"} & set(about) else dict(jolt=QUICK)), **limits}
    much["face"] = lasts
    if lasts >= most["face"]:  # a hand on its way up to a shelf may pass a little nearer
        much["face"], most["face"] = float(near.min()), PASSING * most["face"]
    if about.get("before") and "loop" in motion.parts:  # there both hands hold something before the body
        a, b = motion.parts["loop"]
        much["trunk"] = from_the_trunk(body, R[a : b + 1], P[a : b + 1])
    much["bone"] = bone_in_the_trunk(body, R, P)
    much = {k: round(v, 1 if k in ("joint", "jolt") else 3) for k, v in much.items()}
    return {k: (v, most[k]) for k, v in much.items() if (v < most[k] if k in LEAST else v > most[k])}


def hangs(body, s, R, P, on, fps):
    """how high heel or ball are while they should stand. The first and the last tenth of a second do not count: there it comes down or lifts"""
    on = minimum_filter1d(on.astype(int), 2 * round(0.1 * fps) + 1, axis=0, mode="nearest") > 0
    k = on.any(1)
    return float(body.heights(s, R[k], P[k])[on[k]].max()) if k.any() else 0.0


def from_the_face(motion, body, R, P):
    """how near a hand or a forearm is to the face, ten times a second; not those that are meant to be at the head"""
    k = slice(0, None, max(1, round(motion.fps / 10)))
    arms = [f"lower_{s}" for s in SIDES if s not in motion.about.get("face", ())]
    if not arms or not len(body.parts[body.face()][0]):
        return np.full(1, 9.0)
    skin = body.skin("face", R[k], P[k])
    return np.min([[cKDTree(y).query(x)[0].min() for x, y in zip(body.skin(a, R[k], P[k]), skin)] for a in arms], 0)


def from_the_trunk(body, R, P, sides=SIDES):
    """how near the hands come to hips, belly and chest"""
    for s in SIDES:
        if f"hand_{s}" not in body.parts:
            body.part(f"hand_{s}", body.on(f"hand_{s}", below=True), 200)
    trunk = [cKDTree(x) for x in body.skin(whole_trunk(body), R[::3], P[::3])]
    return float(min(t.query(x)[0].min() for s in sides for t, x in zip(trunk, body.skin(f"hand_{s}", R[::3], P[::3]))))


def bone_in_the_trunk(body, R, P):
    """how deep the bone of a hanging upper arm is under the skin of the trunk, from its middle to the elbow. The skin of the upper half of an upper
    arm always touches the trunk, so `arm` leaves it out; beside a full chest it can be far inside there. An arm that is lifted takes the skin of
    the chest along and is not looked at"""
    R, P = R[::3], P[::3]
    skin, looks = body.skin(whole_trunk(body), R, P, True)
    up, deep = R[:, body.roles["chest"], :, 1], 0.0
    for s in SIDES:
        a, b = P[:, body.roles[f"upper_arm_{s}"]], P[:, body.roles[f"forearm_{s}"]]
        for k in np.flatnonzero(((b - a) * up).sum(1) < -0.4 * np.linalg.norm(b - a, axis=1)):
            y = a[k] + np.linspace(0.45, 1, 6)[:, None] * (b[k] - a[k])
            far, j = cKDTree(skin[k]).query(y, k=3)
            level = ((y[:, None] - skin[k][j]) * looks[k][j]).sum(2).max(1)  # inside only if all three neighbours say so, as in `gap`
            deep = max(deep, float(np.where((level < 0) & (far[:, 0] < DEEP), np.minimum(-level, far[:, 0]), 0).max()))
    return deep


def whole_trunk(body):
    if "trunk" not in body.parts:
        body.part("trunk", body.on("hips", "spine", "chest"), 2500)
    return "trunk"


def places(about):
    return dict(seat=about.get("seat"), touch=next((t["at"] for t in about.get("touch", ())), None))


def worst(found):
    return max((most / max(v, most / 10) if k in LEAST else v / most for k, (v, most) in found.items()), default=0.0)


def words(found):
    unit = lambda k, v: f"{v:g} degrees" if k == "joint" else f"{v:g} g" if k == "jolt" else f"{1000 * v:.0f} mm"
    return "; ".join(f"{WORDS[k].format(unit(k, v))}, at {'least' if k in LEAST else 'most'} {unit(k, most)}" for k, (v, most) in found.items())
