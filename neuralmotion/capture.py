"""A movement from a video of a person: what NVIDIA GEM-X saw (tools/gem_export.py), fitted to a character.

    python -m neuralmotion.capture seen.npz dance.motion.json --character alex --first 30 --last 930

For one take with a camera that stands still. GEM-X gives every pose twice: in the view of the camera, and in a room it walks through by
itself. Over half a minute that room drifts by more than a metre and sinks by 40 cm. The view of a still camera does not drift, but
the distance from it trembles. So what is slow comes from the camera, what is quick from the room.
A dancer also turns on the ball of the foot and slides on purpose. A foot is held only while it really stands."""

import argparse
import sys

import numpy as np
from scipy.ndimage import binary_closing, binary_opening, gaussian_filter1d, maximum_filter1d, median_filter, minimum_filter1d
from scipy.spatial.transform import Rotation

from . import apart, convert, limits
from .body import SIDES
from .clean import clean, note, report
from .turns import back, spans, turned, unit

SLIDES, TURNS = 0.35, 40.0  # metres and degrees a second: a foot faster than this slides, or turns on its ball
ROUND = np.diag([-1.0, 1, -1])  # whoever looks into the camera looks along z, as everybody here
SLOW = 0.5  # seconds: what changes more slowly than this comes from the camera


def upright(cam, room):
    """the turn from the view of a still camera into a room with a level floor, and for each picture how the walked room was turned beside it"""
    beside = []
    for g, c in zip(room, cam):
        u, _, v = np.linalg.svd((g - g.mean(0)).T @ (c - c.mean(0)))
        beside.append(u @ np.diag([1, 1, np.sign(np.linalg.det(u @ v))]) @ v)
    level = Rotation.from_matrix(np.array(beside)).mean().as_matrix()
    level = ROUND @ level
    return level, level @ back(np.array(beside))


def seen(path, first=0, last=None):
    """the movement in the common format, and which heel and which ball stands"""
    d = np.load(path)
    names, up = [str(n) for n in d["names"]][1:], [int(p) - 1 for p in d["up"][1:]]  # without the root, which never moves
    T, rest, cam = d["turns_places"].astype(float)[:, 1:], d["rest"].astype(float)[1:], d["in_view"].astype(float)
    fps, room = float(d["fps"]), T[:, :, :3, 3]
    level, by = upright(cam, room)
    at = cam[:, 0] @ level.T
    at[:, 2] = median_filter(at[:, 2], 9, mode="nearest")  # single pictures in which the distance jumps
    walked = room[:, 0] @ ROUND
    hips = walked + gaussian_filter1d(at - walked, SLOW * fps, axis=0)
    P = (cam - cam[:, :1]) @ level.T + hips[:, None]
    R = by[:, None] @ T[:, :, :3, :3]
    sure = median_filter(d["contacts"][:, :4], (3, 1)) > 0
    on, cut = {}, slice(first, last)
    for k, (s, side) in enumerate(zip("lr", ("Left", "Right"))):
        heel, ball = (P[:, names.index(side + n)] for n in ("Foot", "ToeBase"))
        rows = []
        for i, x in enumerate((heel, ball)):
            v = np.linalg.norm(np.gradient(gaussian_filter1d(x[:, [0, 2]], 1.5, axis=0), axis=0), axis=1) * fps
            stands = binary_opening(binary_closing(sure[:, 2 * k + i])) & ~binary_opening(v > SLIDES)
            if i == 0:
                way = np.unwrap(np.arctan2(*(ball - heel)[:, [0, 2]].T))
                stands &= ~binary_opening(np.abs(np.gradient(gaussian_filter1d(way, 1.5))) * fps > np.radians(TURNS))
            rows.append(binary_opening(stands))
        on[s] = np.stack(rows, 1)[cut]
    c = convert.skeleton(names, up, rest[:, :3, 3])
    order = [names.index(n) for n in c.names]
    hips = hips[cut] - np.median(hips[cut], 0) * [1, 0, 1]
    m = convert.common(c, order, (R @ back(rest[None, :, :3, :3]))[cut], hips, fps)
    return m, on


def legs_apart(body, R, hips, on, room=0.004, before=0.3, fps=30, rounds=8):
    """a leg that swings across the one that stands goes round it instead of through it, `before` seconds earlier and later already"""
    n, wide, axes = len(R), round(before * fps), {}
    for _ in range(rounds):
        P = body.places(R, hips)
        far, at, way = apart.gap(body, "leg_l", "leg_r", R, P)
        need = np.clip(room - far, 0, 0.08)
        if need.max() < 0.006:
            break
        for a, b in spans(need > 0.004, 1, False):
            k = a + int(need[a:b].argmax())
            s, sign = ("l", 1) if on["l"][a:b].any(1).mean() <= on["r"][a:b].any(1).mean() else ("r", -1)
            j = body.roles[f"thigh_{s}"]
            arm = at[k] - P[k, j]
            # one axis for the whole swing, or the leg would twitch
            axis = axes.setdefault((s, k // (2 * wide)), np.cross(arm, sign * way[k]) / max(float(arm @ arm), 0.04))
            t, stands = np.arange(n), np.flatnonzero(on[s].any(1))  # while it stands it stays where it is
            since, until = stands[stands < a].max(initial=a - wide), stands[stands >= b].min(initial=b + wide)
            size = np.clip(np.minimum((t - since) / min(wide, a - since), (until - t) / min(wide, until - b + 1)), 0, 1)
            inside = stands[(stands >= a) & (stands < b)]
            if len(inside):
                size = np.minimum(size, np.clip(np.abs(t[:, None] - inside).min(1) / 5, 0, 1))
            size = size * size * (3 - 2 * size) * need[k]
            body.turn(R, j, turned(axis[None] * size[:, None]))
    return R


def hands_back(body, R, hips, goals, room=apart.ROOM, tries=6):
    """An arm that went out of a fuller body took its hand along, sometimes by 40 cm. Here the hand comes back towards where the dancer had it, as
    far as nothing touches: the elbow bends and the upper arm turns round itself, the shoulder stays. goals: {"l": n x 3, "r": n x 3}"""
    for s in SIDES:
        up, fore, hand = (body.roles[f"{k}_{s}"] for k in ("upper_arm", "forearm", "hand"))
        P = body.places(R, hips)
        u, f, g = unit(P[:, fore] - P[:, up]), unit(P[:, hand] - P[:, fore]), unit(goals[s] - P[:, fore])
        bent, wish = (np.arccos(np.clip((u * x).sum(1), -1, 1)) for x in (f, g))
        side = np.cross(u, f)
        round_ = np.arctan2((np.cross(side, np.cross(u, g)) * u).sum(1), (side * np.cross(u, g)).sum(1))
        round_ *= np.clip(np.minimum(np.sin(bent), np.sin(wish)) / 0.35, 0, 1) ** 2  # no such turn of an arm that is nearly straight
        round_, more = np.clip(round_, -1.2, 1.2), np.clip(wish, 0, 2.5) - bent
        hinge = unit(side + 1e-9)

        def at(much):
            new = R.copy()
            body.turn(new, up, turned(u * (much * round_)[:, None]))
            axis = np.einsum("tab,tb->ta", turned(u * (much * round_)[:, None]), hinge)
            body.turn(new, fore, turned(axis * (much * more)[:, None]))
            return new

        def free(new):
            Q = body.places(new, hips)
            return np.minimum(
                apart.gap(body, f"arm_{s}", "core", new, Q)[0], apart.gap(body, f"lower_{s}", "lower_r" if s == "l" else "lower_l", new, Q)[0]
            )

        axes, low, high = limits.table(f"forearm_{s}")

        def beyond(new):  # radians out of the range of the elbow
            a = limits.apart(limits.own(body, new, fore, up), axes)
            return np.maximum(low - a, a - high).max(1)

        least, most = np.minimum(room, free(R) - 0.0002), np.maximum(np.radians(8), beyond(R) + 0.001)
        much, goes = np.zeros(len(R)), np.ones(len(R), bool)
        for k in range(1, tries + 1):
            new = at(np.full(len(R), k / tries))
            goes &= (free(new) >= least) & (beyond(new) <= most)
            much[goes] = k / tries
        much = gaussian_filter1d(minimum_filter1d(much, 9, mode="nearest"), 3, mode="nearest")
        for _ in range(4):  # between two steps it may still touch
            new = at(much)
            bad = maximum_filter1d(((free(new) < least - 0.0003) | (beyond(new) > most + 0.03)).astype(float), 15, mode="nearest")
            if not bad.any():
                break
            much *= 1 - 0.5 * gaussian_filter1d(bad, 3, mode="nearest")
        R = at(much)
    return R


def fitted(motion, on, body, calmer=0.6):
    R, hips = body.open(motion)
    P = body.places(R, hips)
    wanted = {s: P[:, body.roles[f"hand_{s}"]] - P[:, body.roles["chest"]] for s in SIDES}
    m = clean(motion, body, on=on, calmer=calmer)
    R, hips = body.open(m)
    R = legs_apart(body, R, hips, on)
    # toes bend as far as toes do
    for s in SIDES:
        t, f = body.roles.get(f"toes_{s}"), body.roles[f"foot_{s}"]
        if t is not None:
            axis, low, high = limits.table(f"toes_{s}")
            a = limits.apart(limits.own(body, R, t, f), axis)
            new = np.clip(a, low - np.radians(10), high + np.radians(10))
            body.turn(R, t, R[:, f] @ body.rest(f).T @ limits.together(new, axis) @ body.rest(t) @ back(R[:, t]))
    R, hips = apart.part_ways(body, R, hips, False, False)
    chest = body.places(R, hips)[:, body.roles["chest"]]
    R = hands_back(body, R, hips, {s: x + chest for s, x in wanted.items()})
    m = body.close(m, R, hips)
    # a heel that still slips goes round the ball of its foot
    P, on = body.places(R, hips), {s: x.copy() for s, x in on.items()}
    for s in SIDES:
        on[s] &= body.heights(s, R, P) < 0.008
        heel = body.foot(s, R, P)[0][:, [0, 2]]
        for a, b in spans(on[s][:, 0], 1, False):
            if np.linalg.norm(heel[a:b] - np.median(heel[a:b], 0), axis=1).max() > 0.009 and on[s][a:b, 1].all():
                on[s][a:b, 0] = False
    m.about["feet"] = note(on)
    return m


def main():
    from . import check, figure
    from .body import Body

    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("seen"), a.add_argument("out")
    a.add_argument("--character", default="alex"), a.add_argument("--first", type=int, default=0), a.add_argument("--last", type=int)
    (
        a.add_argument("--label", default="From a video"),
        a.add_argument("--origin", default="NVIDIA GEM-X, from a video"),
        a.add_argument("--licence", default=""),
    )
    a = a.parse_args()
    body = Body(figure.load(a.character))
    m, on = seen(a.seen, a.first, a.last)
    m = fitted(m, on, body)
    m.name = a.out.replace("\\", "/").rsplit("/", 1)[-1].removesuffix(".motion.json")
    m.about = {"label": a.label, "origin": a.origin, "licence": a.licence, "feet": m.about["feet"]}
    m.save(a.out)
    print(report(m, body), check.words(check.faults(m, body)) or "good", limits.over(m, body), sep="\n")


if __name__ == "__main__":
    sys.exit(main())
