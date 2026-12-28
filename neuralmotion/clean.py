"""Repairs a movement for one character: calm where it trembles, joints in their range, feet that stay where they stand, nothing
under the floor or inside the body, hands at the places they touch.

Generated and recorded movements all have the same faults once they are played on another body. The legs of the new body are longer or
shorter, so its feet slide; its hips are wider, so its hands go through them. That is why the repair needs the character."""

import numpy as np
from nce import Motion
from scipy.ndimage import maximum_filter1d, median_filter

from . import limbs, limits
from .apart import ROOM, gap, part_ways, parts
from .body import LEG, SIDES, Body
from .turns import back, between, filled, heading, matrices, quats, ramp, resample, soft, spans, steady, unit, vectors, yaw

SLOW, FAST = 0.22, 0.50  # m/s: a foot slower than this stands; one that stood goes on standing up to the second
LOW, HIGH = 0.030, 0.055  # metres above the floor, the same way
STRIKE, NEAR = 0.07, 0.08  # seconds before that in which it may be down already, and metres from where it will stand


def default(character):
    from .figure import load

    return character if isinstance(character, Body) else Body(character if character is not None else load())


# ---- calm ----
def despike(q, loop=False, most=12.0):
    """pictures in which a bone jumps away and back again are taken from their neighbours. q: n x bones x 4"""
    n, mode = len(q), "wrap" if loop else "nearest"
    if n < 7:
        return q
    middle = median_filter(q, size=(5, 1, 1), mode=mode)
    middle = middle / np.linalg.norm(middle, axis=-1, keepdims=True)
    off = np.degrees(2 * np.arccos(np.clip(np.abs((q * middle).sum(-1)), 0, 1)))
    bad = off > np.maximum(most, 6 * np.median(off, axis=0))
    return np.where(bad[..., None], middle, q)


def smooth(x, fps, much=1.0, loop=False):
    """takes the trembling out and leaves quick movements quick. x: n x anything.

    Trembling is always there and small; a snap is short and large. So both a wide and a narrow filter are worked out, and wherever
    they differ much more than they usually do, the narrow one counts"""
    shape, x = x.shape, x.reshape(len(x), -1, x.shape[-1])
    wide, narrow = soft(x, 0.085 * fps * much, loop), soft(x, 0.022 * fps * much, loop)
    d = np.linalg.norm(narrow - wide, axis=-1)
    d = soft(maximum_filter1d(d, int(0.13 * fps) | 1, axis=0, mode="wrap" if loop else "nearest"), 0.05 * fps, loop)
    usual = np.median(d, axis=0) + 1e-6
    snap = ramp((d / usual - 1.8) / 2.5)[..., None]
    return (wide * (1 - snap) + narrow * snap).reshape(shape)


def calm(body, R, hips, fps, much=1.0, loop=False):
    q = smooth(steady(despike(steady(quats(R)), loop)), fps, much, loop)
    return matrices(q), smooth(hips[:, None], fps, much, loop)[:, 0]


# ---- where the feet stand ----
def travel(motion, tall):
    """how far, in metres a second, the floor runs under a movement that walks on the spot"""
    way = motion.about.get("travel")
    return np.array([way[0], 0.0, way[1]]) * tall / motion.seconds if way and motion.loop else np.zeros(3)


def going(motion, body, hips):
    """hips of a loop that walks on the spot, as they are when it really goes"""
    return hips + np.arange(len(hips))[:, None] / motion.fps * travel(motion, body.tall)


def contacts(body, R, P, fps, loop=False, drift=0.0):
    """{'l': n x 2}: does the heel, does the ball of the foot stand on the floor? drift: metres a second the floor moves"""
    out, k = {}, body.tall / 0.88
    n = len(R)
    lap = (np.zeros(3) + drift) * n / fps  # how far a loop comes
    for s in SIDES:
        rows = []
        for x in body.foot(s, R, P)[:2]:
            x = x + np.arange(n)[:, None] / fps * drift
            v = np.gradient(x, axis=0) * fps
            if loop:  # a loop goes on at its end
                y = np.concatenate((x[-1:] - lap, x, x[:1] + lap))
                v = (y[2:] - y[:-2]) / 2 * fps
            v = np.linalg.norm(soft(v, 0.03 * fps, loop), axis=1)
            sure, may = (v < SLOW * k) & (x[:, 1] < LOW * k), (v < FAST * k) & (x[:, 1] < HIGH * k)
            on = np.zeros(n, bool)
            for a, b in spans(may, 1, loop):
                i = np.arange(a, b) % n
                on[i] = sure[i].any()
            for a, b in spans(on, 2, loop):  # a strike is too fast for that, all the more once it was calmed: who is down and in place stands
                i = np.arange(a, b)
                place = np.median((x[i % n] + (i // n)[:, None] * lap)[:, [0, 2]], 0)
                for j in range(a - 1, a - 1 - round(STRIKE * fps), -1):
                    y = x[j % n] + j // n * lap
                    if not (loop or j >= 0) or y[1] > LOW * k or np.linalg.norm(y[[0, 2]] - place) > NEAR * k:
                        break
                    on[j % n] = True
            rows.append(on)
        out[s] = np.stack(rows, 1)
    return out


def noted(motion):
    """contacts that the movement brings along in its notes: {'l': [[from, to, 'heel' | 'ball' | 'flat'], ...]}"""
    notes, n = motion.about.get("feet"), len(motion.hips)
    if not notes:
        return None
    out = {s: np.zeros((n, 2), bool) for s in SIDES}
    for s in SIDES:
        for a, b, *how in notes.get(s, ()):
            how = how[0] if how else "flat"
            i = np.arange(int(a), int(b))
            i = i % n if motion.loop else i[i < n]
            out[s][i, 0] |= how != "ball"
            out[s][i, 1] |= how != "heel"
    return out


def note(on, loop=False):
    """the same the other way round, for the notes of a file"""
    out = {}
    for s in SIDES:
        rows = []
        for how, x in (("flat", on[s][:, 0] & on[s][:, 1]), ("heel", on[s][:, 0] & ~on[s][:, 1]), ("ball", on[s][:, 1] & ~on[s][:, 0])):
            rows += [[a, b, how] for a, b in spans(x, 1, loop)]
        out[s] = sorted(rows)
    return out


def floor(body, R, hips, on):
    """moves a movement up or down as a whole until the feet that stand are on the floor"""
    P = body.places(R, hips)
    low = [body.under(s, R, P)[on[s].any(1)] for s in SIDES]
    low = np.concatenate(low)
    if not len(low):
        low = np.array([min(body.under(s, R, P).min() for s in SIDES)])
    return hips - [0, np.median(low), 0]


def lock(body, R, hips, on, fps, loop=False, flatten=True, rounds=5, aside=None):
    """feet stay where they stand. on: see `contacts`. aside: {'l': n x 2, ...}: metres by which a foot has to make room for the other leg"""
    R, n, roles = R.copy(), len(R), body.roles
    P = body.places(R, hips)
    goals, offs, stands = {}, {}, {}
    for s in SIDES:
        foot, o, flat = roles[f"foot_{s}"], body.feet[s], body.flat[s]
        any_, both = on[s].any(1), on[s].all(1)
        look = np.unwrap(heading(R[:, foot]))
        ball = P[:, foot] + R[:, foot] @ o["ball"]
        heel = P[:, foot] + R[:, foot] @ o["heel"]
        # where the ball is when the foot is flat: a foot on its heel shows it by its heel
        d = o["ball"] - o["heel"]
        print_ = np.where(on[s][:, 1:], ball, heel + np.einsum("nab,b->na", yaw(look) @ flat, d))[:, [0, 2]]
        off, way, known, held = np.zeros((n, 2)), np.zeros((n, 1)), np.zeros(n, bool), np.zeros(n, bool)
        for a, b in spans(any_, 2, loop):
            i = np.arange(a, b) % n
            sure = both[i] if both[i].any() else np.ones(len(i), bool)
            known[i] = True
            off[i] = np.median(print_[i][sure], 0) - print_[i]
            if aside is not None:  # the whole step, or it would slide
                k = np.linalg.norm(aside[s][i], axis=1).argmax()
                off[i] += aside[s][i][k]
        for a, b in spans(both, 2, loop):  # only a flat foot keeps its direction: on the ball one may turn round
            i = np.arange(a, b) % n
            held[i], way[i, 0] = True, np.angle(np.exp(1j * (np.median(look[i]) - look[i])))
        off, way = filled(off, known, loop), filled(way, held, loop)[:, 0]
        if aside is not None:
            off += np.where(known[:, None], 0, aside[s])
        turn = yaw(way)
        body.turn(R, foot, turn)
        if flatten:  # heel and ball both on the floor: the foot is level, whatever it was
            much = soft(both.astype(float), 1.2, loop)
            level = yaw(np.unwrap(heading(R[:, foot]))) @ flat
            body.turn(R, foot, between(R[:, foot], level, np.clip(much * 1.05, 0, 1)) @ back(R[:, foot]))
            if f"toes_{s}" in roles:
                t = roles[f"toes_{s}"]
                much = np.clip(soft(on[s][:, 1].astype(float), 1.2, loop) * 1.05, 0, 1)
                body.turn(R, t, between(R[:, t], yaw(np.unwrap(heading(R[:, foot]))) @ flat, much) @ back(R[:, t]))
        new = ball.copy()
        new[:, [0, 2]] += off
        # a foot that stands on its heel alone is held there: the ball goes where the heel puts it
        by_heel = heel + np.einsum("nab,b->na", (yaw(look) - yaw(look + way)) @ flat + R[:, foot], d)
        by_heel[:, [0, 2]] += off
        only = np.clip(soft((on[s][:, 0] & ~on[s][:, 1]).astype(float), 0.8, loop), 0, 1)[:, None]
        new = new * (1 - only) + by_heel * only
        goals[s], offs[s], stands[s] = new, off, any_
    hips = hips.copy()
    hips[:, [0, 2]] += soft(np.mean([offs[s] for s in SIDES], 0), 0.17 * fps, loop)
    for k in range(rounds):
        hips = hips - [0, 1, 0] * lower(body, R, hips, goals, loop)[:, None]
        P = body.places(R, hips)
        for s in SIDES:
            foot = roles[f"foot_{s}"]
            goal = goals[s] - np.einsum("nab,b->na", R[:, foot], body.feet[s]["ball"])
            limbs.move(body, R, P, [f"{r}_{s}" for r in LEG], goal)
        if k == rounds - 1:
            break
        P = body.places(R, hips)
        for s in SIDES:  # down to the floor where they stand, up to it where they would go under it
            low = body.under(s, R, P)
            up = np.where(low < 0, low, low * np.clip(soft(stands[s].astype(float), 0.8, loop) * 1.2, 0, 1))
            goals[s][:, 1] -= up if k > 1 else np.minimum(soft(up, 0.8, loop), up)
    return R, hips


def lower(body, R, hips, goals, loop):
    """how much the hips must come down so that both legs reach"""
    need = np.zeros(len(R))
    for s in SIDES:
        foot = body.roles[f"foot_{s}"]
        H = hips + np.einsum("nab,b->na", R[:, body.roles["hips"]], body.at(f"thigh_{s}") - body.at("hips"))
        A = goals[s] - np.einsum("nab,b->na", R[:, foot], body.feet[s]["ball"])
        d = (H - A) * [1, 0, 1]
        most = 0.996 * body.leg(s)
        need = np.maximum(need, H[:, 1] - A[:, 1] - np.sqrt(np.maximum(most**2 - (d * d).sum(1), 0.04 * most**2)))
    if not need.any():
        return need
    return soft(maximum_filter1d(need, 9, mode="wrap" if loop else "nearest"), 1.6, loop)


def above_floor(body, R, hips, loop=False):
    """hands that would go through the floor stop on it"""
    parts(body)
    for _ in range(3):
        P = body.places(R, hips)
        for s in SIDES:
            low = body.lowest(f"lower_{s}", R, P)
            if low.min() < -0.001:
                j = body.roles[f"hand_{s}"]
                up = np.maximum(maximum_filter1d(-low + 0.001, 3), 0)
                limbs.move(body, R, P, limbs.limb(f"hand_{s}"), P[:, j] + [0, 1, 0] * np.maximum(soft(up, 1.0, loop), np.maximum(-low, 0))[:, None])
                P = body.places(R, hips)
    return R


# ---- everything ----
def clean(motion, character=None, loop=None, calmer=1.0, feet=True, limit=True, apart=True, room=ROOM, level=True, touches=None, on=None):
    """a movement, repaired for this character (the example character if none is given)

    loop      True: the best stretch for a loop is looked for and closed, see loops.py
    calmer    how much trembling is taken out, 0 for none
    feet      feet stay where they stand, and nothing is under the floor
    limit     joints stay in the range of a person
    apart     arms and legs stay out of the body, `room` metres from it
    touches   [dict(hand='r', start=1.0, end=2.0, at=[x, y, z]), ...] in seconds and metres; usually from the notes of the movement. In the
              ready movements `palm` says where the palm is at `start`: from there it goes on as it did
    on        contacts of the feet if they are known: {'l': n x 2 (heel, ball), 'r': ...}"""
    from . import loops

    body = default(character)
    if loop and not motion.loop:
        motion, on = loops.loop(motion), None
    fps, round_ = motion.fps, motion.loop
    R, hips = body.open(motion)
    hips = going(motion, body, hips) if round_ else hips
    drift = travel(motion, body.tall)
    touches = [dict(t) for t in (touches if touches is not None else motion.about.get("touch", ()))]
    for t in touches:
        if "palm" in t:
            h = body.roles[f"hand_{t['hand']}"]
            palm = body.places(R, hips)[:, h] + R[:, h] @ body.palm(t["hand"])
            t["path"] = palm - palm[int(round(t.get("start", 0.0) * fps))]
    if calmer:
        still = hips - np.arange(len(hips))[:, None] / fps * drift
        R, still = calm(body, R, still, fps, calmer, round_)
        hips = still + np.arange(len(hips))[:, None] / fps * drift
    if limit:
        R = limits.limit(body, R, round_)
    hips = hips - np.arange(len(hips))[:, None] / fps * drift
    if feet:
        given = on if on is not None else noted(motion)
        for _ in range(2):  # the floor is found by the feet that stand, and these by the floor
            stand = given or contacts(body, R, body.places(R, hips), fps, round_, drift)
            hips = floor(body, R, hips, stand) if level else hips
        if apart:
            R, hips = part_ways(body, R, hips, round_, True, room)
        R, hips = stand_apart(body, R, hips, stand, fps, round_, drift, room if apart else None)
    if apart:
        R, hips = part_ways(body, R, hips, round_, False, room)
    if feet:
        R = above_floor(body, R, hips, round_)
    for t in touches:
        R, hips = touch(body, R, hips, fps, t)
    new = body.close(motion, R, hips)
    if feet:
        new.about["feet"] = note(stand, round_)
    return new


def stand_apart(body, R, hips, on, fps, loop, drift, room):
    """`lock`, and where one leg would then go through the other, the feet stand a little further apart"""
    aside, touched = {s: np.zeros((len(R), 2)) for s in SIDES}, False
    for k in range(4):
        new, at = walk_lock(body, R, hips, on, fps, loop, drift, aside if touched else None)
        if room is None or k == 3:
            break
        far, _, way = gap(body, "leg_l", "leg_r", new, body.places(new, at))
        need = np.maximum(maximum_filter1d(np.clip(0.003 - far, 0, 0.08), 7, mode="wrap" if loop else "nearest"), 0)
        if need.max() < 0.004:
            break
        touched = True
        # to the side a leg may go: away from the other foot, seen from the hips
        out = yaw(heading(new[:, body.roles["hips"]]))[:, :, 0]
        out = unit(way * [1, 0, 1] + 0.6 * out)[:, [0, 2]]
        for s, sign in (("l", 1), ("r", -1)):
            other = on["r" if s == "l" else "l"].any(1)
            mine = on[s].any(1)
            share = np.where(mine & ~other, 0.0, np.where(other & ~mine, 1.0, 0.5))
            aside[s] = aside[s] + soft(sign * out * (need * share)[:, None], 1.5, loop) * 1.6
    return new, at


def walk_lock(body, R, hips, on, fps, loop, drift, aside=None):
    """`lock` for a loop that may walk on the spot: the feet are fixed to the floor that runs under it"""
    if not np.any(drift):
        return lock(body, R, hips, on, fps, loop, aside=aside)
    # three rounds one after the other, really walking; the middle one has no ends
    n = len(R)
    k = np.arange(3 * n)
    far = k[:, None] / fps * drift
    thrice = lambda x: {s: np.concatenate([x[s]] * 3) for s in SIDES} if x else None
    R3, h3 = lock(body, np.concatenate([R] * 3), np.concatenate([hips] * 3) + far, thrice(on), fps, aside=thrice(aside))
    return R3[n : 2 * n], (h3 - far)[n : 2 * n]


def touch(body, R, hips, fps, note):
    n, t = len(R), np.arange(len(R)) / fps
    place = np.asarray(note["at"], float)
    if "palm" in note:
        place = np.asarray(note["palm"]) + note["path"]
    a, b, ease = note.get("start", 0.0), note.get("end", n / fps), note.get("ease", 0.6)
    w = np.minimum(ramp(1 - (a - t) / ease), ramp(1 - (t - b) / ease))
    return limbs.pull(body, R, hips, {f"hand_{note['hand']}": (np.broadcast_to(place, (n, 3)), w)})


# ---- how good it is ----
def sliding(motion, character=None, on=None):
    """how far feet that stand move, in millimetres: the mean over all steps, and the worst one. on: count these contacts, for a fair
    comparison of a movement before and after its repair"""
    body = default(character)
    R, hips = body.open(motion)
    P = body.places(R, hips)
    drift = travel(motion, body.tall)
    on = on or noted(motion) or contacts(body, R, P, motion.fps, motion.loop, drift)
    n, out = len(R), []
    for s in SIDES:
        for k, x in enumerate(body.foot(s, R, P)[:2]):
            for a, b in spans(on[s][:, k], 3, motion.loop):
                i = np.arange(a, b)
                y = (x[i % n] + i[:, None] / motion.fps * drift)[:, [0, 2]]
                out.append(np.linalg.norm(y - np.median(y, 0), axis=1).max() * 1000)
    return dict(mean=float(np.mean(out)), worst=float(np.max(out)), steps=len(out)) if out else dict(mean=0.0, worst=0.0, steps=0)


def jolts(motion, character=None, rate=30, flesh=0.06):
    """{joint: g}, the hardest first: the largest acceleration of every joint and of the flesh round it (metres from the joint), at `rate`
    moments a second. The moments may fall anywhere between two pictures, which are blended as the engine blends them. A landing is hard at
    the foot; a single picture that lies beside its neighbours is hard anywhere"""
    body = default(character)
    n, step, most = len(motion.hips), motion.fps / rate, {}
    turns, hips = (np.concatenate((x, x[:1])) for x in (motion.turns, motion.hips))  # a loop goes back to its first picture
    turns = steady(turns)
    named = {j: r for r, j in body.roles.items() if not r.startswith(("thumb", "index", "middle", "ring", "little", "eye"))}
    for shift in (0, 0.25, 0.5, 0.75):
        at = (np.arange(-1, np.ceil(n / step) + 2) + shift) * step
        at = at % n if motion.loop else np.clip(at, 0, n - 1)  # before and after it, the character is still
        R, H = body.open(Motion(motion.bones, resample(turns, at), resample(hips, at), rate))
        P, R = body.places(R, H)[:, list(named)], R[:, list(named)]
        P = np.stack([P] + [P + flesh * R[..., k] for k in range(3)])
        g = np.linalg.norm(P[:, 2:] - 2 * P[:, 1:-1] + P[:, :-2], axis=-1).max((0, 1)) * rate**2 / 9.81
        for role, much in zip(named.values(), g):
            most[role] = max(most.get(role, 0.0), float(much))
    return dict(sorted(most.items(), key=lambda x: -x[1]))


def under_floor(body, R, P):
    """how deep trunk, arms or soles are in the floor at worst, in metres"""
    parts(body)
    return max(0.0, *(-float(body.lowest(k, R, P).min()) for k in ("core", "lower_l", "lower_r", "sole_l", "sole_r") if k in body.parts))


def report(motion, character=None, on=None):
    """everything that can be wrong, in numbers"""
    from . import loops
    from .apart import depth

    body = default(character)
    R, hips = body.open(motion)
    P = body.places(R, hips)
    slide = sliding(motion, body, on)
    v = np.linalg.norm(vectors(back(R[:-1]) @ R[1:]), axis=-1) * motion.fps
    return dict(
        slide_mm=round(slide["mean"], 1),
        slide_worst_mm=round(slide["worst"], 1),
        under_floor_mm=round(under_floor(body, R, P) * 1000, 1) + 0.0,
        inside_mm=round(max(float(d.max()) for d in depth(motion, body).values()) * 1000, 1),
        beyond_joints_deg=round(max(limits.over(motion, body).values(), default=0.0), 1),
        fastest_deg_s=round(float(np.degrees(v.max())), 0),
        jolt_g=round(max(jolts(motion, body).values()), 1),
        **(dict(seam=round(loops.seam(motion), 2)) if motion.loop else {}),
    )


__all__ = ["clean", "contacts", "jolts", "report", "resample", "sliding", "smooth"]
