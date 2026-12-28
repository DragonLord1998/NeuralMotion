"""What a home asks for, and which file does it, in a page or anywhere else. NumPy alone.

A wish is what `needs(use)` of NeuralHome gives: {"clip": "sofa_sit", "seat": [x, y, z], "touch": [x, y, z], "head": "right", "up": 0.0,
"reverse": True}. Places are metres from the spot between the feet: to the left, up, ahead.

`index` is what lies in motions/index.json (`ready`, `like`) and, where movements were made to measure (homes.py), also `made`:
{name of the character: names of its files}."""

import hashlib

from nce.motion import Motion


# ---- the other way round ----
def other(role):
    return role[:-1] + {"l": "r", "r": "l"}[role[-1]] if role[-2:] in ("_l", "_r") else role


def mirrored_notes(about):
    """what is written about a movement, when left and right change over"""
    about, flip = dict(about), lambda p: [-p[0], *p[1:]]
    if "feet" in about:
        about["feet"] = {other(f"_{s}")[1]: v for s, v in about["feet"].items()}
    if "face" in about:
        about["face"] = sorted(other(f"_{s}")[1] for s in about["face"])
    if "touch" in about:
        about["touch"] = [dict(t, hand=other(f"_{t['hand']}")[1], **{k: flip(t[k]) for k in ("at", "palm") if k in t}) for t in about["touch"]]
    for k in ("travel", "seat", "ends"):
        if k in about:
            about[k] = flip(about[k])
    if "lie" in about:
        about["lie"] = {"left": "right", "right": "left"}[about["lie"]]
    if "misses" in about:
        about["misses"] = {other(k): v for k, v in about["misses"].items()}
    return about


def like_it(m, bones, turns, hips, **more):
    """a Motion with everything else as in `m`. Turns must go on from picture to picture without a change of sign"""
    more = {**dict(fps=m.fps, loop=m.loop, name=m.name, parts=dict(m.parts), about=dict(m.about)), **more}
    new = Motion(bones, turns[:2], hips[:2], **more)  # it would look at every picture for its sign, and that takes long
    new.turns, new.hips = turns, hips
    return new


def mirrored(m):
    """left and right changed over"""
    return like_it(m, [other(r) for r in m.bones], m.turns * [1, -1, -1, 1], m.hips * [-1, 1, 1], about=mirrored_notes(m.about))


def backwards(m):
    """the way back: it begins where the movement ends"""
    n, about = len(m.hips), {k: v for k, v in m.about.items() if k not in ("feet", "touch", "ends", "travel")}
    names = dict(zip(("in", "loop", "out"), ("out", "loop", "in")))
    parts = {names[k]: [n - 1 - b, n - 1 - a] for k, (a, b) in m.parts.items()}
    return like_it(m, m.bones, m.turns[::-1].copy(), m.hips[::-1] - m.hips[-1] * [1, 0, 1], parts=parts, about=about)


# ---- which file ----
def file_name(wish):
    """of the movement that was made for a wish; the same wish has the same name"""
    text = ";".join(f"{k}={wish[k]}" for k in sorted(wish))
    return f"{wish['clip']}-{hashlib.sha1(text.encode()).hexdigest()[:8]}.motion.json"


def places(wish, index, who, made="moves", ready="../NeuralMotion/motions"):
    """where a movement for this wish may lie, the best one first, as (path, whether it was made for this wish). made, ready: the folders, as
    whoever asks sees them. One made for somebody else is still better than the ready one: it knows the seat"""
    name, there = file_name(wish), index.get("made", {})
    for w in (who, *there):
        if name in there.get(w, ()):
            yield f"{made}/{w}/{name}", True
            break
    clip = wish["clip"] if wish["clip"] in index["ready"] else index["like"].get(wish["clip"])
    if clip:
        yield f"{ready}/{clip}.motion.json", False


def load(wish, index, who, fetch, later=None, **folders):
    """the best movement there is for a wish, None if there is none. fetch(path) gives a Motion, None if it is not to be had, or `later` while
    it is on its way; then the answer is `later` too"""
    for path, fits in places(wish, index, who, **folders):
        m = fetch(path)
        if later is not None and m is later:
            return later
        if m:
            return m if fits else right_way(m, wish)
    return None


def right_way(m, wish):
    """a ready movement: they all lie down with the head to the left, and none is there twice, there and back"""
    m = mirrored(m) if wish.get("head") == "right" else m
    return backwards(m) if wish.get("reverse") else m


def choices(index, uses):
    """for a list to choose from: name, label, and the use of this home it belongs to, if it needs a seat or something to touch. uses: those
    of a Flat of NeuralHome. The movements that the engine has of its own are in it too"""
    from nce import moves

    by, rows = {}, []
    for u in uses:
        by.setdefault(u["clip"], u)
    for name, q in index["ready"].items():
        u = by.get(name)
        if q["needs"] and not u:
            continue  # nobody sits down on nothing
        rows.append(dict(name=name, label=q["label"], **({} if not q["needs"] else dict(thing=u["thing"], what=u["do"]))))
    rows += [dict(name=k, label=v) for k, v in moves.ALL.items() if k not in index["ready"] and k != "idle"]
    return sorted(rows, key=lambda r: r["label"])
