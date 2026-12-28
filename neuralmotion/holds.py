"""motions/holds.json: what the rules know and a movement does not say by itself. fit.py needs it."""

import json

import numpy as np

from .library import folder, library


def straight(curve, near=0.01):
    """a curve as few pictures, [[picture, value], ...], between which it is straight, up to a hundredth"""
    curve = np.asarray(curve, float)
    keep = [0, len(curve) - 1]
    while True:
        off = np.abs(np.interp(np.arange(len(curve)), keep, curve[keep]) - curve)
        if off.max() < near:
            return [[int(k), round(float(curve[k]), 2)] for k in keep]
        keep = sorted({*keep, int(off.argmax())})


def find():
    """holds: for every movement what each hand is at and when ("on": a place of the room, "lap", or a bone of the body), which leg is in the
    air or lies, and when the body rests on something. made_for: the measures of the body that the movements were made for. That is Sam, who is
    CC0"""
    from . import rules
    from .body import SIDES, Body
    from .figure import load
    from .fit import Shape, done

    body, every = Body(load("sam")), {}
    rules.every()
    for name in library():
        f, _, options = rules.MADE[name]
        p, own = f(body, 30, **options), {}
        for s in SIDES:
            a, near = p.arms[s], {}
            for role, _, much in a.near:
                near[role] = np.broadcast_to(np.asarray(much, float), (p.n,))
            hand = {k: straight(v) for k, v in dict(on=a.on, lap=a.lap, **near).items() if np.any(v)}
            own.update({s: hand} if hand else {})
            own.update({f"free_{s}": straight(p.legs[s].free)} if np.any(p.legs[s].free) else {})
        if p.rests:
            own.update(rest=straight(p.rests[0][2]), kind=p.rests[0][0])
        every[name] = own
    return dict(made_for=done(Shape.of(body.c)).table(), holds=every)


def holds():
    """the content of the file"""
    return json.loads((folder() / "holds.json").read_text(encoding="utf-8"))


def write():
    """makes the file anew. Returns its path"""
    d, path = find(), folder() / "holds.json"
    rows = ",\n".join(f'    "{k}": {json.dumps(v, separators=(",", ":"))}' for k, v in d["holds"].items())
    made_for = json.dumps(d["made_for"], separators=(",", ":"))
    path.write_text(f'{{\n  "made_for": {made_for},\n  "holds": {{\n{rows}\n  }}\n}}\n', encoding="utf-8")
    return path
