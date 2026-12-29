"""Movements made to measure for a character and a home: every seat, tap and door of its plan, by the rules of this package. Needs NeuralHome.
And those that need nothing of a home, such as a squat, if the ready one does not fit this body.

    python -m neuralmotion home alex.glb ../NeuralHome/home/flat.json moves/alex

One takes about a quarter of a minute on an old laptop. Finished ones are kept, so a second run only makes what is new; with --minutes it
stops in time, and the next run goes on. What does not come out well (check.py) is left out if the ready movement is no worse on this body, and
that one is taken; a file with the ending .why says what was wrong, and keeps it from being made in every run again.

    python -m neuralmotion key *.glb                 another word as soon as such movements would come out differently, for whoever keeps them
    python -m neuralmotion index --made moves        moves/index.json: what there is, for a page (see wishes.py)"""

import hashlib
import inspect
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

from .check import faults, words, worst
from .library import ALONE, LIKE, get, index
from .wishes import backwards, file_name

FPS = 30
body = None


def begin(path):
    global body
    from . import rules
    from .body import Body
    from .figure import load

    rules.every()
    body = Body(load(path))


def make(job):
    """one movement; if a rule cannot do it, the ready movement is taken instead"""
    try:
        return made(*job)
    except Exception as why:  # whatever it is, the others are still worth making
        return f"{Path(job[1]).name}: FAILED, {type(why).__name__}: {why}"


def made(w, to):
    from . import edit, rules

    began, w = time.process_time(), dict(w)
    clip, reverse, head = w.pop("clip"), w.pop("reverse", False), w.pop("head", "left")
    name = clip if clip in rules.MADE else LIKE.get(clip)
    if name not in rules.MADE:
        return f"{clip}: there is no movement like it"
    if not w and not faults(get(name), body):
        Path(to).with_suffix(".why").write_text("the ready one is good for this body\n", encoding="utf-8")
        return f"{Path(to).name}: not needed"
    knows = inspect.signature(rules.MADE[name][0]).parameters
    w = {k: v for k, v in w.items() if k in knows}
    if head == "right" and "seat" in w:  # the rules lie down with the head to the left
        w["seat"] = [-w["seat"][0], *w["seat"][1:]]
    m = rules.make(name, body, fps=FPS, **w)
    more = ""
    if found := faults(m, body):
        ready = faults(get(name), body, w)
        more = f", {words(found)}. The ready one: {words(ready) or 'good'}"
        if worst(ready) <= worst(found):
            Path(to).with_suffix(".why").write_text(more[2:] + "\n", encoding="utf-8")
            return f"{Path(to).name}: left out{more}"
    if head == "right":
        m = edit.mirror(m)
    if reverse:
        m = backwards(m)
    m.about["made for"] = clip
    half = Path(to).with_suffix(".half")  # whoever stops this never leaves a broken file
    m.save(half)
    half.replace(to)
    return f"{Path(to).name}: {time.process_time() - began:.0f} s{more}"


def wishes(plan):
    """everything that the things of a home ask for"""
    from neuralhome import needs

    return [(t, w) for t in plan["things"] for u in t["uses"] for _, w in needs(u)]


def missing(todo, folder):
    """of these wishes by file name, what is still to be made"""
    return [(w, str(folder / n)) for n, w in todo if not (folder / n).exists() and not (folder / n).with_suffix(".why").exists()]


def jobs(plan, folder):
    todo = {file_name(w): w for _, w in wishes(plan)}
    # seats first: there a movement that does not fit is seen most
    return missing(sorted(todo.items(), key=lambda i: ("seat" not in i[1], i[0])), folder)


def anywhere(folder):
    """the same for the movements that need no seat and nothing to touch"""
    return missing([(file_name(w := dict(clip=name)), w) for name, q in index()["ready"].items() if not q["needs"]], folder)


def key(characters):
    """from the characters, the files of this package that make movements, and which movement stands for which; not from its lists and texts"""
    from . import rules

    rules.every()
    package = __package__ + "."
    files = [
        m.__file__ for name, m in sorted(sys.modules.items()) if name.startswith(package) and name not in (package + "library", package + "__main__")
    ]
    like = json.dumps(LIKE, sort_keys=True)
    return hashlib.sha256(b"".join(Path(f).read_bytes() for f in [*files, *sorted(characters)]) + like.encode()).hexdigest()[:20]


def write(folder):
    """index.json in the folder in which the folders of the characters lie: the ready movements, and which files were made for whom"""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    own = {p.name: sorted(q.name for q in p.glob("*.motion.json")) for p in sorted(folder.iterdir()) if p.is_dir()}
    d = dict(**index(), made=own)
    (folder / "index.json").write_text(json.dumps(d, separators=(",", ":")), encoding="utf-8")
    return d


def holes(index, homes):
    """what the plans of these homes ask for and nobody can do: {name of the movement: a thing that needs it}"""
    known = {*index["ready"], *index["like"], *ALONE}
    return {w["clip"]: t["name"] for h in homes for t, w in wishes(h) if w["clip"] not in known}


def run(character, homes, folder, processes=1, only=(), minutes=0, say=print):
    """makes what is missing in the folder. only: the names of things; minutes: stop after this time, whatever is still missing"""
    folder, todo = Path(folder), []
    folder.mkdir(parents=True, exist_ok=True)
    for h in homes:
        plan = json.loads(Path(h).read_text(encoding="utf-8"))
        if only:
            plan["things"] = [t for t in plan["things"] if t["id"] in only]
        todo += [j for j in jobs(plan, folder) if j not in todo]
    if not only:
        todo = anywhere(folder) + todo
    say(f"{len(todo)} movements to make")
    end = time.monotonic() + 60 * minutes if minutes else float("inf")
    with mp.get_context("spawn").Pool(processes, begin, (character,)) as pool:
        lines = pool.imap_unordered(make, todo)
        for k in range(len(todo)):
            try:
                line = lines.next(None if end == float("inf") else max(0.01, end - time.monotonic()))
            except mp.TimeoutError:
                say(f"The time is over: {len(todo) - k} are left for the next run")
                break
            say(f"{k + 1}/{len(todo)} {line}")
