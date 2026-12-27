"""The ready movements: files in motions/, made by the rules of this package.

    library()                          {name: path}
    get("walk")                        a Motion, as it lies there
    get("chair_sit", character)        made anew for this character: feet on its floor, the seat under it. Hands may miss, see the README
    get("chair_sit", character, seat=0.50)

Names are those that the flat of NeuralHome uses. For its few movements that are not made yet `like` names the nearest one.
`write_index` keeps what a page wants to know before it loads any of them in motions/index.json."""

import json
from pathlib import Path

from nce import Motion

HERE = Path(__file__).resolve().parent
FOLDERS = (HERE / "motions", HERE.parent / "motions")  # installed, or a copy of the repo

# names of NeuralHome without a movement of their own: what comes nearest
LIKE = dict(
    bed_alarm="sleep_stretch",
    bed_bounce="bed_sit",
    bed_fold="low_wipe",
    bed_jump="jump",
    bed_make="low_wipe",
    blanket_off="bed_sleep",
    blanket_up="bed_sleep",
    clothes_fold="table_wipe",
    dress_spin="turn_around",
    jacket_on="dress_smooth",
    pillow_shake="low_wipe",
    shower_face="face_wash",
    sleep_restless="sleep_side",
)
# these two do not do in a home, where the body has to be in the right place: beside the bed one would hop on the floor, or sit down on nothing
ALONE = ("bed_bounce", "bed_jump")


def folder():
    for f in FOLDERS:
        if f.is_dir():
            return f
    raise FileNotFoundError(f"the ready movements are missing: neither {FOLDERS[0]} nor {FOLDERS[1]} is there")


def library():
    """{name: path} of all ready movements"""
    return {p.name.removesuffix(".motion.json"): str(p) for p in sorted(folder().glob("*.motion.json"))}


def index():
    """what the ready movements are, without their pictures. ready: what each is called, whether it needs a seat or something to touch,
    whether it is a loop, and its length; like: what else a home may ask for, and which movement does instead"""
    ready = {}
    for name, path in library().items():
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        about = d["about"]
        needs = next((k for k in ("seat", "touch") if k in about), None)
        ready[name] = dict(label=about.get("label", name), needs=needs, loop=bool(d["loop"]), seconds=round(d["frames"] / d["fps"], 1))
    return dict(ready=ready, like={k: v for k, v in LIKE.items() if v in ready and k not in ALONE})


def write_index():
    """motions/index.json, a movement on every line. Returns its path"""
    parts = []
    for key, rows in index().items():
        lines = ",\n".join(f"    {json.dumps(k)}: {json.dumps(v, ensure_ascii=False)}" for k, v in rows.items())
        parts.append(f'  "{key}": {{\n{lines}\n  }}')
    path = folder() / "index.json"
    path.write_text("{\n" + ",\n".join(parts) + "\n}\n", encoding="utf-8")
    return path


def like(name):
    """the name of a ready movement for any name that NeuralHome uses; None if there is nothing like it"""
    known = library()
    return name if name in known else LIKE.get(name) if LIKE.get(name) in known else None


def get(name, character=None, **options):
    """a ready movement. With a character, or with options of its rule such as seat= or touch=, it is made anew for that body, which takes
    some seconds. If a hand cannot be at its place while the arm stays out of the body, about["misses"] says by how many metres. The file
    alone fits other bodies about as well as movements usually do"""
    own = like(name)
    if own is None:
        raise KeyError(f"there is no movement {name!r}; `python -m neuralmotion list` shows them")
    if character is None and not options:
        m = Motion.load(library()[own])
    else:
        from .rules import make

        m = make(own, character, **options)
    if own != name:
        m.name, m.about["instead_of"] = own, name
    return m


def build(where=None, names=None, character=None, again=False, say=print):
    """writes the files. Finished ones are skipped unless `again`"""
    from . import rules
    from .body import Body
    from .figure import load

    where = Path(where or HERE.parent / "motions")
    where.mkdir(parents=True, exist_ok=True)
    body = Body(character if character is not None else load("sam"))  # Sam is CC0, and so are the files
    rules.every()
    for name in names or sorted(rules.MADE):
        path = where / f"{name}.motion.json"
        if path.exists() and not again:
            continue
        rules.make(name, body).save(path)
        say(f"{name}: {path.stat().st_size // 1000} kB")
    if where.resolve() in FOLDERS:
        write_index()
