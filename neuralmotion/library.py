"""The ready movements: files in motions/, made by the rules of this package.

    library()                          {name: path}
    get("walk")                        a Motion, as it lies there
    get("chair_sit", character)        made anew for this character, so that feet, seat and hands are exactly right for its body
    get("chair_sit", character, seat=0.50)

Names are those that the flat of NeuralHome uses. For its few movements that are not made yet `like` names the nearest one."""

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


def folder():
    for f in FOLDERS:
        if f.is_dir():
            return f
    raise FileNotFoundError(f"the ready movements are missing: neither {FOLDERS[0]} nor {FOLDERS[1]} is there")


def library():
    """{name: path} of all ready movements"""
    return {p.name.removesuffix(".motion.json"): str(p) for p in sorted(folder().glob("*.motion.json"))}


def like(name):
    """the name of a ready movement for any name that NeuralHome uses; None if there is nothing like it"""
    known = library()
    return name if name in known else LIKE.get(name) if LIKE.get(name) in known else None


def get(name, character=None, **options):
    """a ready movement. With a character, or with options of its rule such as seat= or touch=, it is made anew for that body, which takes
    a few seconds; the file alone fits other bodies about as well as movements usually do"""
    from .rules import make

    own = like(name)
    if own is None:
        raise KeyError(f"there is no movement {name!r}; `python -m neuralmotion list` shows them")
    m = Motion.load(library()[own]) if character is None and not options else make(own, character, **options)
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
