"""python -m neuralmotion <what to do>; every one of them explains itself with --help"""

import argparse
import sys
from pathlib import Path


def body_of(args):
    from .body import Body
    from .figure import load

    return Body(load(args.character))


def numbers(m, body, on=None):
    from .clean import report

    r = report(m, body, on)
    words = f"feet slide {r['slide_mm']} mm, worst {r['slide_worst_mm']}; under the floor {r['under_floor_mm']} mm; "
    words += f"limbs inside the body {r['inside_mm']} mm; joints beyond their range {r['beyond_joints_deg']} degrees; "
    words += f"hardest jolt {r['jolt_g']} g"
    return words + (f"; jolt at the seam {r['seam']} x" if "seam" in r else "")


def repaired(m, args, body, on=None):
    from .clean import clean

    if args.start or args.end:
        from .edit import cut

        m = cut(m, args.start or 0.0, args.end)
        on = None
    return clean(m, body, loop=args.loop, calmer=args.calmer, on=on)


def do_clean(args):
    from .clean import noted
    from .convert import load

    body = body_of(args)
    m = load(args.source, clip=int(args.clip) if args.clip.isdigit() else args.clip, fps=args.fps, take=args.take)
    print("before:", numbers(m, body))
    new = repaired(m, args, body, noted(m))
    print("after: ", numbers(new, body))
    written(new, args.target, body)


def written(m, path, body):
    from .convert import to_bvh

    if str(path).lower().endswith(".bvh"):
        to_bvh(m, body.c, path)
    else:
        m.save(path)
    print(f"wrote {path}: {m.seconds:.2f} s{', a loop' if m.loop else ''}")


def do_convert(args):
    from .convert import load

    m = load(args.source, clip=int(args.clip) if args.clip.isdigit() else args.clip, fps=args.fps, take=args.take)
    written(m, args.target, body_of(args) if args.target.lower().endswith(".bvh") else None)


def do_make(args):
    from .generate import generate

    body = body_of(args)
    text = args.text[0] if len(args.text) == 1 else [(s, args.seconds) for s in args.text]
    m = generate(
        text,
        args.seconds,
        args.tries,
        save=args.raw,
        seed=args.seed,
        model=args.model,
        steps=args.steps,
        device=args.device,
        sentences=args.sentences,
    )
    print("before:", numbers(m, body))
    m = repaired(m, args, body)
    print("after: ", numbers(m, body))
    written(m, args.target, body)


def do_read(args):
    from .generate import KEPT, numbers_of

    known = numbers_of(args.text, args.sentences)
    print(f"{len(known)} sentences in {args.sentences or KEPT}")


def do_rule(args):
    from .rules import make

    options = {}
    for x in args.options:
        k, _, v = x.partition("=")
        try:
            v = [float(y) for y in v.split(",")]
            options[k] = v[0] if len(v) == 1 else v
        except ValueError:
            options[k] = v
    body = body_of(args)
    m = make(args.name, body, **options)
    print(numbers(m, body))
    written(m, args.target or f"{args.name}.motion.json", body)


def do_list(args):
    from nce import Motion

    from .library import library

    for name, path in library().items():
        m = Motion.load(path)
        print(f"{name:16} {m.seconds:5.1f} s  {'loop' if m.loop else 'in, loop, out' if m.parts else 'once':14} {m.about.get('label', '')}")


def do_index(args):
    from .library import write_index

    if args.made:
        from .homes import write

        made = write(args.made)["made"]
        return print(f"wrote {Path(args.made) / 'index.json'}: " + (", ".join(f"{k} {len(v)}" for k, v in made.items()) or "none are made yet"))
    from .holds import write as write_holds

    print(f"wrote {write_index()} and {write_holds()}")


def do_home(args):
    from .homes import run

    say = lambda text: print(text, flush=True)
    run(args.character, args.homes, args.folder, args.processes, [x for x in args.only.split(",") if x], args.minutes, say)


def do_key(args):
    from .homes import key

    print(key(args.characters))


def do_show(args):
    from . import show
    from .library import library

    known = {} if args.files and all(Path(f).exists() for f in args.files) else library()
    files = [known.get(f, f) for f in args.files] or list(known.values())
    if missing := [f for f in files if not Path(f).exists()]:
        raise FileNotFoundError(f"there is no movement and no file {', '.join(missing)}")
    if args.save:
        show.save(args.save, files, args.character)
        print(f"wrote {args.save}")
    else:
        show.serve(files, args.character, args.port, not args.quiet)


def do_report(args):
    from .convert import load

    body = body_of(args)
    for f in args.files:
        print(f"{f}: {numbers(load(f), body)}")


def main(words=None):
    p = argparse.ArgumentParser(prog="python -m neuralmotion", description="Text in, clean character animation out.")
    every = p.add_subparsers(dest="what", required=True, metavar="what")

    def add(name, do, text, target=None):
        q = every.add_parser(name, help=text, description=text)
        q.set_defaults(do=do)
        q.add_argument("--character", help="a .glb or .vrm file, alex, or sam; without it an example character, or a plain figure")
        return q

    def of_file(q):
        q.add_argument("source", help=".bvh, .glb, .vrm, .npz of ARDY, or .motion.json")
        q.add_argument("target", help=".motion.json, or .bvh")
        q.add_argument("--clip", default="0", help="which movement of a .glb file: number or name")
        q.add_argument("--take", type=int, help="which try of an .npz file; without it the best one")
        q.add_argument("--fps", type=float, default=30)

    def of_repair(q):
        q.add_argument("--loop", action="store_true", help="find the stretch that repeats best, and close it")
        q.add_argument("--start", type=float, help="seconds: leave out what comes before")
        q.add_argument("--end", type=float, help="seconds: leave out what comes after")
        q.add_argument("--calmer", type=float, default=1.0, help="how much is smoothed: 0 nothing, 1 usual")

    q = add("clean", do_clean, "repair a movement: feet that stand, limbs out of body and floor, joints in their range")
    of_file(q)
    of_repair(q)
    q = add("make", do_make, "make a movement from a sentence, with NVIDIA ARDY")
    q.add_argument("text", nargs="+", help="one sentence, or several, each for --seconds")
    q.add_argument("target")
    q.add_argument("--seconds", type=float, default=4.0)
    q.add_argument("--tries", type=int, default=4)
    q.add_argument("--seed", type=int, default=0)
    q.add_argument("--steps", type=int, help="fewer are quicker and rougher")
    q.add_argument("--model", default="soma", help="soma or core")
    q.add_argument("--device", help="cuda:0 or cpu")
    q.add_argument("--raw", help="also keep all tries, as .npz")
    q.add_argument("--sentences", help="file with sentences that have been read")
    of_repair(q)
    q = add("read", do_read, "read sentences for `make` on a computer with 16 GB of memory to spare")
    q.add_argument("text", nargs="+")
    q.add_argument("--sentences")
    q = add("rule", do_rule, "make one of the ready movements anew, with other numbers")
    q.add_argument("name")
    q.add_argument("options", nargs="*", help="such as speed=1.5 or touch=0.1,1.2,0.4")
    q.add_argument("--target")
    q = add("convert", do_convert, "only change the format, repair nothing")
    of_file(q)
    q = add("show", do_show, "show movements in the browser")
    q.add_argument("files", nargs="*", help="files or names of ready movements; without any, all ready ones")
    q.add_argument("--save", help="write one .html file instead")
    q.add_argument("--port", type=int, default=8137)
    q.add_argument("--quiet", action="store_true", help="do not open the browser")
    q = add("report", do_report, "say in numbers what is wrong with a movement")
    q.add_argument("files", nargs="+")
    add("list", do_list, "the ready movements")
    q = add(
        "index",
        do_index,
        "write motions/index.json and holds.json anew, what a page has to know of the ready movements; needed after every change of motions/",
    )
    q.add_argument("--made", metavar="FOLDER", help="instead: index.json of a folder with movements made by `home`, a folder for each character")
    q = every.add_parser("home", help="make every movement that a home of NeuralHome asks for, to measure for a character")
    q.set_defaults(do=do_home)
    q.add_argument("character", help="a .glb or .vrm file, alex, or sam")
    q.add_argument("homes", nargs="+", metavar="home", help="a plan of NeuralHome, such as home/flat.json")
    q.add_argument("folder")
    q.add_argument("--processes", type=int, default=1)
    q.add_argument("--only", default="", help="only the movements of these things, with commas between them")
    q.add_argument("--minutes", type=float, default=0, help="stop after this time, whatever is still missing")
    q = every.add_parser("key", help="a word that changes as soon as `home` would make other movements")
    q.set_defaults(do=do_key)
    q.add_argument("characters", nargs="+")
    args = p.parse_args(words)
    try:
        args.do(args)
    except (ValueError, OSError, KeyError, RuntimeError) as problem:
        text = problem.args[0] if isinstance(problem, KeyError) and problem.args else problem
        sys.exit(f"neuralmotion: {text}")


if __name__ == "__main__":
    main()
