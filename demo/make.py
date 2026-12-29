"""python demo/make.py: the movements of the demo made for Alex, into demo/alex/, wherever the ready one, made for Sam, does not fit Alex's body.
Finished ones are kept; alex/index.json says which there are. NeuralCharacterEngine has to stand beside this folder."""

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent.parent / "NeuralCharacterEngine")]

import neuralmotion as nm  # noqa: E402
from neuralmotion import figure  # noqa: E402
from neuralmotion.body import Body  # noqa: E402
from neuralmotion.check import worst  # noqa: E402


def main():
    text = (HERE / "main.js").read_text(encoding="utf-8")
    shown = " ".join(re.findall(r"^  \w+: \['[^']+', '([^']+)'\]", text, re.M)).split()
    alex, folder = Body(figure.load("alex")), HERE / "alex"
    folder.mkdir(exist_ok=True)
    for name in shown:
        path = folder / f"{name}.motion.json"
        if path.exists() or name not in nm.library():
            continue
        if not (ready := nm.faults(nm.get(name), alex)):
            continue
        m = nm.make(name, alex, fps=nm.get(name).fps)
        if worst(own := nm.faults(m, alex)) >= worst(ready):
            print(f"{name}: no better, {nm.check.words(own)}")
            continue
        m.save(path)
        print(f"{name}: was {nm.check.words(ready)}; now {nm.check.words(own) or 'good'}", flush=True)
    names = sorted(p.name.removesuffix(".motion.json") for p in folder.glob("*.motion.json"))
    (folder / "index.json").write_text(json.dumps(names) + "\n", encoding="utf-8")
    print(f"{len(names)} of {len(shown)} for Alex, {sum(p.stat().st_size for p in folder.iterdir()) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
