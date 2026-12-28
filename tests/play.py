"""What tests/play.mjs compares with: bones as NeuralCharacterEngine works them out, as JSON"""

import json
from pathlib import Path

import nce

HERE = Path(__file__).resolve().parents[1]
WHAT = [("walk", 0.37), ("wave", 1.2), ("squat", 1.9), ("chair_sit", 4.0), ("sofa_lie", 6.0), ("yoga_tree", 3.3), ("hair_brush", 2.05)]
out = {}
for who in ("alex", "sam"):
    c = nce.load(HERE.parent / "NeuralCharacterEngine/examples" / f"{who}.glb")
    moments = []
    for name, seconds in WHAT:
        turns, hips = nce.Motion.load(HERE / "motions" / f"{name}.motion.json").on(c, seconds)
        moments.append(dict(name=name, seconds=seconds, bones=c.matrices(turns, c.places(turns, hips)).ravel().round(7).tolist()))
    out[who] = dict(names=list(c.names), tall=c.tall, height=c.height, moments=moments)
print(json.dumps(out))
