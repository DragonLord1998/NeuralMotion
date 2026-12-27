"""Takes, makes, damages, repairs and joins movements, and writes a page to look at them:

python examples/first_steps.py      writes first_steps.html next to this file"""

from pathlib import Path

import neuralmotion as nm
import numpy as np
from nce import Motion
from neuralmotion import figure, show

here = Path(__file__).parent
body = figure.load()  # the example character; or nce.load("yours.glb")

# a ready movement, made anew for this body and a stool of 60 cm
stool = nm.get("chair_sit", body, seat=0.60)
print("a high stool: ", nm.report(stool, body))

# a bad recording: the feet slide 3 cm to and fro
walk = nm.get("walk")
t = np.arange(len(walk.hips))[:, None] / walk.fps
bad = Motion(walk.bones, walk.turns, walk.hips + 0.035 * np.sin(6 * t) * [1, 0, 1], walk.fps, True, "sliding", {}, {"travel": walk.about["travel"]})
good = nm.clean(bad, body)
print("before repair:", nm.report(bad, body))
print("after repair: ", nm.report(good, body))

# one after the other
both = nm.edit.join(nm.get("wave"), nm.get("bow"))
both.name = "wave_and_bow"

files = []
for name, m in {"stool": stool, "before": bad, "after": good, "wave_and_bow": both}.items():
    files.append(here / f"{name}.motion.json")
    m.save(files[-1])
show.save(here / "first_steps.html", files)
for f in files:
    f.unlink()
print("wrote", here / "first_steps.html")
