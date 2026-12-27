# NeuralMotion

Text in, clean character animation out: generated, repaired, looped and ready to blend.

```bash
git clone https://github.com/DragonLord1998/NeuralCharacterEngine
git clone https://github.com/DragonLord1998/NeuralMotion
pip install -e ./NeuralMotion
cd NeuralMotion
python -m neuralmotion show
```

Python 3.10 or newer. The first line only fetches the example characters; without it a plain figure is shown.

A page opens with a character and 120 ready movements. Beside each one it says how far its feet slide, whether anything is in the floor or in the body, whether a joint goes too far, and how hard the hardest jolt is.

`python -m neuralmotion show --character alex`, or any `.glb` or `.vrm`, shows them on another body.

Repair one of your own, from BVH, glTF or VRM, whatever the skeleton is called:

```bash
python -m neuralmotion clean in.bvh out.motion.json --loop
python -m neuralmotion show out.motion.json
```

In Python:

```python
import neuralmotion as nm

m = nm.get("chair_sit")                       # a ready movement, as it lies in motions/
m = nm.get("chair_sit", character, seat=0.50) # made anew for this body and this chair
m = nm.clean(nm.convert.load("in.bvh"), character)
nm.report(m, character)                       # what is still wrong, in numbers
engine.play(m)                                # NeuralCharacterEngine
```

`examples/first_steps.py` shows more of it.

## What works

- [ ] Generate a movement from a sentence. `neuralmotion/generate.py` calls NVIDIA ARDY, which you install yourself. It is written but has **not been run from start to end** yet: see [docs/generate.md](docs/generate.md). Movements that ARDY had made elsewhere are read and repaired
- [x] Move it onto any character of the series: from BVH, glTF, VRM and ARDY into [`.motion.json`](https://github.com/DragonLord1998/NeuralCharacterEngine/blob/main/docs/formats.md)
- [x] Repair it: feet that do not slide, hands that reach their target, limbs that stay out of the body and the floor, joints within the range of a person, less trembling
- [x] Make loops without a seam, and movements with a beginning, a middle and an end, such as sitting down
- [x] Cut, join, mirror, blend, make faster, vary
- [x] Movements made by rules, for any body, chair height or door handle, without any model or recording

## The ready movements

Good ones to begin with: `walk`, `jog`, `turn_around`, `idle_calm`, `wave`, `clap`, `bow`, `squat`, `jumping_jack`, `dance_groove`, `yoga_tree`, `chair_sit`, `sofa_read`, `chair_drink`, `bed_sleep`, `door_open`, `pick_up`, `cupboard_open`, `broom_sweep`, `teeth_brush`.

There are 120 in all (`python -m neuralmotion list`), 12 MB: standing, walking, exercise, sitting, lying, and using the things of a flat. They have the names that [NeuralHome](https://github.com/DragonLord1998/NeuralHome) uses. What one does for as long as one likes (sitting, sleeping, sweeping) has the parts `in`, `loop` and `out`. 13 names of NeuralHome have no movement of their own yet; for them `get` gives the nearest one and says so in its notes. `motions/index.json` lists them all for a page: label, what it needs (a seat, something to touch), loop or not, seconds; `python -m neuralmotion index` writes it.

They are made for Sam, the CC0 character of NeuralCharacterEngine. Measured on Sam, no foot slides more than 3 mm. 112 of the 120 go nowhere deeper than 2 mm into the floor or the body; the other 8 (`floor_sit`, `floor_calm`, `bath_lie`, `yoga_tree`, `shower_soap`, `hair_brush`, `face_wash`, `low_wipe`) go up to 20 mm. Joints go at most 12° beyond their range (`wardrobe_open`). No single picture lies beside its neighbours: thirty times a second, the hardest acceleration of a joint and of the flesh round it is below 4 g in 115 of them. The other five strike the floor, and there it is the feet and shins: `walk` 6 g, `walk_brisk` 8 g, `jog` 9 g, `jump` and `jump_joy` 10 g. The files fit other bodies about as well as movements usually do. `get(name, character)` makes them anew for a body, with the feet on its floor and the seat under it; that takes some seconds.

Not every hand ends where it should. The step that keeps arms out of the body can push a hand off its target, and does not say so. Of the 26 places noted in the files (`about.touch`), these are missed on Sam: `door_close` 21 cm, `curtains_close` and `curtains_open` 9 to 12 cm, `towel_take` 10 cm, `oven_open` 10 cm, `shelf_take` 9 cm, `shelf_put` 8 cm, `table_set` 3 cm; for `door_close`, `table_set` and 5 cm of the curtains it is the note that is wrong. The other places are met within 1 cm. Made anew for another body or another `touch=` a hand may be further off: `lamp_touch` at 0, 1.1, 0.38 ends 11 cm away on Sam and 20 cm on Alex.

How they are made: `rules.py` (standing, walking, exercise), `seats.py`, `lying.py`, `things.py`. Every rule has numbers to turn: `python -m neuralmotion rule walk speed=1.6`, `python -m neuralmotion rule door_open touch=-0.3,1.1,0.6`.

## From a web page, while it runs

Everything here is also at `https://dragonlord1998.github.io/NeuralMotion/`, as it lies in this folder, a minute after every change. A page can load it from there without a copy or a build: `fetch('https://dragonlord1998.github.io/NeuralMotion/motions/walk.motion.json')`. `browser.json` says what there is to load. [NeuralStudio](https://github.com/DragonLord1998/NeuralStudio) takes its parts that way.

## Measured

On a laptop with an Intel Core i3-8130U (2 cores, 2018) that had other work to do at the same time. `python tests/test_motion.py` prints the first table.

| Test | Before | After |
| --- | --- | --- |
| Clean movements, made bad on purpose. Feet slide, mean of the steps (worst step): walking | 19 mm (26) | 4.5 mm (17) |
| the same, turning round | 24 mm (33) | 0.0 mm (0.0) |
| the same, squats | 33 mm (39) | 0.0 mm (0.0) |
| Feet in the floor: walking, turning, squats | 26, 41, 46 mm | 0, 0, 0 mm |
| Both arms pressed into the hips | 44 mm inside | 0 mm |
| An elbow bent backwards | 30° beyond its range | 0° |
| A hand sent to a point in the room | | palm 0.0 mm from it |
| A loop cut out of a walk: jolt at the seam, against the other pictures | 88 times | 0.2 times |
| End of the inner loop against its start, sitting | | 0.00° |
| Written as BVH and read again | | at most 0.00° and 2.1 mm off |
| Read from glTF | | at most 0.00° and 0.3 mm off |

Repairing takes 2 to 6 seconds for each second of movement.

Raw movements of ARDY were repaired as well, but are not part of this repo. Standing, walking, turning and sitting down came out with feet that stand and limbs outside the body. Going to bed did not: feet still slide by centimetres there, and shoulders and ankles bend too far.

Ready movements made for other bodies (`python tests/bodies.py`), the worst of 16 movements each:

| Body | Feet slide, worst step | In the floor | Limbs in the body | Joints beyond their range | Hardest jolt, walking and jogging left out |
| --- | --- | --- | --- | --- | --- |
| Sam, 1.66 m | 0.5 mm | 0 mm | 0 mm | 10° (`pick_up`, the heel) | below 4 g |
| Alex, 1.66 m | 0.6 mm | 0 mm | 9 mm (`shower_hair`), 2 mm (`cushion_hug`) | 9° (`pick_up`) | below 4 g |
| Sam made short, 1.43 m | 0.4 mm | 0.1 mm | 32 mm (`door_open`); the others 0 | 10° | below 4 g |
| Sam made tall and heavy, 1.90 m | 0.5 mm | 0 mm | 5 mm (`walk`) | 10° | 6 g (`clap`, `wave`) |
| plain figure without a mesh of its own | 0.4 mm | 0 mm | 7 mm (`turn_around`) | 10° | below 4 g |

## Still open

- `make` and `read`, the way from a sentence to a file, need somebody with ARDY installed to try them.
- Lying down: the repair knows the floor, but not a bed or a sofa. Raw movements that end on one still slide and bend too far there. The ready ones know how high the seat is.
- Where limbs lie against the body (sitting on the floor with crossed legs, washing, brushing hair, hugging) they go up to 2 cm into the skin in some pictures.
- Handles and shelves are where an adult of about 1.66 m reaches them. Somebody much shorter leans far forwards instead of taking a step: give `touch=` a nearer place.
- The repair looks at arms, legs, trunk and floor. It knows nothing of tables, or of clothes that are not part of the skin (`room=` leaves more space).
- The movements by rules are plain and tidy. They do not have the small irregularities of a recorded person.

## The Neural series

Seven repos that fit together. Each one is meant to work alone, and all of them will share one character format and one motion format.

| Repo | What it does |
| --- | --- |
| [NeuralCharacterEngine](https://github.com/DragonLord1998/NeuralCharacterEngine) | Loads a character and moves it: balance, pushes, falls, getting up, blending, gaze, touch |
| [NeuralBody](https://github.com/DragonLord1998/NeuralBody) | Soft tissue, muscles, tendons, ribs and lungs, and how much blood and sweat reach the skin |
| [NeuralShaders](https://github.com/DragonLord1998/NeuralShaders) | How a character looks: skin, eyes, lips, nails, hair, sweat and wetness |
| **NeuralMotion** (you are here) | Turns text into animations that are cleaned, looped and ready to blend |
| [NeuralCloth](https://github.com/DragonLord1998/NeuralCloth) | Cuts, sews and simulates clothes: fabrics, zips, buttons, belts, straps, elastic |
| [NeuralHome](https://github.com/DragonLord1998/NeuralHome) | A furnished flat where a character can use everything |
| [NeuralStudio](https://github.com/DragonLord1998/NeuralStudio) | Puts all parts together in one app |

## Characters

The examples and tests use two characters of [NeuralCharacterEngine](https://github.com/DragonLord1998/NeuralCharacterEngine): Sam, made from data of MakeHuman (CC0 1.0), and Alex (CC BY 4.0, by DragonLord1998; the head is based on GNM by Google, Apache License 2.0). No character data belongs in this repo.

## Builds on

- [NVIDIA ARDY](https://github.com/nv-tlabs/ardy) for movements from sentences. It is not part of this repo and has its own licences. It reads sentences with Llama 3: **Built with Meta Llama 3**. What the licences say, with quotes: [docs/licences.md](docs/licences.md).
- numpy and scipy (BSD 3-Clause), installed by pip.

## Licence

The movements in `motions/` are under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/): use them for anything, no credit needed. They were made by rules; no movement made by a model is in this repo.

The code is under the [Apache License 2.0](LICENSE). Models, anatomy and movements made by others keep their own licences, which are named next to the files.
