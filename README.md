# NeuralMotion

Text in, clean character animation out: generated, repaired, looped and ready to blend.

**[Open the demo](https://dragonlord1998.github.io/NeuralMotion/)**. 47 of the 128 ready movements on Alex and Sam, and half a minute of dancing captured from a video (Active, Dance from a video). The two bars show when each foot carries weight, and the floor has a line every metre, so that a sliding foot would be seen at once. It runs in the browser and needs WebGPU: a current Chrome, Edge, Safari or Firefox; on an iPad or iPhone, system version 26 or later. Nothing is installed.

[![Alex walks, goes over into a dance and from there into the warrior pose, without a jump and with steady feet](docs/demo.gif)](https://dragonlord1998.github.io/NeuralMotion/)

```bash
git clone https://github.com/DragonLord1998/NeuralCharacterEngine
git clone https://github.com/DragonLord1998/NeuralMotion
pip install -e ./NeuralMotion
cd NeuralMotion
python -m neuralmotion show
```

Python 3.10 or newer. The first line only fetches the example characters; without it a plain figure is shown.

A page opens with a character and 128 ready movements. Beside each one it says how far its feet slide, whether anything is in the floor or in the body, whether a joint goes too far, and how hard the hardest jolt is.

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

**Where it stands (29 December 2026):** works, online: 128 ready movements, and movements made to measure for a body and a place. Being worked on: the studio is to fit movements while somebody is on the way. What is done, in progress and next: [Roadmap.md](Roadmap.md).

## Completed

- [x] Move it onto any character of the series: from BVH, glTF, VRM and ARDY into [`.motion.json`](https://github.com/DragonLord1998/NeuralCharacterEngine/blob/main/docs/formats.md)
- [x] Repair it: feet that do not slide, hands that reach their target, limbs that stay out of the body and the floor, joints within the range of a person, less trembling
- [x] Make loops without a seam, and movements with a beginning, a middle and an end, such as sitting down
- [x] Cut, join, mirror, blend, make faster, vary
- [x] Movements made by rules, for any body, chair height or door handle, without any model or recording

## Planned

In progress:

- [ ] The studio fits movements while somebody is on the way (this part is done, the studio does not call it yet)

Next:

- [ ] Movements from a sentence, tried from start to end: `neuralmotion/generate.py` calls NVIDIA ARDY, which you install yourself. It is written, but has **not been run from start to end** yet: see [docs/generate.md](docs/generate.md)
- [ ] Bouncing on the bed by a rule of its own
- [ ] Reaching things below 0.5 m with one knee on the floor

The full list, brought up to date with every change: [Roadmap.md](Roadmap.md).

## A dance from a video

`captured/dance_video` is 30 seconds of a real person dancing, taken from a [free video](https://www.pexels.com/video/energetic-man-dancing-7480858/) with NVIDIA GEM-X and fitted to Alex and to Sam. For a video of your own: `python -m neuralmotion.capture`, and [docs/capture.md](docs/capture.md) says how, how good it is and whose it is.

On Alex a standing foot slides 0.7 mm on average. **At one step it still slides 16 mm**, more than the 10 mm asked of every ready movement (Sam: 18 mm), so it is not counted among those. Alex's hands are 3 to 7 cm from where the capture has them, and up to 28 cm where the dancer keeps them close to the body, as Alex is fuller. Fingers and face are not captured.

## The ready movements

Good ones to begin with: `walk`, `jog`, `turn_around`, `idle_calm`, `wave`, `clap`, `bow`, `squat`, `jumping_jack`, `dance_groove`, `yoga_tree`, `chair_sit`, `sofa_read`, `chair_drink`, `bed_sleep`, `door_open`, `pick_up`, `cupboard_open`, `broom_sweep`, `teeth_brush`.

There are 128 in all (`python -m neuralmotion list`), 14 MB: standing, walking, exercise, sitting, lying, and using the things of a flat. They have the names that [NeuralHome](https://github.com/DragonLord1998/NeuralHome) uses. What one does for as long as one likes (sitting, sleeping, sweeping) has the parts `in`, `loop` and `out`. 7 names of NeuralHome have no movement of their own yet; for them `get` gives the nearest one and says so in its notes. `motions/index.json` lists them all for a page: label, what it needs (a seat, something to touch), loop or not, seconds; `python -m neuralmotion index` writes it.

They are made for Sam, the CC0 character of NeuralCharacterEngine. Measured on Sam, no foot slides more than 3 mm. 115 of the 128 go nowhere deeper than 2 mm into the floor or the body. The other 13 go in up to 18 mm (`shower_soap`), 14 mm (`hair_brush`), and up to 9 mm: `yoga_tree`, `floor_sit`, `floor_calm`, `hands_wash`, `clap`, `sink_wash`, `bath_lie`, `face_wash`, `sofa_phone`, `sofa_read`, `wardrobe_open`. Joints go at most 12° beyond their range (`floor_calm`, the crossed legs). No single picture lies beside its neighbours: thirty times a second, the hardest acceleration of a joint and of the flesh round it is below 4 g in 122 of them. The other six strike the floor, and there it is the feet and shins: `walk_cup` 4 g, `walk` 6 g, `walk_brisk` 8 g, `jog` 9 g, `jump` and `jump_joy` 10 g. The files fit other bodies about as well as movements usually do. `get(name, character)` makes them anew for a body, with the feet on its floor and the seat under it; that takes some seconds.

Some characters come with feet that point down, as in shoes with heels: Alex, by 18°. In a movement made anew for Alex the soles are flat all the same, heel and ball within 8 mm of the floor. The ready files were made for Sam, whose feet are flat; played as they are on such a character, they leave the heels 3 cm up in the air. How far a foot is tilted, and how it stands flat, is asked of the engine (`nce.rig.Rig`), so both say the same.

In 71 of the movements a hand is at a thing: a tap, a shelf, a broom, the edge of the seat. It stays there while the arm is kept out of the body: the elbow goes round, the trunk gives way, and the hand itself by 1.5 cm at most. On Sam all 102 such hands are within 2 cm of their place in every picture, usually within 1 mm; the farthest off are those at the curtains, 18 mm. `about["touch"]` says where the thing is (`at`), where the palm is when it begins (`palm`), and from when to when. What a hand misses by more than 1 cm, or how far an arm still goes in, is in `about["misses"]`, in metres; so it is for movements made anew.

What is held counts too: `grips.py` says where things lie in the hand, with the numbers of NeuralHome. In `drink`, `chair_drink` and `sofa_drink` the rim of the cup comes to 2 mm from the lips, for Sam and for Alex, and stays there for 1.5 seconds with the head a little back; in `teeth_brush` the bristles are at the teeth (2 mm), the hand is below the mouth and the handle goes out to the side, away from the cheek; in `eat_apple` the apple is 2 mm from the lips. In `chair_eat` nothing is held, so there it is only the hand. In `desk_write` and `desk_study` the tip of the pen is on the paper (1 to 3 mm above it while it writes), in `board_chop` the blade is at most 9 mm above the board and 7 cm from the other hand. In `broom_sweep` and `mop_floor` one stick, 1.40 m long, runs through both hands down to the floor. The upper hand is below the breastbone, the back is bent by about 20° and the eyes are on the broom, so the face stays free (13 cm or more). In `carry` the palms are flat against a box 30 cm wide. In `ukulele_play` the neck lies between the thumb behind it and the fingers on the strings, which look ahead. In `bed_read` the book lies on both palms, which look to the eyes. In `pillow_shake` both hands hold a cushion by one of its short sides, 40 cm apart, and in `coat_look` a coat by its shoulders, 38 cm apart; the loop begins and ends where the thing has its place, so a home can put it into the hands and take it back there. In `blanket_up` and `blanket_off` the hands stay 31 to 33 cm apart on the edge of the blanket. `clothes_fold` and `jacket_on` are done without a thing: cloth that follows the hands is for a simulation. In these four, what is held before the body is at the height of the belly, never of the chest or the lap, and the hands stay 15 cm or more away from the trunk. In `walk_cup` the right hand keeps its height within 1 mm. Hands that lie on a table, wipe it or clean a window have their skin on it, at most 1 mm deep.

Made to measure, for the places of a real home: the two plans of NeuralHome (`home/flat.json`, `home/cabin.json`) ask for 159 different movements. All of them were made for Sam and for Alex, who has longer legs, a fuller chest and feet that point down, and measured with `faults` (see below). 158 are good for Sam and 157 for Alex. The one that is left out for both is `bed_bounce`: there is no rule for it yet, `bed_sit` stands in, and the bed is 1.2 m away from the person. There the ready movement is played.

A movement with a `touch` can still be played on the spot, by its name: then the hand works in the air, where the thing would be.

How they are made: `rules.py` (standing, walking, exercise), `seats.py`, `lying.py`, `things.py`, `linen.py` (blankets, cushions, clothes). Every rule has numbers to turn: `python -m neuralmotion rule walk speed=1.6`, `python -m neuralmotion rule door_open touch=-0.3,1.1,0.6`.

### Is it good enough?

```python
found = nm.faults(m, character)    # {} if it can be shown on this body, else for example {"arm": (0.072, 0.02)}
nm.check.words(found)              # "an arm goes 72 mm into the body, at most 20 mm"
```

A movement made anew need not come out well: a drawer can stand so close that there is no room for the arms. `faults` says so, with the reason. `faults(ready, character, wish)` measures a ready movement for the same place (`wish`: `seat`, `touch`, as in NeuralHome; one can stand elsewhere, but the height stays), and `check.worst` makes one number of each, so the less bad of the two can be taken. The limits (`check.LIMITS`, others by their names: `faults(m, character, arm=0.01)`): a hand 2 cm beside its place, an arm 2 cm in the body, a leg 2 cm in the other one, the seat 1.5 cm too high or too low, a foot that slides 1 cm in a step, a heel or ball that hangs 8 mm above the floor while it should stand, 1 cm into the floor, a joint 15° beyond its range, a hand or forearm nearer than 10 cm to the face (5 cm for a moment, as on the way up to a shelf), a hand that holds something before the body nearer than 15 cm to the trunk (where `about["before"]` says so), the bone of a hanging upper arm 8 mm under the skin of the trunk (as beside a full chest), a jolt of 4 g, or of 12 g in movements without a thing or a seat, where feet strike the floor. Hands that belong at the head, to drink or to brush the hair, are named in `about["face"]` and do not count.

## From a web page, while it runs

Everything here is also at `https://dragonlord1998.github.io/NeuralMotion/`, as it lies in this folder, a minute after every change. A page can load it from there without a copy or a build: `fetch('https://dragonlord1998.github.io/NeuralMotion/motions/walk.motion.json')`. `browser.json` says what there is to load. Under `python` it names only the three files that find and load movements; they need NumPy and `nce`. The files that make and measure movements stand under `making` and need the whole of SciPy. [NeuralStudio](https://github.com/DragonLord1998/NeuralStudio) takes its parts that way.

A movement on a character needs no Python there. `js/play.js` gives the bones, the same as the engine within 0.2 mm:

```js
import { Rig, mixed, readMovement } from 'https://dragonlord1998.github.io/NeuralMotion/js/play.js';

const rig = new Rig(mesh);                    // what `loadCharacter` of NeuralShaders gives
const walk = readMovement(await (await fetch('https://dragonlord1998.github.io/NeuralMotion/motions/walk.motion.json')).json());
const ahead = rig.stride(walk);               // how far this body gets with each round; without it, they walk on the spot
character.pose(rig.bones(walk.at(seconds, { ahead })));
rig.bones(mixed(walk.at(1.2), wave.at(0), 0.3)); // on the way from one movement into another
```

A ready movement was made with Sam's legs. `rig.stride` measures the steps on the body that walks: on Alex the foot that carries then moves 3 mm instead of 28.

The [demo](demo/main.js) is built on it. Its tests: `python tests/play.py | node tests/play.mjs` compares with the engine, and `node tests/demo.mjs` opens the page in a real browser.

### Movements to measure, for a whole home

```bash
python -m neuralmotion home alex.glb ../NeuralHome/home/flat.json moves/alex
python -m neuralmotion index --made moves
```

The first line makes every movement that the things of a [NeuralHome](https://github.com/DragonLord1998/NeuralHome) plan ask for, for this character and with the hand and the seat where the thing really is. NeuralHome has to be installed or on the `PYTHONPATH`. One takes about a quarter of a minute on an old laptop; finished ones are kept, `--minutes 20` stops in time, and the next run goes on. What `faults` finds too bad is left out if the ready movement is no worse on this body: instead of the movement there is a file with the ending `.why`, with the reason in it, and a page takes the ready one there.

The second line writes `moves/index.json`: the ready movements and what was made for whom. `wishes.py` reads it, with NumPy alone, so also in a page: `load(wish, index, "alex", fetch, later)` gives the movement for a wish of NeuralHome, the right way round (`later` while `fetch` is still at it), and `choices(index, uses)` the list of everything that can be played. `python -m neuralmotion key alex.glb` prints a word that changes as soon as such movements would come out differently, for whoever keeps them.

### Fitted while somebody is on the way

`fit.py` does the same in the page itself, for a character and a home that nobody has measured before. It does not make the movement from its rule, it takes the ready one and changes it: the hips come down on this seat, the hand goes to this tap, the feet stay where they stood, the arms stay out of this body.

```python
from neuralmotion.fit import Fitter

fitter = Fitter(character, ready, notes, later, like, kept)  # ready(name): a ready movement; notes: the content of motions/holds.json
fitter.load({"clip": "sofa_sit", "seat": [0, 0.43, -0.64]})   # a Motion, or `later`, or None
fitter.work(0.005)                                            # in every moment of the page: goes on for so many seconds
```

It needs NumPy and `nce`, no SciPy: the files under `fitting` in `browser.json`, besides those under `python`. All work is cut into pieces, so the page goes on meanwhile. Outside a page `fit(motion, character, wish)` does it at once.

It judges its own result by the measures of `faults`, on fewer points of the skin. `about["misses"]` says what is not good, and it is empty if all is well. If the ready movement is less bad on this body, it is given instead. A wish that cannot be reached from the usual standing place is fitted from another one, and `about["seat"]` or `about["touch"]` says where the thing has to be then.

`kept` is a dictionary that may outlive the page. Its keys are made of the version of `fit.py`, the skin and the joints of the character, the ready movement with its notes, and the places in the wish. So the same chair in another home is found again, and a chair that was moved is not. `motions/holds.json` says what a movement does not say by itself: which hand is at a thing, on the lap or at the head, and when. It also holds the measures of Sam, for whom the ready movements were made.

The two plans of NeuralHome ask for 154 different movements that have a ready one. Fitted and then measured with `faults`, all 154 are good for Sam and 151 for Alex. Not good for Alex: `bed_fold` (an arm 24 mm in the body), `bath_lie` (a jolt of 5.3 g) and `exercise_lunge` (a sole 9 mm above the floor, 1 mm too much). All three say so in `about["misses"]`. Two say that something is wrong though `faults` finds nothing.

In Pyodide, on the laptop named below, one movement takes 0.3 to 2.7 s of work and the longest piece is 3.4 ms. Before the first one the body is measured once: 41 ms, the longest piece 4.1 ms.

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
| Sam, 1.66 m | 0.5 mm | 0 mm | 2 mm (`clap`) | 11° (`pick_up`, the heel) | below 4 g |
| Alex, 1.66 m | 0.6 mm | 0 mm | 5 mm (`clap`), 4 mm (`cushion_hug`) | 14° (`pick_up`) | below 4 g |
| Sam made short, 1.43 m | 0.4 mm | 0.1 mm | 3 mm (`clap`) | 11° | below 4 g |
| Sam made tall and heavy, 1.90 m | 0.5 mm | 0 mm | 9 mm (`sofa_read`), 6 mm (`clap`) | 11° | 7 g (`clap`, `wave`) |
| plain figure without a mesh of its own | 0.4 mm | 0 mm | 7 mm (`turn_around`) | 11° | below 4 g |

## Still open

- `make` and `read`, the way from a sentence to a file, need somebody with ARDY installed to try them.
- Lying down: the repair knows the floor, but not a bed or a sofa. Raw movements that end on one still slide and bend too far there. The ready ones know how high the seat is.
- Where limbs lie against the body (washing, brushing hair, hugging) they go up to 2 cm into the skin in some pictures.
- The ready movements were made for Sam. Played on Alex as they are, the arms go into the side of the chest in most of them, 5 to 7 cm deep, and `faults` says so. A movement made for Alex (`nm.make(name, alex)`) does not have that. `python -m neuralmotion home` makes them, also those that need nothing of a home, and the demo has its own for Alex in `demo/alex/`. `fit` takes the arms out too, but then they stand out farther.
- When Alex gets up from lying on the sofa (`sofa_lie`), a heel is 9 mm above the floor for a moment. `faults` says so.
- Handles and shelves are where an adult of about 1.66 m reaches them. Somebody much shorter leans far forwards instead of taking a step: give `touch=` a nearer place.
- The repair looks at arms, legs, trunk and floor. It knows nothing of tables, or of clothes that are not part of the skin (`room=` leaves more space).
- The movements by rules are plain and tidy. They do not have the small irregularities of a recorded person.

## The Neural series

Seven repos that fit together. Each one is meant to work alone, and all of them will share one character format and one motion format.

| Repo | What it does | Demo |
| --- | --- | --- |
| [NeuralCharacterEngine](https://github.com/DragonLord1998/NeuralCharacterEngine) | Loads a character and moves it: balance, pushes, falls, getting up, blending, gaze, touch | [open](https://dragonlord1998.github.io/NeuralCharacterEngine/) |
| [NeuralBody](https://github.com/DragonLord1998/NeuralBody) | Soft tissue, muscles, tendons, ribs and lungs, and how much blood and sweat reach the skin | [open](https://dragonlord1998.github.io/NeuralBody/) |
| [NeuralShaders](https://github.com/DragonLord1998/NeuralShaders) | How a character looks: skin, eyes, lips, nails, hair, sweat and wetness | [open](https://dragonlord1998.github.io/NeuralShaders/) |
| **NeuralMotion** (you are here) | Turns text into animations that are cleaned, looped and ready to blend | [open](https://dragonlord1998.github.io/NeuralMotion/) |
| [NeuralCloth](https://github.com/DragonLord1998/NeuralCloth) | Cuts, sews and simulates clothes: fabrics, zips, buttons, belts, straps, elastic | [open](https://dragonlord1998.github.io/NeuralCloth/) |
| [NeuralHome](https://github.com/DragonLord1998/NeuralHome) | A furnished flat where a character can use everything | [open](https://dragonlord1998.github.io/NeuralHome/) |
| [NeuralStudio](https://github.com/DragonLord1998/NeuralStudio) | Puts all parts together in one app | [open](https://dragonlord1998.github.io/NeuralStudio/) |

## Characters

The examples and tests use two characters of [NeuralCharacterEngine](https://github.com/DragonLord1998/NeuralCharacterEngine): Sam, made from data of MakeHuman (CC0 1.0), and Alex (CC BY 4.0, by DragonLord1998; the head is based on GNM by Google, Apache License 2.0). No character is in this repo. Only the measures of Sam's body (joints, and how thick it is round every bone) are, in `motions/holds.json`; like Sam they are CC0 1.0.

## Builds on

- [NVIDIA ARDY](https://github.com/nv-tlabs/ardy) for movements from sentences. It is not part of this repo and has its own licences. It reads sentences with Llama 3: **Built with Meta Llama 3**. What the licences say, with quotes: [docs/licences.md](docs/licences.md).
- numpy and scipy (BSD 3-Clause), installed by pip.

## Licence

The movements in `motions/` are under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/): use them for anything, no credit needed. They were made by rules. The dance in `captured/` was not: it is a real dancer's, seen in a video by a model ([whose it is](docs/capture.md#whose-it-is)).

The code is under the [Apache License 2.0](LICENSE). Models, anatomy and movements made by others keep their own licences, which are named next to the files.
