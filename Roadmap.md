# Roadmap of NeuralMotion

**Status on 29 December 2026:** works, online: 128 ready movements, and movements made to measure for a body and a place.

This list is brought up to date whenever something of it goes online. "Done" means: tested and online.

## Done

- [x] Movements by rules: standing, walking, exercise, dancing, sitting, lying, using things
- [x] Repair, looping and blending of movements, with a report in numbers of what is still wrong
- [x] Movements to measure for a whole home, for any character
- [x] Hands are where the thing is: cup at the lips, book on both palms, broom in both hands
- [x] Feet that stay where they stand, soles flat on the floor, and no jolts except where feet strike the floor
- [x] Eight more movements with bedding and clothes, among them shaking the pillow and looking at a coat
- [x] Hands that hold something before the body keep 15 cm off the trunk, at the height of the belly
- [x] `faults` sees when the bone of an upper arm goes into the side of a full chest
- [x] A ready movement fitted to another body, seat or tap while a page runs, in pieces of some milliseconds and with NumPy alone (`fit.py`)
- [x] Movements for the dining chairs, which have more room now
- [x] Movements on a character in a page without Python: `js/play.js`, within 0.2 mm of the engine, with steps as long as the legs of that body make them; and a demo with 47 of them ([demo](https://dragonlord1998.github.io/NeuralMotion/))
- [x] Squat with the arms coming up ahead for balance, elbows outwards and hands together before the chest; nothing goes into the body, on Alex as on Sam
- [x] Movements that need no thing (walking, squatting, turning, nodding) are made to measure too, for every body that the ready ones do not fit
- [x] The demo plays movements made for Alex on Alex, and those made for Sam on Sam
- [x] Half a minute of dancing captured from a video with NVIDIA GEM-X, fitted to Alex and Sam ([how](docs/capture.md))

## In progress

- [ ] The studio fits movements while somebody is on the way, instead of taking files made beforehand (the part here is done, the studio does not call it yet)
- [ ] All movements to measure for the fuller Alex: made and checked, 151 of 154 are good; online with the new Alex

## Next

- [ ] Bouncing on the bed by a rule of its own; so far the movement for sitting down on it stands in
- [ ] Reaching things below 0.5 m with one knee on the floor
- [ ] No foot of the captured dance slides more than 10 mm (now 16 on Alex, 18 on Sam)
- [ ] Movements from sentences with NVIDIA ARDY tried by somebody else who has it installed

What is known not to work well yet stands in the [README](README.md).
