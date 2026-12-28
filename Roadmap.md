# Roadmap of NeuralMotion

**Status on 28 December 2026:** works, online: 128 ready movements, and movements made to measure for a body and a place.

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

## In progress

- [ ] Alex's upper arm goes into the side of the chest in ready movements, which were made for Sam (walking, squatting, sitting down): measured; how far the arms may stand out in the walk is being decided
- [ ] The studio fits movements while somebody is on the way, instead of taking files made beforehand (the part here is done, the studio does not call it yet)
- [ ] New movements for the dining chairs, which get more room

## Next

- [ ] All movements to measure for the fuller Alex (made and checked once, to be made again with the new places of the chairs)
- [ ] Bouncing on the bed by a rule of its own; so far the movement for sitting down on it stands in
- [ ] Reaching things below 0.5 m with one knee on the floor
- [ ] Movements from sentences with NVIDIA ARDY tried by somebody else who has it installed

What is known not to work well yet stands in the [README](README.md).
