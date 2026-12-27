# NeuralMotion

Text in, clean character animation out: generated, repaired, looped and ready to blend.

**Status: just started.** There is no code to run here yet. The list below is what is being built.

## What it will do

- [ ] Generate a movement from a sentence
- [ ] Move it onto any character of the series
- [ ] Repair it: feet that do not slide, hands that reach their target, limbs that stay out of the body
- [ ] Make loops, and movements with a beginning, a middle and an end, such as sitting down
- [ ] Save everything in the motion format that all repos share

## The Neural series

Six repos that fit together. Each one is meant to work alone, and all of them will share one character format and one motion format.

| Repo | What it does |
| --- | --- |
| [NeuralCharacterEngine](https://github.com/DragonLord1998/NeuralCharacterEngine) | Loads a character and moves it: balance, pushes, falls, getting up, blending, gaze, touch |
| [NeuralBody](https://github.com/DragonLord1998/NeuralBody) | Soft tissue, muscles, tendons, ribs and lungs, and how much blood and sweat reach the skin |
| [NeuralShaders](https://github.com/DragonLord1998/NeuralShaders) | How a character looks: skin, eyes, lips, nails, hair, sweat and wetness |
| **NeuralMotion** (you are here) | Turns text into animations that are cleaned, looped and ready to blend |
| [NeuralCloth](https://github.com/DragonLord1998/NeuralCloth) | Cuts, sews and simulates clothes: fabrics, zips, buttons, belts, straps, elastic |
| [NeuralHome](https://github.com/DragonLord1998/NeuralHome) | A furnished flat where a character can use everything |

## Characters

The examples will use a free character that anyone may use and change. No other character data belongs in this repo.

## Will build on

NVIDIA ARDY for the generated movements. Its model is not part of this repo and has its own licence.

## Licence

The code is under the [Apache License 2.0](LICENSE). Models, anatomy and movements made by others keep their own licences, which are named next to the files.
