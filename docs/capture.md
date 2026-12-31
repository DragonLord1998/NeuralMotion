# A movement from a video

`captured/dance_video` is half a minute of a real person dancing, taken from a video with [NVIDIA GEM-X](https://github.com/NVlabs/GEM-X) and fitted to Alex and to Sam. It is the only movement here that was not made by rules, so it lies in a folder of its own.

## How

1. **See.** On a computer with an NVIDIA card and GEM-X installed: run GEM-X on the video with a still camera, then `python tools/gem_export.py motion.pt seen.npz` in its folder. It keeps what GEM-X saw before its own repair. A Tesla L4 on Google Colab was enough for 36 seconds of video. Two things helped there: `onnxruntime-gpu` in place of `onnxruntime`, and finding the person on the card; on the processor that step alone did not end within nine minutes.
2. **Fit.**

   ```sh
   python -m neuralmotion.capture seen.npz dance_video.alex.motion.json --character alex --first 30 --last 930
   ```

What `neuralmotion/capture.py` does about the faults of the capture:

| Fault | What is done |
| --- | --- |
| The room GEM-X walks through drifts: more than a metre sideways and 0.4 m down in half a minute | The camera stood still, so what changes more slowly than half a second is taken from its view, and only what is quicker from the room |
| Feet tremble where they stand | A foot is held while it stands. One that turns on its ball or slides on purpose, as dancers do, is let go |
| Alex has other legs than the dancer, and where one crosses the other they would go through each other | The free leg goes round the one that stands, a little earlier and later already |
| Alex has a fuller body than the dancer, which pushes the arms out | The arm goes out at the shoulder, as everywhere here. Then the elbow brings the hand back towards where the dancer had it, as far as nothing touches and the elbow allows |
| Toes, joints | As for every other movement here |

## How good it is

Measured with the same checks as the ready movements, at 30 pictures a second:

| | Alex | Sam |
| --- | --- | --- |
| A standing foot slides, on average | 0.7 mm | 0.5 mm |
| and at worst (at most 10 mm is asked for) | **16 mm** | **18 mm** |
| Deepest into the floor | 1.6 mm | 3.0 mm |
| Deepest into the own body | 0 mm | 20 mm |
| A joint beyond its range (up to 15° is let pass) | 13.6° | 14.9° |
| Hardest jolt (up to 12 g is let pass) | 10.2 g | 11.2 g |
| A hand before the face (100 mm is asked for) | **49 mm** | **26 mm** |
| A hand beside where the capture has it, seen from the hips, middle of all moments | left 74 mm, right 32 mm | 7 and 9 mm |
| the same in one moment of twenty | 28 and 23 cm | 11 and 10 cm |

What is bold does not pass. The dancer brings a hand to the face, so that one belongs to the dance. The sliding foot does not. The hands of Alex are farthest off where the dancer has them close to the body: there Alex has more body.

The skeleton was also drawn over the video at 32 moments and looked at: it lay on the dancer each time, with crossed legs and while turning round as well. How far it is off in centimetres nobody knows, for there is no measured truth for this video. Fingers and face are not captured.

## Whose it is

| What | Licence, read on 31 December 2026 | What it means here |
| --- | --- | --- |
| The video, [Energetic man dancing](https://www.pexels.com/video/energetic-man-dancing-7480858/) by MART PRODUCTION | [Pexels licence](https://www.pexels.com/license/) | Free to use and to change, also commercially, no credit needed. Not allowed: selling it unchanged, showing the people in it in a bad light, or as if they endorsed something. The video is not in this repo |
| The code of GEM-X | Apache 2.0 | None of it is in this repo |
| The weights of GEM-X | [NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/) | Commercial use allowed; NVIDIA claims no ownership of what comes out. Whoever publishes it answers for it |
| The dance itself | nobody asked | The steps are the dancer's. We know of no claim on them, but no licence above speaks of a choreography |

The movement is given away under CC0 1.0 as far as we have any rights in it. This is how we read the texts, not legal advice.
