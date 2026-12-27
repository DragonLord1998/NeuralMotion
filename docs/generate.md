# Movements from a sentence

`neuralmotion/generate.py` calls [NVIDIA ARDY](https://github.com/nv-tlabs/ardy), which you install yourself. Everything else in this repo works without it.

**What was tested.** Movements that ARDY had made elsewhere were read and repaired here; the figures are in the README. The call itself was written against ARDY's source code, but the computer this repo was built on has no PyTorch and too little memory for the text encoder. So `make` and `read` have not been run from start to end yet. If they fail for you, please open an issue.

## Install

1. Python 3.10 or newer, and [PyTorch](https://pytorch.org/get-started/locally/) for your graphics card or for the processor.
2. `pip install git+https://github.com/nv-tlabs/ardy` (it builds a small C++ part: CMake and a C++17 compiler are needed).
3. ARDY reads sentences with Meta Llama 3 8B. Ask for access on [its page](https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct), then `hf auth login`.

The weights are fetched from Hugging Face when they are first used: about 0.7 GB for ARDY, 16 GB for the text encoder. Read [licences.md](licences.md) first; both have rules of their own. Built with Meta Llama 3.

## Use

```bash
python -m neuralmotion make "a person waves with the right hand" wave.motion.json --seconds 4
python -m neuralmotion make "a person walks forward" walk.motion.json --seconds 6 --loop
python -m neuralmotion make "a person sits down on a chair" "a person sits still" "a person stands up" sit.motion.json --seconds 4
```

It makes four tries, takes the one whose feet slide least and that jerks least, repairs it and says what the repair did, in numbers. `--raw tries.npz` keeps all of them; `python -m neuralmotion clean tries.npz other.motion.json --take 2` takes another one.

Several sentences give one movement. ARDY makes two seconds at a time, so a new sentence begins at the next full two seconds.

## On a small computer

The two models are never needed together, and only the first one is large.

| | Memory | When |
| --- | --- | --- |
| Text encoder | 16 GB | once for each new sentence |
| ARDY | less than 1 GB for the weights | for each movement; works on the processor, slowly |

The numbers that the encoder makes of a sentence are kept in `~/.cache/neuralmotion/sentences.npz`. So one can

- read the sentences on a larger computer, `python -m neuralmotion read "a person waves" "a person sits down"`, and copy that file over, or
- run ARDY's `scripts/run_text_encoder_server.py` there and set `TEXT_ENCODER_URL` to its address.

## What the file says about itself

Every movement made this way carries in its notes that a machine made it (`origin`, `made_by`), the sentence, the model and the seed.
