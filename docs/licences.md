# Licences of what NeuralMotion can call

Read at the source on 27 December 2026. This is what the texts say and how we read them. It is not legal advice.

**In short**

| Question | Answer |
| --- | --- |
| May movements made with ARDY be used, also commercially? | Yes. NVIDIA "does not claim ownership to any outputs". |
| May they be published in a public repo? | Nothing in the three licences forbids it. Whoever publishes them is responsible for them, and promises to protect NVIDIA against claims of others (see [Indemnity](#what-to-know-before-publishing)). |
| Under Apache 2.0 or CC0? | The licences do not choose for us. CC0 fits better: it gives up our own rights and promises nothing about the rights of others. |
| Which notices are needed? | None for the movements alone. For software that uses the text encoder: "Built with Meta Llama 3". |

**No movement made by ARDY is in this repo.** Everything in `motions/` is made by the rules in `neuralmotion/` (`rules.py`, `seats.py`, `lying.py`, `things.py`). One dance, in `captured/`, was seen in a video by another model of NVIDIA, GEM-X: [capture.md](capture.md) says whose that is.

## The code of ARDY: Apache License 2.0

[github.com/nv-tlabs/ardy](https://github.com/nv-tlabs/ardy), [LICENSE](https://github.com/nv-tlabs/ardy/blob/main/LICENSE), copyright 2026 NVIDIA Corporation & Affiliates.

> This codebase is licensed under Apache-2.0. Note that model checkpoints and data are licensed separately as indicated on the HuggingFace download pages.

NeuralMotion contains none of this code. `neuralmotion/generate.py` calls an ARDY that you installed yourself.

## The weights of ARDY: two texts that do not agree on their name

The model cards of [ARDY-Core-RP-20FPS-Horizon40](https://huggingface.co/nvidia/ARDY-Core-RP-20FPS-Horizon40) and [ARDY-SOMA-RP-30FPS-Horizon60](https://huggingface.co/nvidia/ARDY-SOMA-RP-30FPS-Horizon60) say:

> This model is ready for commercial or non-commercial use. [...] Use of this model is governed by the NVIDIA Open Model Agreement

But the file [`LICENSE`](https://huggingface.co/nvidia/ARDY-Core-RP-20FPS-Horizon40/blob/main/LICENSE) that lies beside the weights is another, older text, the "NVIDIA Open Model **License** Agreement". We read both, and keep to the stricter one wherever they differ.

| | [Open Model Agreement](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-agreement/) (2 April 2026), named by the model card | Open Model License Agreement (24 October 2025), the file beside the weights |
| --- | --- | --- |
| Use | "Works are commercially usable." | "Models are commercially usable." |
| Whose are the outputs | "NVIDIA does not claim ownership to any outputs generated using the Works or Derivative Works." | "NVIDIA claims no ownership rights in outputs. You are responsible for outputs and their subsequent uses." |
| Is an output a derivative work | Not said in so many words; outputs are always named beside "Derivative Works", never as one of them | "An output is not a Derivative Model." |
| Indemnity | "You will indemnify and hold harmless NVIDIA from and against any claim by any third party arising out of or related to your use or distribution of the Works, Derivative Works thereof, or output from the Works or Derivative Works." | The same, for "the Model, Derivative Models or outputs" |
| The licence ends | if you sue anybody because "the Work or an output from the Work" infringes a patent or copyright | if you sue because of the model, or go round its "Guardrail" without a similar one |
| Rules for use | the law, export rules | also [Trustworthy AI terms](https://www.nvidia.com/en-us/agreements/trustworthy-ai/terms/): no use "in violation of applicable law or regulation", such as illegal surveillance or harassment |
| Notice | only when the weights themselves are passed on: a copy of the licence and "Licensed by NVIDIA Corporation under the NVIDIA Open Model Agreement" | the same, "under the NVIDIA Open Model License" |

NeuralMotion does not pass the weights on. ARDY fetches them from Hugging Face.

## The text encoder: Meta Llama 3 Community License, and MIT

ARDY reads sentences with [LLM2Vec](https://github.com/McGill-NLP/llm2vec): two small adapters under the MIT licence ([one](https://huggingface.co/McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp), [two](https://huggingface.co/McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp-supervised)) on top of Meta Llama 3 8B Instruct, which is under the [Meta Llama 3 Community License](https://github.com/meta-llama/llama3/blob/main/LICENSE). You accept that licence yourself when you ask Meta for access. What matters here:

> 1.b.i. If you distribute or make available the Llama Materials (or any derivative works thereof), or a product or service that uses any of them, including another AI model, you shall (A) provide a copy of this Agreement with any such Llama Materials; and (B) prominently display "Built with Meta Llama 3" on a related website, user interface, blogpost, about page, or product documentation.

> 1.b.v. You will not use the Llama Materials or any output or results of the Llama Materials to improve any other large language model (excluding Meta Llama 3 or derivative works thereof).

The [Acceptable Use Policy](https://llama.meta.com/llama3/use-policy) also forbids

> 3.e. Representing that the use of Meta Llama 3 or outputs are human-generated

Whether a movement is a "result of the Llama Materials" is not settled by the text: Llama 3 only turns the sentence into numbers, and another model makes the movement from them. We act as if it were one. So this repo says "Built with Meta Llama 3" in its README, and `generate.py` writes into every file it makes that a model made it, which one, and from which sentence.

## What to know before publishing

- **Indemnity.** Whoever publishes generated movements answers for them towards NVIDIA. That is a promise made by a person or a company, so it should be decided by them, not by a program.
- **Copyright.** In many countries nobody has a copyright in what a model made alone. An Apache licence would then license something nobody owns. CC0 works either way.
- **Language models.** We may not use such movements to improve a language model other than Llama 3. People who get them from us have not signed anything with Meta; a line in the notes of the file tells them where it comes from.
- **The training data.** ARDY was trained on [Bones Rigplay 1](https://bones.studio/datasets), motion capture that its maker licenses to companies. The model cards put no terms of that data on users of the model.

If generated movements are ever added, they go into a folder of their own with a note like this:

> Made by a machine: NVIDIA ARDY (weights under the NVIDIA Open Model Agreement), sentences read by LLM2Vec. Built with Meta Llama 3. Repaired with NeuralMotion. CC0 1.0 as far as we have any rights in it.

## What is in this repo

| What | Whose | Licence |
| --- | --- | --- |
| `neuralmotion/`, `tests/` | ours | Apache License 2.0 |
| `motions/*.motion.json` | ours, made by the rules in `neuralmotion/` without any model or recording | CC0 1.0 |
| `captured/*.motion.json` | a real dancer's movement, seen in a video under the Pexels licence with NVIDIA GEM-X; see [capture.md](capture.md) | CC0 1.0 as far as we have any rights in it |
| Sam, an example character | in [NeuralCharacterEngine](https://github.com/DragonLord1998/NeuralCharacterEngine), from CC0 data of MakeHuman. The ready movements were made for this body | CC0 1.0 |
| Alex, an example character | in NeuralCharacterEngine, by DragonLord1998; the head is based on GNM by Google (Apache License 2.0). Only used in tests; nothing of it is in this repo | CC BY 4.0 |
| numpy, scipy | their authors | BSD 3-Clause, installed by pip, not included |
