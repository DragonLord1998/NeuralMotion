"""Movements from a sentence, made by NVIDIA ARDY. This file only calls an ARDY that you have installed; see docs/generate.md.

    raw = generate("a person waves with the right hand", seconds=4)
    motion = clean(raw, character)

ARDY makes two seconds at a time. Several sentences give one movement: [("a person sits down", 4), ("a person sits", 4)].

Two models are needed, and never at the same time: Llama 3 with LLM2Vec, 16 GB, turns a sentence into 4096 numbers; ARDY, less than 1 GB,
makes the movement from them. The numbers of every sentence are kept, so the large one is needed only once for each."""

import gc
import os
import tempfile
from pathlib import Path

import numpy as np

WHAT = "NVIDIA ARDY, Built with Meta Llama 3"
KEPT = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "neuralmotion" / "sentences.npz"


class Missing(RuntimeError):
    """something that has to be installed first; the text says what"""


def ardy():
    try:
        import torch
        from ardy.model import load_model
    except ImportError as problem:
        raise Missing(
            f"ARDY is not installed here ({problem}). It is a program of NVIDIA with its own licence:\n"
            "    pip install git+https://github.com/nv-tlabs/ardy\n"
            "It needs Python 3.10 or newer. Its weights (0.7 GB) are fetched from Hugging Face when it is first used. See docs/generate.md.\n"
            "Without it there are the ready movements (`python -m neuralmotion list`) and any BVH or glTF file (`python -m neuralmotion clean`)."
        ) from None
    return torch, load_model


def place_for(torch, device=None):
    """where to compute. Without a graphics card it works too, only slowly"""
    if device in (None, "auto"):
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        raise Missing("there is no NVIDIA graphics card that PyTorch can use here; leave out --device, then the processor does it")
    return device


def free_memory():
    """bytes that are free, as far as the system tells"""
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable"):
                return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


# ---- sentences ----
def numbers_of(sentences, kept=None, device=None, say=print):
    """{sentence: 4096 numbers}. What was read once is kept in a file, which can also be carried from one computer to another"""
    kept = Path(kept or KEPT)
    known = {}
    if kept.exists():
        d = np.load(kept)
        known = dict(zip((str(s) for s in d["sentences"]), d["numbers"].astype(np.float32)))
    new = [s for s in dict.fromkeys(sentences) if s and s not in known]
    if new:
        torch, _ = ardy()
        from ardy.model.load_model import load_text_encoder

        served = os.environ.get("TEXT_ENCODER_URL")
        if not served:
            card = torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory > 17e9
            free = free_memory()
            if not card and free is not None and free < 17e9:
                raise Missing(
                    f"Reading a new sentence needs 16 GB of memory, on a graphics card or not; here {free / 1e9:.0f} GB are free. Two ways round it:\n"
                    "    run ARDY's scripts/run_text_encoder_server.py on another computer and put its address into TEXT_ENCODER_URL, or\n"
                    f'    read the sentences elsewhere (`python -m neuralmotion read "..."`) and copy the file here: {kept}\n'
                    "Everything after that runs on this computer."
                )
            say("reading the sentences: the first time 16 GB are fetched, and Meta has to have given you access to Llama 3")
        encoder = load_text_encoder("api" if served else "local", served, device=None if device in (None, "auto") else device)
        got, _ = encoder(new)
        known.update(zip(new, np.asarray(got.float().cpu())[:, 0].astype(np.float32)))
        del encoder, got
        gc.collect()  # room for the other one
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        kept.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=kept.parent, suffix=".npz", delete=False) as f:
            np.savez_compressed(f, sentences=np.array(list(known)), numbers=np.stack(list(known.values())))
        os.replace(f.name, kept)
    return known


# ---- movements ----
def raw(text, seconds=4.0, tries=4, seed=0, model="soma", steps=None, device=None, weights=None, sentences=None, strength=2.0, say=print):
    """what ARDY gives, as arrays that `convert.ardy` reads: every try, and a mark for each (the lower the better)

    text       a sentence, or [(sentence, seconds), ...]; a sentence holds for whole stretches of two seconds
    model      soma (30 pictures a second) or core (20)
    steps      fewer steps are quicker and rougher
    strength   how closely the sentence is followed"""
    parts = [(text, seconds)] if isinstance(text, str) else [(str(s), float(t)) for s, t in text]
    torch, load_model = ardy()
    device = place_for(torch, device)
    numbers = numbers_of([s for s, _ in parts], sentences, None, say)
    m = load_model(model, device=device, checkpoints_dir=weights, text_encoder=False)
    fps, token, at_once = float(m.motion_rep.fps), m.num_frames_per_token, m.gen_horizon_len
    n = max(int(round(sum(t for _, t in parts) * fps)), at_once // 2)
    # which sentence holds in which stretch
    ends = np.cumsum([t for _, t in parts]) * fps
    which = [int(np.searchsorted(ends, (k + 0.5) * at_once)) for k in range(int(np.ceil(n / at_once)))]
    words = [torch.tensor(numbers.get(s, np.zeros(4096, np.float32)), device=device) for s, _ in parts]
    if len(parts) > 1:
        several(m, [words[min(k, len(words) - 1)] for k in which])
    room = (int(10 * fps) // token) * token - at_once  # it has learnt from pieces of ten seconds
    most = int(m.diffusion.num_base_steps)
    torch.manual_seed(seed)
    say(f"making {n / fps:.1f} s, {tries} tries, on {device}" + ("; without a graphics card this takes minutes" if device == "cpu" else ""))
    with torch.no_grad():
        moved = m(
            [""] * tries,
            n,
            num_denoising_steps=min(steps or most, most),
            pad_mask=torch.ones(tries, n, dtype=torch.bool, device=device),
            first_heading_angle=torch.zeros(tries, device=device),
            motion_mask=None,
            observed_motion=None,
            cfg_weight=(strength, strength),
            crop_history_length=room // token * token,
            text_feat=words[0][None, None].expand(tries, 1, -1),
            text_pad_mask=torch.ones(tries, 1, dtype=torch.bool, device=device),
        )
        out = m.motion_rep.inverse(moved, is_normalized=True)
    bones = m.skeleton
    get = lambda k: out[k].float().cpu().numpy()
    J, feet = get("posed_joints"), out["foot_contacts"].cpu().numpy() > 0.5
    names = [str(x) for x in bones.bone_order_names]
    from scipy.spatial.transform import Rotation

    q = Rotation.from_matrix(get("local_rot_mats").reshape(-1, 3, 3)).as_quat()[:, [3, 0, 1, 2]].reshape(*J.shape[:3], 4)
    return dict(
        turns=q.astype(np.float32),
        hips=J[:, :, 0].astype(np.float32),
        feet=feet,
        marks=marks(J, feet, names, fps),
        names=np.array(names),
        up=bones.joint_parents.cpu().numpy(),
        rest=bones.neutral_joints.cpu().numpy(),
        fps=fps,
        text=" / ".join(s for s, _ in parts),
        about=WHAT,
        model=model,
        seed=seed,
    )


def several(model, words):
    """lets every stretch have its own sentence. ARDY has no switch for that, so its own step is given another one each time"""
    inner = model._generate_window
    count = iter(range(10**9))

    def step(*args, **more):
        args = list(args)
        k = min(next(count), len(words) - 1)
        args[5] = words[k][None, None].expand(args[5].shape[0], 1, -1)  # history, place, from, to, all, sentence, ...
        return inner(*args, **more)

    model._generate_window = step


def marks(J, feet, names, fps):
    """how much feet slide that should stand, and how much a movement jerks"""
    k = [names.index(x) for x in ("LeftFoot", "LeftToeBase", "RightFoot", "RightToeBase")]
    v = np.linalg.norm(np.diff(J[:, :, k][..., [0, 2]], axis=1), axis=-1) * fps
    on = feet[:, 1:]
    slide = (v * on).sum((1, 2)) / np.maximum(on.sum((1, 2)), 1)
    jolt = (np.linalg.norm(np.diff(J, 2, axis=1), axis=-1) * fps**2).max((1, 2))
    return slide * 2 + jolt / 400


def generate(text, seconds=4.0, tries=4, take=None, save=None, **options):
    """a movement from a sentence, raw: `clean` makes it usable. take: which of the tries; the best one if not given. save: keeps all tries (.npz)"""
    from .convert import ardy as read

    d = raw(text, seconds, tries, **options)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(save) if save else Path(folder) / "raw.npz"
        np.savez_compressed(path, **d)
        m = read(path, take)
    m.name = str(d["text"])[:60]
    m.about.update(origin=WHAT, model=str(d["model"]), seed=int(d["seed"]), made_by="a machine")
    return m
