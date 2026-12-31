"""What NVIDIA GEM-X saw in a video -> one file for neuralmotion/capture.py. Runs where GEM-X is installed, in its folder; see docs/capture.md.

    python gem_export.py motion.pt seen.npz"""

import sys

import numpy as np
import torch
from gem.common.soma import SomaFixedGs1BodyAdapter, SomaRuntimeConfig

d = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
d = {**d, **d.get("raw_predictions", {})}  # before its own repair, which is made for the body it saw
body = SomaFixedGs1BodyAdapter(SomaRuntimeConfig(data_root="assets/soma", device="cuda", lod="xlo", enable_procedural_transforms=True))


def bones(p):
    keys = ("body_pose", "global_orient", "transl", "identity_coeffs", "scale_params")
    with torch.inference_mode():
        o = body(**{k: p[k].float().cuda() for k in keys}, apply_correctives=False, return_joints_only=True, repose_to_bind_pose=True)
    return o["transforms"][0].cpu().numpy(), o["joints"][0].cpu().numpy()


room, _ = bones(d["pred_soma_params_global"])
_, view = bones(d["pred_soma_params_incam"])
still = {k: v if k in ("identity_coeffs", "scale_params") else torch.zeros_like(v) for k, v in d["pred_soma_params_global"].items()}
names, up = body.runtime.public_joint_names, body.runtime.output_joint_parent_ids.cpu().numpy()
np.savez_compressed(
    sys.argv[2], names=[str(n) for n in names], up=up, turns_places=room, rest=bones(still)[0][0], in_view=view,
    contacts=d["static_conf_logits"][0].float().numpy(), fps=30.0,
)
