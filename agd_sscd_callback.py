# -*- coding: utf-8 -*-
from dataclasses import dataclass
from typing import List, Dict, Any
import torch
import torch.nn.functional as F
from PIL import Image

from .sscd_embedder import SSCDEmbedder

Tensor = torch.Tensor

@dataclass
class AGDSSCDCfg:
    T: int = 50
    Delta: int = 6            # phase switch: A = T→Δ+1, B = Δ→1
    alpha_A: float = 0.05     # Phase-A ascent on L_pair
    gamma: float = 0.10       # Phase-B AGD step
    beta_pull: float = 1.0    # pull-back weight on L_pair
    mom: float = 0.90         # momentum
    l_hi: float = 2.0         # target min at end of A (soft)
    l_lo: float = 0.5         # target max at end of B (soft)
    sscd_every_k: int = 1     # compute SSCD every k steps
    device: str = "cuda"
    untargeted: bool = True

def _mse(a: Tensor, b: Tensor) -> Tensor:
    return F.mse_loss(a, b, reduction="mean")

def build_agd_sscd_callback(
    pipe,                      # DriveDreamer2Pipeline
    sscd: SSCDEmbedder,
    target_images: List[Image.Image],
    cfg: AGDSSCDCfg
):
    """
    Returns a callback(latents, noise_pred, timestep, step_index) → {"latents": new_latents}
    Route-1: Explore → Align, with SSCD as target alignment A(Vatt, t).
    """
    device = cfg.device
    if not cfg.untargeted:
        with torch.no_grad():
            z_tar = sscd.encode_targets(target_images).to(device)  # [D]
    else:
        z_tar = None  # untargeted 不需目标嵌入


    state: Dict[str, Any] = {
        "anchor": None,  # latent anchor x_t^V
        "m": None,       # momentum tensor
        "logs_ldiff": [],
        "logs_sscd": [],
        "z_src": None,
    }

    def _get_noise_pred(latents: Tensor, timestep: Tensor) -> Tensor:
        # replicate the same conditioning used inside pipeline __call__
        model_in = pipe.scheduler.scale_model_input(latents, timestep)
        out = pipe.unet(
            model_in,
            timestep,
            encoder_hidden_states=pipe._agd_ctx["encoder_hidden_states"],
            added_time_ids=pipe._agd_ctx["added_time_ids"],
            num_cams=pipe._agd_ctx["num_cams"],
            return_dict=False,
        )[0]
        return out

    def _decode_frames(latents: Tensor) -> Tensor:
        # returns frames tensor [T,C,H,W] in [0,1] (grad-enabled)
        # decode_latents returns BCHW(T) or similar; adapt to [T,C,H,W]
        vid = pipe.decode_latents(latents, num_frames=pipe._agd_ctx["num_frames"])  # expect [C,T,H,W] or [T,C,H,W]
        if vid.dim() == 4 and vid.shape[0] in (1,3):  # [C,T,H,W] → [T,C,H,W]
            vid = vid.permute(1,0,2,3).contiguous()
        return vid.clamp(0, 1)

    def callback(self, step: int, timestep: Tensor, tensor_inputs: Dict[str, Tensor]):
        latents: Tensor = tensor_inputs["latents"]           # x_{t-1}
        noise_pred: Tensor = tensor_inputs["noise_pred"]     # εθ(x_t, t; cond_target)

        # init anchor & momentum
        if state["anchor"] is None:
            state["anchor"] = latents.detach().clone()
            state["m"] = torch.zeros_like(latents)

        # anchor noise (clean cond)
        with torch.no_grad():
            noise_anchor = _get_noise_pred(state["anchor"], timestep)

        # paired diffusion loss
        l_pair = _mse(noise_pred, noise_anchor)  # scalar

        # ---------- Phase switch ----------
        if step < cfg.Delta:
            # Phase-A: increase L_pair (explore)
            latents = latents.detach().requires_grad_(True)
            g = torch.autograd.grad(l_pair, latents, retain_graph=False)[0]
            latents = (latents + cfg.alpha_A * torch.sign(g)).detach()
        else:
            # Phase-B: SSCD align + pull-back (AGD)
            do_sscd = ((cfg.sscd_every_k <= 1) or (step % cfg.sscd_every_k == 0))
            if do_sscd:
                latents = latents.detach().requires_grad_(True)
                frames = _decode_frames(latents)                  # [T,C,H,W] in [0,1]
                z_vid = sscd.encode_frames_for_grad(frames)       # [D]
                a_score = SSCDEmbedder.cosine_sim(z_vid, z_tar)   # scalar
                g_a = torch.autograd.grad(a_score, latents, retain_graph=True)[0]
                g_p = torch.autograd.grad(l_pair,   latents, retain_graph=False)[0]
                state["m"] = cfg.mom * state["m"] + (1-cfg.mom) * (g_a - cfg.beta_pull * g_p)
                latents = (latents + cfg.gamma * torch.sign(state["m"])).detach()
            else:
                # only pull-back to keep fidelity if skipping SSCD this step
                latents = latents.detach().requires_grad_(True)
                g_p = torch.autograd.grad(l_pair, latents, retain_graph=False)[0]
                state["m"] = cfg.mom * state["m"] + (1-cfg.mom) * (- cfg.beta_pull * g_p)
                latents = (latents + cfg.gamma * torch.sign(state["m"])).detach()

        # advance anchor by clean step (no injection)
        state["anchor"] = pipe.scheduler.step(noise_anchor, timestep, state["anchor"]).prev_sample.detach()

        state["logs_ldiff"].append(float(l_pair.detach().cpu()))
        if step >= cfg.Delta:
            if "a_score" in locals():
                state["logs_sscd"].append(float(a_score.detach().cpu()))

        return {"latents": latents}

    # expose logs getter
    callback.logs = state
    return callback
