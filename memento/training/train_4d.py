"""Dynamic-4D NVS training (GT-pose mode) on the VGGT-Omega backbone.

Per sample, the backbone encodes the INPUT views, the predictor lifts them to 4D FreeTimeGS
Gaussians in the GT camera frame, and the renderer renders the TARGET views at their GT poses
and timestamps, supervised photometrically. Optional modes cover a trainable backbone with a
frozen depth teacher, frame-block-causal attention with causal prefix rendering, anchor-scale
world normalization, and the bidirectional TLoD multiscale path.

    torchrun --standalone --nproc_per_node=N -m memento.training.train_4d --config <cfg.yaml>
"""

import argparse
import json
import os
import time
from contextlib import nullcontext
from dataclasses import replace as dc_replace

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from memento.data import build_4d_dataset, configured_4d_image_shapes
from memento.models import VGGTOmega
from memento.models.aggregator import assemble_feedback, empty_feedback
from memento.models.gaussian import Gaussian4DPredictor, GaussianRenderer4D
from memento.training.checkpoint_contract import (
    make_checkpoint_contract,
    validate_checkpoint_contract,
)
from memento.training.config import load_config
from memento.training.losses import NVSLoss
from memento.training.train import (
    _atomic_save,
    _load_resume_ckpt,
    build_scheduler,
    freeze_backbone,
    is_dist,
    load_base_checkpoint,
    save_viz,
    setup_distributed,
)


def normalize_intrinsics(intr_px: torch.Tensor, hw: tuple[int, int]) -> torch.Tensor:
    h, w = hw
    out = intr_px.clone()
    out[..., 0, :] = intr_px[..., 0, :] / w
    out[..., 1, :] = intr_px[..., 1, :] / h
    return out


def validate_multi_aspect_batching(data_cfg, batch_size: int) -> tuple[tuple[int, int], ...]:
    """Fail before DataLoader collation when differently-shaped specs could share a batch."""
    shapes = configured_4d_image_shapes(data_cfg)
    if len(shapes) > 1 and batch_size != 1:
        raise ValueError(
            f"multi-aspect 4D data requires batch_size=1, got batch_size={batch_size} "
            f"for image shapes {list(shapes)}"
        )
    return shapes


def batch_image_hw(inp: dict, tgt: dict) -> tuple[int, int]:
    """Read the current render size from a collated batch and validate input/target parity."""
    input_images = inp["image"]
    target_images = tgt["image"]
    if input_images.ndim != 5 or target_images.ndim != 5:
        raise ValueError(
            f"expected input/target image tensors shaped (B,S,3,H,W), got "
            f"{tuple(input_images.shape)} and {tuple(target_images.shape)}"
        )
    input_hw = tuple(int(v) for v in input_images.shape[-2:])
    target_hw = tuple(int(v) for v in target_images.shape[-2:])
    if target_hw != input_hw:
        raise ValueError(f"input/target image shape mismatch: {input_hw} vs {target_hw}")
    return input_hw


@torch.no_grad()
def compute_anchor_scale(model, images: torch.Tensor, n_anchor: int,
                         source: str = "teacher") -> torch.Tensor:
    """Median anchor-only depth from the frozen teacher or live student (stop-gradient)."""
    if source not in {"teacher", "student"}:
        raise ValueError(f"anchor scale source must be teacher or student, got {source!r}")
    if not (1 <= n_anchor <= images.shape[1]):
        raise ValueError(f"n_anchor={n_anchor} outside input frame count {images.shape[1]}")
    a_img = images[:, :n_anchor]
    cuda = images.device.type == "cuda"
    amp = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if cuda else None

    def amp_ctx():
        return torch.autocast(device_type="cuda", dtype=amp) if cuda else nullcontext()

    def fp32_ctx():
        return torch.autocast(device_type="cuda", enabled=False) if cuda else nullcontext()

    if source == "student":
        if getattr(model, "dense_head_student", None) is None:
            raise ValueError("student anchor scale requires dense_head_student")
        with amp_ctx():
            tok, pts = model.aggregator(a_img)
        with fp32_ctx():
            out = model.dense_head_student(
                tok, images=a_img, patch_token_start=pts, frames_chunk_size=4
            )
    elif getattr(model, "teacher_aggregator", None) is not None:
        with amp_ctx():
            tok, pts = model.teacher_aggregator(a_img)
            out = model.teacher_dense_head(tok, images=a_img, patch_token_start=pts)
    else:
        # No deepcopy teacher (frozen-backbone mode): the live aggregator + base dense head
        # ARE frozen, so they serve as the stationary anchor.
        with amp_ctx():
            tok, pts = model.aggregator(a_img)
        with fp32_ctx():
            out = model.dense_head(tok, images=a_img, patch_token_start=pts)
    d = out[0].float()                                   # (B, n_anchor, H, W, 1)
    return d.reshape(d.shape[0], -1).median(dim=1).values.clamp_min(1e-3)


def canonical_from_anchor(anchor_c2w: torch.Tensor) -> torch.Tensor:
    """Camera alignment (cf. 4DGT's `align_cameras`): the world->canonical SE3 that maps
    the ANCHOR block's average camera pose to identity.

    Orientation + origin normalisation: every window (and, in streaming, every stream,
    since the anchor block is fixed) presents the network with a canonical frame instead
    of the dataset's arbitrary world axes. The anchor poses are averaged (SVD-orthonormalised
    rotation mean, mean position); 4DGT additionally applies a look-at-centre convention,
    which is not replicated here. Scale is NOT touched (s_anchor owns scale, separately).

    anchor_c2w: (B, A, 4, 4) -> returns T (B, 4, 4) with T @ c2w_avg == I.
    """
    rot = anchor_c2w[..., :3, :3].mean(dim=1)                    # (B, 3, 3)
    U, _, Vt = torch.linalg.svd(rot)
    R = U @ Vt
    # keep a proper rotation (det +1): flip the last singular direction if needed
    det = torch.linalg.det(R)
    fix = torch.ones_like(U[..., 0, :])
    fix[..., -1] = torch.sign(det)
    R = (U * fix[..., None, :]) @ Vt
    p = anchor_c2w[..., :3, 3].mean(dim=1)                       # (B, 3)
    T = torch.zeros_like(anchor_c2w[:, 0])
    T[..., :3, :3] = R.transpose(-1, -2)
    T[..., :3, 3] = -(R.transpose(-1, -2) @ p[..., None])[..., 0]
    T[..., 3, 3] = 1.0
    return T


def anchor_scale_source_for_step(cfg, step: int) -> str:
    """Teacher warmup followed by the self-scale checkpoint contract."""
    return ("student" if cfg.self_scale and step >= cfg.self_scale_warmup else "teacher")


def checkpoint_contract(cfg) -> dict[str, object]:
    # Record the decode options too, so evaluation tools can verify they decode the
    # checkpoint the way it was trained (see checkpoint_contract.DECODE_KEYS).
    from memento.training.checkpoint_contract import DECODE_KEYS
    decode = {}
    for key in DECODE_KEYS:
        if hasattr(cfg, key):
            decode[key] = getattr(cfg, key)
    return make_checkpoint_contract(
        cfg.renderer, "student" if cfg.self_scale else "teacher", decode
    )


def validate_resume_contract(checkpoint: dict, cfg, path: str | None = None) -> None:
    """Reject decode-contract drift on resume; pre-contract checkpoints are legacy 3DGS."""
    try:
        validate_checkpoint_contract(
            checkpoint,
            renderer=cfg.renderer,
            anchor_scale_source="student" if cfg.self_scale else "teacher",
            label=f"resume checkpoint {path}" if path else "resume checkpoint",
        )
    except ValueError as error:
        raise RuntimeError(
            f"{error} Use a weights-only warm-start for a new contract."
        ) from error


def effective_2dgs_reg_weights(loss_cfg, step: int) -> tuple[float, float]:
    """2DGS distortion/normal weights: a delayed step-on at reg_ramp_start, not a linear ramp."""
    if step < loss_cfg.reg_ramp_start:
        return 0.0, 0.0
    return float(loss_cfg.w_distort), float(loss_cfg.w_normal)


def validate_recipe_config(cfg) -> None:
    """Validate the renderer, self-scale, 2DGS-regularizer and exposure-jitter settings."""
    if cfg.renderer not in {"3dgs", "2dgs"}:
        raise ValueError(f"renderer must be '3dgs' or '2dgs', got {cfg.renderer!r}")
    if cfg.self_scale_warmup < 0:
        raise ValueError(f"self_scale_warmup must be >= 0, got {cfg.self_scale_warmup}")
    if cfg.self_scale:
        if not cfg.anchor_scale or not cfg.gs_student:
            raise ValueError("self_scale requires anchor_scale=True and gs_student=True")
        if cfg.self_scale_warmup >= cfg.optim.max_steps:
            raise ValueError(
                f"self_scale_warmup={cfg.self_scale_warmup} must be below max_steps="
                f"{cfg.optim.max_steps} so the student source is exercised"
            )
    if cfg.loss.w_distort < 0 or cfg.loss.w_normal < 0:
        raise ValueError("w_distort and w_normal must be non-negative")
    if cfg.loss.reg_ramp_start < 0:
        raise ValueError(f"reg_ramp_start must be >= 0, got {cfg.loss.reg_ramp_start}")
    if cfg.renderer != "2dgs" and (cfg.loss.w_distort > 0 or cfg.loss.w_normal > 0):
        raise ValueError("2DGS distortion/normal weights require renderer='2dgs'")
    if (cfg.loss.w_distort > 0 or cfg.loss.w_normal > 0) \
            and cfg.loss.reg_ramp_start >= cfg.optim.max_steps:
        raise ValueError("reg_ramp_start must be below max_steps when 2DGS regs are enabled")

    jitter_specs = [
        spec for spec in cfg.data.datasets
        if spec.get("exp_jitter", cfg.data.exp_jitter)
    ]
    if any(spec.get("name") != "aria4dgt" for spec in jitter_specs):
        raise ValueError("exp_jitter is implemented only for aria4dgt dataset specs")
    for spec in jitter_specs or ([{}] if cfg.data.exp_jitter else []):
        gain = float(spec.get("exp_jitter_gain", cfg.data.exp_jitter_gain))
        bias = float(spec.get("exp_jitter_bias", cfg.data.exp_jitter_bias))
        gamma = float(spec.get("exp_jitter_gamma", cfg.data.exp_jitter_gamma))
        if not (0 <= gain < 1) or bias < 0 or not (0 <= gamma < 1):
            raise ValueError(
                "exposure jitter needs gain/gamma in [0, 1) and bias >= 0, got "
                f"gain={gain}, bias={bias}, gamma={gamma}"
            )


def emit_keep_mask(n_in: int, n_anchor: int, stride: int, offset: int, g_pf: int,
                   device) -> torch.Tensor | None:
    """Per-Gaussian 0/1 float mask implementing sparse re-emission (keyframe emission dropout):
    anchor frames are always kept; among the rest, only frames with
    (index - n_anchor - offset) % stride == 0 keep their emissions in the render. The
    frame-major Gaussian layout (the predictor contract) makes the frame->Gaussian expansion
    a repeat_interleave. Returns None when stride <= 1
    (no-op). offset in [0, stride) sets the keyframe phase; any target then sits at most
    stride-1 frames after its nearest kept emission."""
    if stride <= 1:
        return None
    keep_f = torch.zeros(n_in, dtype=torch.bool, device=device)
    keep_f[:n_anchor] = True
    keep_f[n_anchor + (offset % stride)::stride] = True
    return keep_f.repeat_interleave(g_pf).float()


def apply_warmstart(model, ckpt_path, cfg, log=print):
    """Weights-only warm-start from a prior 4D checkpoint ON TOP of the base depth checkpoint.

    Loads the source's trainable params (aggregator, student depth head, gs head) into the LIVE
    modules; the frozen teacher (already snapshotted from base by build_frozen_teacher) and the
    frozen base depth/camera heads are intentionally NOT overwritten, so the distill anchor stays
    the base-depth prior. The gs output projection's final conv (whose width depends on the motion
    degrees) is block-wise remapped, not loaded, so the learned ms3/omega coefficients land in the
    correct polynomial slots (see ``warmstart.remap_gs_output_channels``)."""
    from memento.training.warmstart import remap_gs_output_channels

    sd = torch.load(ckpt_path, map_location="cpu")
    sd = sd.get("model", sd)  # 4D training ckpts save {"step","model"=trainable params only,...}
    sd = {(k[len("module."):] if k.startswith("module.") else k): v for k, v in sd.items()}
    # The gs output projection's final conv changes width with the motion degrees -> remap, not load.
    n_last = len(model.gs_head.proj_gs) - 1
    pw, pb = f"gs_head.proj_gs.{n_last}.weight", f"gs_head.proj_gs.{n_last}.bias"
    old_w, old_b = sd.pop(pw, None), sd.pop(pb, None)

    missing, unexpected = model.load_state_dict(sd, strict=False)  # frozen base/teacher keys absent = expected
    n_agg = sum(k.startswith("aggregator.") for k in sd)
    n_stu = sum(k.startswith("dense_head_student.") for k in sd)
    n_gs = sum(k.startswith("gs_head.") for k in sd)
    remapped = False
    if old_w is not None and old_b is not None:
        conv = model.gs_head.proj_gs[n_last]
        remap_gs_output_channels(conv.weight.data, conv.bias.data, old_w, old_b,
                                 cfg.warmstart_old_ms3_deg, cfg.warmstart_old_omega_deg,
                                 cfg.ms3_deg, cfg.omega_deg,
                                 new_static_bit=getattr(cfg, "static_bit", False))
        remapped = True
    log(f"[warmstart] {ckpt_path}: loaded aggregator={n_agg} student={n_stu} gs_head={n_gs}; "
        f"gs proj '{pw}' block-remapped={remapped} (ms3 {cfg.warmstart_old_ms3_deg}->{cfg.ms3_deg}, "
        f"omega {cfg.warmstart_old_omega_deg}->{cfg.omega_deg}); {len(unexpected)} unexpected key(s); "
        f"{len(missing)} model keys not in ckpt (frozen base/teacher heads, expected).")
    if unexpected:
        log(f"[warmstart] WARNING unexpected keys (in ckpt, not in model): {unexpected[:5]}")


def _carryover_optimizer_state(optimizer, ck, device, new_named_flat, is_head):
    """Carry AdamW moments over by parameter name when the param-group composition changed.

    Used when resuming from a parent checkpoint that lacks newly added parameters (e.g. a
    zero-init aggregator.scene_mem_gate): ``optimizer.load_state_dict`` rejects the
    group-size mismatch, and restarting all moments would change the optimization of every
    existing parameter. Optimizer state ids follow construction order (head params then
    backbone params; the 1- and 2-group paths build from the same flat list) and the
    checkpoint's ``model`` dict holds the same params in named_parameters order, so ids map
    to names deterministically. Existing params keep their moments; only new params start
    fresh. Group hyperparams are NOT restored: the scheduler restore re-derives the LR at the
    next step, exactly as a clean resume does. Returns (n_carried, fresh_names), or None when
    the checkpoint's layout defeats the mapping (the caller then falls back to fresh moments)."""
    opt_sd = ck.get("optimizer")
    model_sd = ck.get("model")
    if not isinstance(opt_sd, dict) or not isinstance(model_sd, dict):
        return None
    old_names = list(model_sd.keys())
    old_flat = ([n for n in old_names if is_head(n)]
                + [n for n in old_names if not is_head(n)])
    group_ids = [i for g in opt_sd.get("param_groups", []) for i in g.get("params", [])]
    if len(group_ids) != len(old_flat):
        return None
    id_to_name = dict(zip(group_ids, old_flat))
    state_by_name = {}
    for pid, st in opt_sd.get("state", {}).items():
        name = id_to_name.get(int(pid))
        if name is None:
            return None
        state_by_name[name] = st
    old_name_set = set(old_flat)
    carried, fresh = 0, []
    for name, param in new_named_flat:
        st = state_by_name.get(name)
        if st is None:
            if name not in old_name_set:
                fresh.append(name)
            continue    # existed but never stepped -> lazily re-created, still consistent
        optimizer.state[param] = {k: (v.to(device) if torch.is_tensor(v) else v)
                                  for k, v in st.items()}
        carried += 1
    return carried, fresh


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    validate_recipe_config(cfg)
    validate_multi_aspect_batching(cfg.data, cfg.batch_size)

    # Guard the degenerate config: the multiscale/128-frame recipe wants num_input < num_target with
    # target_mode="superset". In "disjoint" mode num_input >= num_target can't hold out enough novel
    # frames (silent trivial self-recon), so fail loud instead of training the wrong objective.
    if cfg.multiscale and cfg.data.target_mode != "superset" and cfg.data.num_input >= cfg.data.num_target:
        raise ValueError(
            f"multiscale + target_mode='{cfg.data.target_mode}' + num_input({cfg.data.num_input}) >= "
            f"num_target({cfg.data.num_target}) is degenerate; set target_mode='superset' (recommended) "
            f"or num_input < num_target.")
    if cfg.multiscale and not cfg.gs_student:
        raise ValueError("multiscale=True requires gs_student=True (MultiScale4D drives the student "
                         "depth + gs heads; without them the forward fails deep in _encode_level)")
    # --- Causal/streaming guards: fail loud on any inconsistent combination. ---
    if cfg.causal:
        if cfg.multiscale:
            raise ValueError("causal=True is the single-scale streaming path; TLoD multiscale is "
                             "bidirectional by construction — set multiscale=false")
        if not cfg.gs_student:
            raise ValueError("causal=True requires gs_student=True")
        if not cfg.anchor_scale:
            raise ValueError("causal=True requires anchor_scale=True (the per-window extent/median "
                             "auto-scale reads the whole window — not causal, and unstable for an "
                             "accumulated Gaussian set)")
        if not (1 <= cfg.anchor_frames < cfg.data.num_input):
            raise ValueError(f"anchor_frames={cfg.anchor_frames} must be in [1, num_input="
                             f"{cfg.data.num_input})")
        if not (1 <= cfg.causal_window_min <= cfg.causal_window_max):
            raise ValueError(f"need 1 <= causal_window_min({cfg.causal_window_min}) <= "
                             f"causal_window_max({cfg.causal_window_max})")
    if max(cfg.emit_stride_set) > 1:
        if not cfg.causal:
            raise ValueError("emit_stride_set with strides > 1 (sparse re-emission) requires "
                             "causal=True — prefix rendering is what makes a gap target read "
                             "from PAST kept emissions instead of the whole window")
        if min(cfg.emit_stride_set) < 1:
            raise ValueError(f"emit_stride_set {cfg.emit_stride_set} must be all >= 1")
        if max(cfg.emit_stride_set) > cfg.data.num_input - cfg.anchor_frames:
            raise ValueError(
                f"max emit stride {max(cfg.emit_stride_set)} > num_input - anchor_frames = "
                f"{cfg.data.num_input - cfg.anchor_frames}: some phases would keep no "
                f"non-anchor emission at all")
    if cfg.feedback_input:
        if not cfg.causal or cfg.multiscale or not cfg.gs_student or not cfg.anchor_scale:
            raise ValueError("feedback_input (render-feedback input) requires the causal "
                             "single-scale student path (causal=True, multiscale=False, gs_student=True, "
                             "anchor_scale=True) — the feedback is a causal prefix render")
        if not (0.0 < cfg.feedback_p <= 1.0):
            raise ValueError(f"feedback_p={cfg.feedback_p} must be in (0, 1]")
    if cfg.data.future_frac > 0:
        if not cfg.causal or cfg.data.target_mode != "superset":
            raise ValueError("future_frac (revisit/future targets) requires causal=True + "
                             "target_mode='superset' — a future target must be a prefix "
                             "render of the whole window")
        max_frac = (cfg.data.num_target - cfg.data.num_input) / cfg.data.num_target
        if cfg.data.future_frac > max_frac + 1e-9:
            raise ValueError(f"future_frac={cfg.data.future_frac} > (num_target-num_input)/"
                             f"num_target={max_frac:.3f}: only NOVEL in-window slots can be "
                             f"replaced (recon slots anchor the window)")
        if not (0.0 < cfg.data.future_min_s < cfg.data.future_max_s):
            raise ValueError(f"need 0 < future_min_s({cfg.data.future_min_s}) < "
                             f"future_max_s({cfg.data.future_max_s})")
    if cfg.data.fps_set and cfg.data.fps not in cfg.data.fps_set:
        raise ValueError(f"fps_set {cfg.data.fps_set} must contain the base fps {cfg.data.fps} "
                         f"(the inference-matched regime must stay in-distribution)")
    if cfg.static_bit:
        if cfg.multiscale or not cfg.gs_student:
            raise ValueError("static_bit (static-bit option) requires the single-scale "
                             "gs_student path (the multiscale adapter does not carry the channel)")
        if cfg.loss.w_static > 0 and not (cfg.loss.covt_flow_gate and cfg.data.load_flow):
            raise ValueError("loss.w_static > 0 needs covt_flow_gate + data.load_flow — the "
                             "static label IS the flow residual (flow_speed < "
                             "flow_motion_thresh); without it the gate has no supervision")
    if cfg.causal_keep_specials and not cfg.causal:
        raise ValueError("causal_keep_specials (evicted special-token retention) requires "
                         "causal=True — it is a third segment of the frame-block-causal mask")
    if cfg.scene_mem_tokens > 0:
        if not cfg.causal or cfg.multiscale:
            raise ValueError("scene_mem_tokens > 0 requires the causal single-scale path "
                             "(memory holds frames evicted from the causal window)")
        if cfg.causal_keep_specials:
            raise ValueError("scene_mem and causal_keep_specials are mutually exclusive "
                             "third segments of the causal mask")
        if cfg.scene_mem_grid < 1:
            raise ValueError(f"scene_mem_grid must be >= 1, got {cfg.scene_mem_grid}")
        if cfg.scene_mem_novelty > 0 and cfg.batch_size != 1:
            raise ValueError("scene_mem_novelty > 0 (adaptive selection) is per-batch-"
                             "element ragged and requires batch_size=1")
        if not (0.0 <= cfg.scene_mem_novelty < 1.0):
            raise ValueError(f"scene_mem_novelty must be in [0, 1), got "
                             f"{cfg.scene_mem_novelty}")
        if not (0.0 <= cfg.scene_mem_gate_init < 0.5):
            raise ValueError(f"scene_mem_gate_init must be in [0, 0.5) — a warm gate is "
                             f"a small additive read, not a takeover; got "
                             f"{cfg.scene_mem_gate_init}")
    if (cfg.scene_mem_gate_init != 0.0 or cfg.scene_mem_adapter) \
            and cfg.scene_mem_tokens <= 0:
        raise ValueError("scene_mem_gate_init/scene_mem_adapter require "
                         "scene_mem_tokens > 0 (there is no read to warm or align)")
    if cfg.anchor_scale and not cfg.gs_student:
        raise ValueError("anchor_scale needs a frozen depth anchor (gs_student=True)")
    if cfg.anchor_scale and cfg.multiscale:
        raise ValueError("anchor_scale is the predictor-path world normalization; MultiScale4D "
                         "applies its own internal auto-scale — combining them double-scales")
    if cfg.use_magic_predictor and cfg.gaussian_stride > 1:
        raise ValueError("use_magic_predictor and gaussian_stride>1 are mutually exclusive")

    rank, world_size, local_rank = setup_distributed()
    device = torch.device("cuda", local_rank)
    is_main = rank == 0
    torch.manual_seed(cfg.seed + rank)
    if is_main:
        os.makedirs(os.path.join(cfg.output_dir, "viz"), exist_ok=True)
        os.makedirs(os.path.join(cfg.output_dir, "ckpt"), exist_ok=True)

    model = VGGTOmega(enable_gaussian=True, dynamic_4d=True,
                      ms3_deg=cfg.ms3_deg, omega_deg=cfg.omega_deg,
                      gs_student=cfg.gs_student,
                      train_backbone=cfg.train_backbone,
                      agg_use_checkpoint=cfg.agg_use_checkpoint,
                      feedback_input=cfg.feedback_input,
                      static_bit=cfg.static_bit,
                      scene_mem_tokens=cfg.scene_mem_tokens,
                      scene_mem_grid=cfg.scene_mem_grid,
                      scene_mem_novelty=cfg.scene_mem_novelty,
                      scene_mem_gate_init=cfg.scene_mem_gate_init,
                      scene_mem_adapter=cfg.scene_mem_adapter)
    # FAIL LOUD on a missing/empty base checkpoint: silently skipping the load would train a
    # randomly-initialised backbone on this rank, and a per-rank config mismatch would only
    # surface later as an opaque DDP parameter-count error.
    if not cfg.base_checkpoint:
        raise ValueError(
            "base_checkpoint is empty — refusing to train a randomly-initialised backbone. "
            "This usually means the config file is not the one this run intended.")
    if not os.path.exists(cfg.base_checkpoint):
        raise FileNotFoundError(
            f"base_checkpoint {cfg.base_checkpoint} does not exist on this rank — the file "
            "is missing on this node. Failing now instead of training a wrong model.")
    load_base_checkpoint(model, cfg.base_checkpoint)
    if cfg.gs_student and cfg.train_backbone:
        # MUST run AFTER load_base_checkpoint so the teacher snapshots the PRETRAINED backbone
        # (a deepcopy in __init__ would freeze the random init — a silent garbage anchor).
        model.build_frozen_teacher()
    # Warm-start AFTER the teacher snapshot (teacher stays the base-depth anchor) but BEFORE freezing:
    # loads the source's trained aggregator/student/gs weights into the live modules
    # (gs proj block-remapped).
    if cfg.warmstart_from:
        if not os.path.exists(cfg.warmstart_from):
            raise FileNotFoundError(
                f"warmstart_from {cfg.warmstart_from} does not exist on this rank — the "
                "warm-start was requested but the file is missing here. Continuing would train "
                "this rank from base while its peers train from the warm-start.")
        apply_warmstart(model, cfg.warmstart_from, cfg,
                        log=(lambda m: print(m, flush=True)) if is_main else (lambda m: None))
    trainable_names = freeze_backbone(model, train_backbone=cfg.train_backbone)
    if is_dist():
        # Name the divergence before DDP does: DDP reports only a per-rank parameter-count
        # mismatch. Every rank must agree on the contract that determines the parameter set.
        probe = torch.tensor(
            [float(len(trainable_names)), float(cfg.train_backbone), float(cfg.gs_student),
             float(cfg.ms3_deg), float(cfg.omega_deg), float(cfg.static_bit)],
            device=f"cuda:{local_rank}")
        lo, hi = probe.clone(), probe.clone()
        dist.all_reduce(lo, op=dist.ReduceOp.MIN)
        dist.all_reduce(hi, op=dist.ReduceOp.MAX)
        if not torch.equal(lo, hi):
            fields = ["n_trainable", "train_backbone", "gs_student", "ms3_deg",
                      "omega_deg", "static_bit"]
            bad = [f"{n}: this rank {float(p)}, all-rank range [{float(a)}, {float(b)}]"
                   for n, p, a, b in zip(fields, probe, lo, hi) if float(a) != float(b)]
            raise RuntimeError(
                f"rank {rank}: model contract differs across ranks — " + "; ".join(bad) +
                ". Ranks are not training the same model; the config files diverge "
                "across ranks.")
    model = model.to(device)
    model.train()
    if is_main:
        n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"[rank0] dynamic-4D head trainable: {len(trainable_names)} tensors, {n_train/1e6:.2f}M", flush=True)

    renderer = GaussianRenderer4D(
        background_color=cfg.background_color, renderer=cfg.renderer
    ).to(device)
    if cfg.multiscale:
        # TLoD multiscale path: DDP-wrap the MultiScale4D forward module so its forward (the one we call)
        # prepares the DDP reducer correctly; the underlying VGGTOmega is its submodule so the SAME
        # trainable params are synced. The aggregator is reused 3x (one weight-shared call per level) +
        # internally gradient-checkpointed -> static_graph=True (robust for param-reuse + checkpointing,
        # graph is identical every step). Adapter is parameter-free (asserted).
        from memento.models.multiscale import MultiScale4D
        from memento.models.gaussian.adapter import UnifiedGaussian4DAdapter
        adapter = UnifiedGaussian4DAdapter(ms3_deg=cfg.ms3_deg, omega_deg=cfg.omega_deg,
                                           ms3_downmax_mult=8.0, omega_downmax_mult=8.0,
                                           scale_min=cfg.gs_scale_min, scale_max=cfg.gs_scale_max,
                                           velocity_max=cfg.gs_velocity_max,
                                           duration_max=cfg.gs_duration_max,
                                           duration_log_space=cfg.gs_duration_log,
                                           duration_floor=cfg.gs_duration_floor).to(device)
        assert not any(p.requires_grad for p in adapter.parameters()), \
            "UnifiedGaussian4DAdapter unexpectedly has trainable params (DDP/param-group assumption broken)"
        fwd_module = MultiScale4D(model, adapter, magic_num=cfg.magic_num, patch=cfg.magic_patch).to(device)
        predictor = None
        adapter_for_assert = adapter
        ddp_fwd = DDP(fwd_module, device_ids=[local_rank], find_unused_parameters=False,
                      static_graph=True) if is_dist() else fwd_module
    else:
        # Some parameters participate conditionally: the static-bit gs-head channel's only
        # gradient path is the static BCE, skipped on batches without flow, and the scene-memory
        # gate receives no gradient on a step whose sampled window evicts nothing
        # (k_win == num_input - anchor_frames). The used-parameter set can then differ across
        # ranks, and with find_unused_parameters=False the gradient all-reduce mismatches.
        # find_unused_parameters=True marks such params ready with zero grad; it is enabled
        # only for these options so other configs keep the cheaper False path.
        _find_unused = bool(getattr(cfg, "static_bit", False)) or cfg.scene_mem_tokens > 0
        ddp_fwd = DDP(model, device_ids=[local_rank],
                      find_unused_parameters=_find_unused) if is_dist() else model
        predictor = Gaussian4DPredictor(gaussian_stride=cfg.gaussian_stride,
                                        magic_num=cfg.magic_num if cfg.use_magic_predictor else 0,
                                        magic_patch=cfg.magic_patch,
                                        magic_coverage=cfg.magic_coverage,
                                        ms3_deg=cfg.ms3_deg, omega_deg=cfg.omega_deg,
                                        scale_min=cfg.gs_scale_min, scale_max=cfg.gs_scale_max,
                                        velocity_max=cfg.gs_velocity_max,
                                        duration_max=cfg.gs_duration_max,
                                        duration_log_space=cfg.gs_duration_log,
                                        duration_floor=cfg.gs_duration_floor,
                                        ms3_downmax_mult=cfg.gs_ms3_downmax_mult,
                                        omega_downmax_mult=cfg.gs_omega_downmax_mult,
                                        ms3_clamp=cfg.gs_ms3_clamp,
                                        omega_clamp=cfg.gs_omega_clamp,
                                        scale_footprint=cfg.gs_scale_footprint,
                                        footprint_mult_min=cfg.gs_footprint_mult_min,
                                        footprint_mult_max=cfg.gs_footprint_mult_max,
                                        footprint_cap=cfg.gs_footprint_cap,
                                        static_bit=cfg.static_bit).to(device)
        adapter_for_assert = predictor.adapter
    # Guard the gs head's channel width against the adapter's expected D4 (silent slicing otherwise).
    if cfg.gs_student:
        head_dim = model.gs_head.gs_output_dim
        assert head_dim == adapter_for_assert.D4, (
            f"gs_head gs_output_dim={head_dim} != adapter.D4={adapter_for_assert.D4} "
            f"(ms3_deg={cfg.ms3_deg}, omega_deg={cfg.omega_deg}) — channel mismatch"
        )
    criterion = NVSLoss(
        w_mse=cfg.loss.w_mse, w_lpips=cfg.loss.w_lpips, w_depth=0.0, lpips_net=cfg.loss.lpips_net,
        w_l1=cfg.loss.w_l1, w_ssim=cfg.loss.w_ssim, w_occ=cfg.loss.w_occ, w_scale=cfg.loss.w_scale,
        w_ms3=cfg.loss.w_ms3, w_omega=cfg.loss.w_omega, w_covt=cfg.loss.w_covt,
        w_depth_distill=cfg.loss.w_depth_distill,
        w_depth_gt=cfg.loss.w_depth_gt,
        w_depth_gt_ssim=cfg.loss.w_depth_gt_ssim,
        covt_prefer_long=cfg.loss.covt_prefer_long,
        covt_motion_thresh=cfg.loss.covt_motion_thresh,
        covt_scale_veto=cfg.loss.covt_scale_veto,
        lpips_max_views=cfg.loss.lpips_max_views,
        lpips_chunk=cfg.loss.lpips_chunk,
        covt_flow_gate=cfg.loss.covt_flow_gate,
        flow_motion_thresh=cfg.loss.flow_motion_thresh,
        w_mover_band=cfg.loss.w_mover_band,
        mover_band_lo=cfg.loss.mover_band_lo,
        mover_band_hi=cfg.loss.mover_band_hi,
        w_ms3_static=cfg.loss.w_ms3_static,
        w_static=cfg.loss.w_static,
        lpips_novel_only=cfg.loss.lpips_novel_only,
        w_distort=cfg.loss.w_distort,
        w_normal=cfg.loss.w_normal,
        w_lpips_alex=cfg.loss.w_lpips_alex,
        lpips_alex_scale=cfg.loss.lpips_alex_scale,
        w_bidir_distill=cfg.loss.w_bidir_distill,
        w_mono=cfg.loss.w_mono,
    ).to(device)

    dataset = build_4d_dataset(cfg.data)
    loader = DataLoader(dataset, batch_size=cfg.batch_size, num_workers=cfg.num_workers,
                        pin_memory=True, drop_last=True, persistent_workers=cfg.num_workers > 0)

    # Param groups: when train_backbone, the aggregator trains at lr*backbone_lr_mult and the NVS
    # heads at lr (AnySplat protects the pretrained prior). Split by DOTTED prefix, NOT substring,
    # so 'dense_head_student' does NOT fall into the backbone group; assert the partition so a
    # misroute fails loud instead of silently training 10x too slow.
    def _is_head(n):
        # aggregator.feedback_embed and the scene-memory gate/adapters are freshly
        # initialized: they take the full head LR, not the backbone-protection rate
        # (there is no pretrained prior to protect).
        return (n.startswith("dense_head_student") or n.startswith("gs_head")
                or n.startswith("aggregator.feedback_embed")
                or n.startswith("aggregator.scene_mem_gate")
                or n.startswith("aggregator.scene_mem_adapt"))
    head_named = [(n, p) for n, p in model.named_parameters() if p.requires_grad and _is_head(n)]
    backbone_named = [(n, p) for n, p in model.named_parameters() if p.requires_grad and not _is_head(n)]
    head_params = [p for _, p in head_named]
    backbone_params = [p for _, p in backbone_named]
    n_trainable = sum(1 for p in model.parameters() if p.requires_grad)
    assert len(head_params) + len(backbone_params) == n_trainable, "param-group partition mismatch"
    params = head_params + backbone_params  # flat list for clip_grad_norm_
    if cfg.train_backbone and backbone_params:
        param_groups = [
            {"params": head_params, "lr": cfg.optim.lr},
            {"params": backbone_params, "lr": cfg.optim.lr * cfg.optim.backbone_lr_mult},
        ]
        if is_main:
            print(f"[rank0] param groups: {len(head_params)} head @ lr={cfg.optim.lr:.1e}, "
                  f"{len(backbone_params)} backbone @ lr={cfg.optim.lr * cfg.optim.backbone_lr_mult:.1e} "
                  f"| head e.g. {[n for n,_ in head_named[:2]]} | backbone e.g. {[n for n,_ in backbone_named[:2]]}",
                  flush=True)
    else:
        param_groups = [{"params": params, "lr": cfg.optim.lr}]
    optimizer = torch.optim.AdamW(param_groups, lr=cfg.optim.lr, weight_decay=cfg.optim.weight_decay,
                                  betas=(cfg.optim.beta1, cfg.optim.beta2))
    scheduler = build_scheduler(optimizer, cfg.optim)

    step = 0
    ck, ck_path = _load_resume_ckpt(cfg.output_dir, cfg.resume)
    if ck is not None:
        validate_resume_contract(ck, cfg, ck_path)
        missing, _ = model.load_state_dict(ck["model"], strict=False)
        if cfg.train_backbone and is_main:
            # a trained-backbone ckpt MUST restore the aggregator; a half-reverted backbone is a
            # silent forgetting event, so warn loud if its keys are missing.
            agg_missing = [m for m in missing if m.startswith("aggregator.")]
            if agg_missing:
                print(f"[resume] WARNING: {len(agg_missing)} aggregator keys missing from ckpt "
                      f"(e.g. {agg_missing[:3]}) — backbone may be at base/random!", flush=True)
        try:
            optimizer.load_state_dict(ck["optimizer"])
        except ValueError as e:
            # Group-composition change (1<->2 groups, or a new param such as scene_mem_gate
            # when resuming from a parent checkpoint): carry moments over BY NAME so only the
            # genuinely new params start fresh; fall back to all-fresh if unmappable.
            carry = _carryover_optimizer_state(optimizer, ck, device,
                                               head_named + backbone_named, _is_head)
            if carry is None:
                print(f"[resume] optimizer state not loaded ({e}); starting AdamW moments fresh",
                      flush=True)
            else:
                carried, fresh = carry
                print(f"[resume] optimizer groups changed ({e}); carried AdamW moments for "
                      f"{carried} params by name; fresh (must be ONLY the newly added params): "
                      f"{fresh[:6]}", flush=True)
        else:
            for st in optimizer.state.values():
                for k, v in st.items():
                    if torch.is_tensor(v):
                        st[k] = v.to(device)
        scheduler.load_state_dict(ck["scheduler"])
        step = int(ck["step"])
        if is_main:
            print(f"[resume] {ck_path} -> step {step}", flush=True)
    # Every rank must resume the SAME step: with per-node checkpoint copies, a node whose
    # copy is missing would silently start at step 0 with warm-start weights while the
    # others continue at step N. The resume load happens AFTER the DDP broadcast, and DDP
    # only syncs gradients, so weights/lr/loss ramps would diverge permanently.
    if is_dist():
        smin = torch.tensor([float(step)], device=device)
        smax = smin.clone()
        dist.all_reduce(smin, op=dist.ReduceOp.MIN)
        dist.all_reduce(smax, op=dist.ReduceOp.MAX)
        if int(smin.item()) != int(smax.item()):
            raise RuntimeError(
                f"resume-step mismatch across ranks: min={int(smin.item())} max={int(smax.item())} "
                f"(this rank: {step}, ckpt: {ck_path}) — some rank failed to load the resume "
                f"checkpoint; aborting before silent weight divergence")

    log_path = os.path.join(cfg.output_dir, "train_log.jsonl")
    use_wandb = bool(cfg.wandb_project) and is_main
    if use_wandb:
        import wandb
        wandb.init(project=cfg.wandb_project, dir=cfg.output_dir, config=vars(cfg))

    skip_count = 0
    t0 = time.time()
    data_iter = iter(loader)
    while step < cfg.optim.max_steps:
        first_step = step == 0
        try:
            batch = next(data_iter)
        except StopIteration:
            # The aria4dgt IterableDataset is FINITE (one epoch); re-create the iterator for the
            # next epoch instead of crashing the whole job on StopIteration. persistent_workers
            # makes this cheap. Per-rank re-create is DDP-safe (steps stay lockstep; data-parallel
            # ranks don't need aligned samples).
            data_iter = iter(loader)
            batch = next(data_iter)
        inp, tgt = batch["input"], batch["target"]
        H, W = batch_image_hw(inp, tgt)
        images = inp["image"].to(device, non_blocking=True)             # (B, Sin, 3, H, W)
        c2w_in = inp["extrinsics_c2w"].to(device).float()
        intr_in = inp["intrinsics_px"].to(device).float()
        ts_in = inp["timestamps"].to(device).float()

        # Camera alignment: rotate/translate the whole window into the anchor block's
        # canonical frame BEFORE anchor-scale (rigid first, then scale — s_anchor is
        # image-derived and unaffected). Every camera consumer below (targets, mono,
        # bidir teacher) must receive the SAME transform.
        align_T = None
        if getattr(cfg, "align_cameras", False):
            align_T = canonical_from_anchor(c2w_in[:, :cfg.anchor_frames])
            c2w_in = torch.matmul(align_T[:, None], c2w_in)

        # Anchor scale: normalize GT translations into the anchor-defined world (see
        # compute_anchor_scale); the student depth is then used RAW (depth_scale=1).
        s_anchor = None
        anchor_scale_source = None
        if cfg.anchor_scale:
            anchor_scale_source = anchor_scale_source_for_step(cfg, step)
            s_anchor = compute_anchor_scale(
                model, images, cfg.anchor_frames, source=anchor_scale_source
            )   # (B,)
            if is_main and cfg.self_scale and step in {0, cfg.self_scale_warmup}:
                print(
                    f"[self_scale] step={step} anchor_scale_source={anchor_scale_source} "
                    f"warmup={cfg.self_scale_warmup}",
                    flush=True,
                )
            c2w_in = c2w_in.clone()
            c2w_in[..., :3, 3] /= s_anchor.view(-1, 1, 1)

        # Causal: sample this step's sliding-window size (per-rank independent is fine —
        # DDP only requires lockstep collectives, not identical graphs).
        causal_ctx = None
        if cfg.causal:
            k_win = int(torch.randint(cfg.causal_window_min, cfg.causal_window_max + 1, (1,)).item())
            causal_ctx = {"n_anchor": cfg.anchor_frames, "window": k_win,
                          "keep_specials": cfg.causal_keep_specials}

        # The per-step stochastic CONTROL-FLOW decisions (emit dropout on/off + stride/phase,
        # and the feedback on/off + frame selection below) MUST be identical across ranks. The
        # global RNG is seeded seed+rank, so a per-rank draw would make ranks disagree on
        # whether to run the feedback pass-1 forward, and divergent DDP forward-call counts
        # across ranks deadlock the reducer. A step-seeded CPU generator makes every rank draw
        # the same control flow (k_win stays per-rank: it only changes a mask value, never the
        # collective structure).
        g_sync = torch.Generator()
        g_sync.manual_seed(int(cfg.seed) + int(step))
        # Sample this step's emission stride/phase EARLY: the feedback renders (pass 1) and
        # the final supervised render must share ONE keyframe set.
        emit_stride, emit_offset = 1, 0
        if cfg.causal and max(cfg.emit_stride_set) > 1:
            if cfg.emit_ramp_end > cfg.emit_ramp_start:
                p_emit = min(1.0, max(0.0, (step - cfg.emit_ramp_start)
                                      / (cfg.emit_ramp_end - cfg.emit_ramp_start)))
            else:
                p_emit = 1.0 if step >= cfg.emit_ramp_start else 0.0
            if float(torch.rand(1, generator=g_sync).item()) < p_emit:
                ss = cfg.emit_stride_set
                emit_stride = int(ss[int(torch.randint(len(ss), (1,), generator=g_sync).item())])
                if emit_stride > 1:
                    emit_offset = int(torch.randint(emit_stride, (1,), generator=g_sync).item())

        gs_src = None      # per-Gaussian source ids for the flow gate (magic-predictor path)
        n_fb = 0
        if cfg.multiscale:
            # MultiScale4D consumes GT cameras+timestamps and returns the ready 4D Gaussians + the
            # predictions dict (depth/teacher_depth) in one DDP-tracked forward (replaces predictor).
            gaussians, predictions = ddp_fwd(images, c2w_in, intr_in, ts_in, (H, W), depth_scale=None)
        else:
            # Skip the full-window teacher once distill has decayed to 0 — ONLY safe in
            # anchor_scale mode, where the predictor never reads teacher_depth for scaling
            # (the legacy auto-scale would silently fall back to the STUDENT median, a
            # self-referential feedback loop). Saves a 64-frame bidirectional 1B forward per step for the
            # majority of the run.
            skip_teacher = cfg.anchor_scale and (
                cfg.loss.w_depth_distill == 0.0 or step >= cfg.loss.distill_decay_end)

            # Render-feedback pass 1 (no grad): forward with empty-map feedback -> Gaussians ->
            # render each selected frame's view from the STRICTLY-BEFORE causal prefix (emission
            # mask applied) -> real feedback for pass 2. Streaming inference computes the same
            # input for free (it renders the incoming frame from the persistent set before
            # encoding it). Frames not selected keep the empty-map default = feedback
            # dropout = the anchor/no-map regime stays in-distribution.
            feedback = None
            if cfg.feedback_input:
                feedback = empty_feedback(images)
                if cfg.feedback_ramp_end > cfg.feedback_ramp_start:
                    p_fb = min(1.0, max(0.0, (step - cfg.feedback_ramp_start)
                                        / (cfg.feedback_ramp_end - cfg.feedback_ramp_start)))
                else:
                    p_fb = 1.0 if step >= cfg.feedback_ramp_start else 0.0
                fb_idx = None
                if float(torch.rand(1, generator=g_sync).item()) < p_fb:
                    n_in = images.shape[1]
                    # rank-shared selection (g_sync): identical fb_idx across ranks -> identical
                    # number of DDP forward calls -> no reducer desync / NCCL hang.
                    sel = torch.rand(n_in - cfg.anchor_frames, generator=g_sync) < cfg.feedback_p
                    fb_idx = (torch.nonzero(sel).flatten() + cfg.anchor_frames).to(device)
                if fb_idx is not None and fb_idx.numel() > 0:
                    with torch.no_grad():
                        pred1 = ddp_fwd(images, causal_ctx=causal_ctx, skip_teacher=True,
                                        feedback=feedback)
                        g1 = predictor(pred1, c2w_in, intr_in, ts_in, (H, W),
                                       depth_scale=1.0 if cfg.anchor_scale else None)
                        g_pf1 = g1.means.shape[1] // images.shape[1]
                        if emit_stride > 1:
                            keep1 = emit_keep_mask(images.shape[1], cfg.anchor_frames,
                                                   emit_stride, emit_offset, g_pf1, device)
                            g1 = dc_replace(g1, opacities=g1.opacities * keep1[None, :])
                        # prefix = frames STRICTLY before i (i >= anchor, so the anchor
                        # block is always inside the prefix)
                        prefix1 = (fb_idx.view(1, -1) * g_pf1).expand(images.shape[0], -1)
                        r1 = renderer(g1, c2w_in[:, fb_idx],
                                      normalize_intrinsics(intr_in[:, fb_idx], (H, W)),
                                      ts_in[:, fb_idx], (H, W), prefix_counts=prefix1)
                        feedback[:, fb_idx] = assemble_feedback(
                            r1["color"].clamp(0, 1).float(), r1["alpha"].float(),
                            images[:, fb_idx]).to(feedback.dtype)
                        n_fb = int(fb_idx.numel())

            predictions = ddp_fwd(images, causal_ctx=causal_ctx, skip_teacher=skip_teacher,
                                  feedback=feedback)
            # Flow gate: the gate needs per-Gaussian source-pixel provenance to sample the
            # loader's residual-flow maps, so opt into the predictor's side return only when
            # the gate is on AND the batch carries the maps.
            # Residual colour: hand the predictor the input frames so each Gaussian's colour is
            # decoded as a residual on its OWN source pixel. None keeps the absolute-colour decode.
            pix = images if cfg.gs_pixel_color else None
            if cfg.loss.covt_flow_gate and "flow_residual" in inp:
                gaussians, gs_src = predictor(predictions, c2w_in, intr_in, ts_in, (H, W),
                                              depth_scale=1.0 if cfg.anchor_scale else None,
                                              return_source_ids=True, pixel_colors=pix)
            else:
                gaussians = predictor(predictions, c2w_in, intr_in, ts_in, (H, W),
                                      depth_scale=1.0 if cfg.anchor_scale else None,
                                      pixel_colors=pix)

        tgt_img = tgt["image"].to(device, non_blocking=True)            # (B, Sout, 3, H, W)
        tgt_c2w = tgt["extrinsics_c2w"].to(device).float()
        if align_T is not None:
            tgt_c2w = torch.matmul(align_T[:, None], tgt_c2w)
        if s_anchor is not None:
            tgt_c2w = tgt_c2w.clone()
            tgt_c2w[..., :3, 3] /= s_anchor.view(-1, 1, 1)
        tgt_intr_norm = normalize_intrinsics(tgt["intrinsics_px"].to(device).float(), (H, W))
        tgt_ts = tgt["timestamps"].to(device).float()

        # Dataset depth priors (loader emits them per target frame when data.load_depth).
        # NO s_anchor division: the loss's per-frame scale/shift alignment absorbs the world unit.
        tgt_depth = tgt.get("depth")
        tgt_depth_valid = None
        if tgt_depth is not None:
            tgt_depth = tgt_depth.to(device, non_blocking=True)
            tgt_depth_valid = tgt["depth_valid"].to(device, non_blocking=True)
        if first_step and (cfg.loss.w_depth_gt > 0 or cfg.loss.w_depth_gt_ssim > 0) and tgt_depth is None:
            print("[depth_gt] WARNING: w_depth_gt(_ssim) > 0 but the batch has no 'depth' — "
                  "set data.load_depth (the term will silently no-op otherwise)", flush=True)

        # Causal rendering: target at time tau sees only Gaussians from input frames with
        # timestamp <= tau (right=True counts an exactly-coincident input frame as visible);
        # the anchor block is always available (it is processed jointly at init).
        prefix_counts = None
        if cfg.causal:
            n_in = images.shape[1]
            g_pf = gaussians.means.shape[1] // n_in
            assert g_pf * n_in == gaussians.means.shape[1], \
                f"Gaussian count {gaussians.means.shape[1]} not an equal per-frame split of {n_in}"
            if first_step:  # searchsorted precondition; the loader emits ascending input times by construction
                assert bool((ts_in[:, 1:] >= ts_in[:, :-1]).all()), "input timestamps not ascending"
            visible = torch.searchsorted(ts_in.contiguous(), tgt_ts.contiguous(), right=True)
            prefix_counts = visible.clamp(min=cfg.anchor_frames, max=n_in) * g_pf

        # Sparse re-emission (render-time keyframe dropout; see config.emit_stride_set):
        # mask non-keyframe emissions out of the render so gap targets must be explained by
        # older kept Gaussians — persistence becomes loss-bearing. Uses the stride/phase
        # sampled BEFORE the forward (shared with the feedback renders). The loss
        # regularizers below still read the RAW `gaussians`; only the render sees the mask.
        render_gaussians = gaussians
        if emit_stride > 1:
            keep = emit_keep_mask(images.shape[1], cfg.anchor_frames, emit_stride,
                                  emit_offset, g_pf, device)
            render_gaussians = dc_replace(gaussians,
                                          opacities=gaussians.opacities * keep[None, :])

        rendered = renderer(render_gaussians, tgt_c2w, tgt_intr_norm, tgt_ts, (H, W),
                            prefix_counts=prefix_counts)

        # Bidirectional self-distillation teacher (StreamVGGT-style, at the render level).
        # A second NO-GRAD forward of the SAME weights WITHOUT the causal mask
        # (causal_ctx=None -> the bidirectional blocks, which validation check T1 proves
        # equivalent at n_anchor>=S) emits hindsight Gaussians; they are rendered at the
        # SAME views under the SAME prefix visibility and emission mask. The information
        # contract: identical Gaussian budget, identical visibility — only the attention
        # mask differs, so the student is taught "emit, for frames <= t, what hindsight
        # would emit", never shown the future. Costs one extra no-grad backbone forward
        # per step; the raw `model` is called (not ddp_fwd) so no reducer state
        # is touched under no_grad.
        teacher_color = None
        if cfg.loss.w_bidir_distill > 0 and not cfg.multiscale:
            # precision: the plain call matches the student's (the model owns its own
            # dtype handling; the step loop wraps neither forward in autocast)
            with torch.no_grad():
                t_pred = model(images, causal_ctx=None, skip_teacher=True,
                               feedback=feedback)
                t_gs = predictor(t_pred, c2w_in, intr_in, ts_in, (H, W),
                                 depth_scale=1.0 if cfg.anchor_scale else None)
                if emit_stride > 1:
                    t_gs = dc_replace(t_gs, opacities=t_gs.opacities * keep[None, :])
                t_rendered = renderer(t_gs, tgt_c2w, tgt_intr_norm, tgt_ts, (H, W),
                                      prefix_counts=prefix_counts)
                teacher_color = t_rendered["color"].clamp(0, 1).float()

        # Monochrome SLAM-camera target views (multi-camera supervision). The
        # group is absent on windows without SLAM coverage — legitimate no-op; the
        # renderer has no collectives, so a per-rank absent group cannot desync DDP
        # (grads still reach the same param set through the RGB targets).
        mono_rendered = None
        mono_target_img = None
        mono_alpha = None
        mono_batch = batch.get("mono") if cfg.loss.w_mono > 0 else None
        if mono_batch is not None:
            m_img = mono_batch["image"].to(device, non_blocking=True)
            m_c2w = mono_batch["extrinsics_c2w"].to(device).float()
            if align_T is not None:
                m_c2w = torch.matmul(align_T[:, None], m_c2w)
            if s_anchor is not None:
                m_c2w = m_c2w.clone()
                m_c2w[..., :3, 3] /= s_anchor.view(-1, 1, 1)
            mh, mw = m_img.shape[-2:]
            m_intr = normalize_intrinsics(
                mono_batch["intrinsics_px"].to(device).float(), (mh, mw))
            m_ts = mono_batch["timestamps"].to(device).float()
            m_prefix = None
            if cfg.causal:
                m_vis = torch.searchsorted(ts_in.contiguous(), m_ts.contiguous(),
                                           right=True)
                m_prefix = m_vis.clamp(min=cfg.anchor_frames, max=n_in) * g_pf
            m_out = renderer(render_gaussians, m_c2w, m_intr, m_ts, (mh, mw),
                             prefix_counts=m_prefix)
            mono_rendered = m_out["color"]
            mono_alpha = m_out["alpha"]
            mono_target_img = m_img
        # Loss-weight schedule: warm in LPIPS (2k->8k) and occ (5k->8k) so the fresh
        # gaussian head doesn't get a cold perceptual/opacity shock; DECAY depth-distillation
        # 5k->15k then 0 — a constant distill pins the student depth to the blurry 1/4-res
        # teacher; after it releases the render loss carries the geometry signal.
        if cfg.gs_student:
            def _ramp(a, b):
                return min(1.0, max(0.0, (step - a) / max(1, b - a)))
            # Ramp windows are config-driven: the 2k->8k/5k->8k defaults suit FRESH warm-starts
            # (cold perceptual shock); continuations from a CONVERGED ckpt set start/end to 0/1
            # so step time reflects the steady-state regime (LPIPS bounds step time) and the
            # run never trains LPIPS-free.
            criterion.w_lpips = cfg.loss.w_lpips * _ramp(cfg.loss.lpips_ramp_start,
                                                         cfg.loss.lpips_ramp_end)
            # the alex term rides the SAME ramp window as vgg (one perceptual schedule)
            criterion.w_lpips_alex = cfg.loss.w_lpips_alex * _ramp(
                cfg.loss.lpips_ramp_start, cfg.loss.lpips_ramp_end)
            criterion.w_occ = cfg.loss.w_occ * _ramp(cfg.loss.occ_ramp_start,
                                                     cfg.loss.occ_ramp_end)
            # With a TRAINABLE backbone the depth anchor must hold longer (release only after the
            # backbone has adapted), so the decay window is config-driven (default 5k->15k for the
            # frozen path; 10k->30k for train_backbone).
            criterion.w_depth_distill = cfg.loss.w_depth_distill * (
                1.0 - _ramp(cfg.loss.distill_decay_start, cfg.loss.distill_decay_end))
        criterion.w_distort, criterion.w_normal = effective_2dgs_reg_weights(
            cfg.loss, step
        )
        tgt_is_input = tgt.get("is_input")
        if tgt_is_input is not None:
            tgt_is_input = tgt_is_input.to(device)
        tgt_is_future = tgt.get("is_future")
        if tgt_is_future is not None:
            tgt_is_future = tgt_is_future.to(device)

        # Flow gate: per-Gaussian residual-flow speed, sampled at each Gaussian's
        # source pixel in its source INPUT frame (the loader emits the ego-compensated
        # residual per input frame when data.load_flow; px/s at training res).
        flow_speed = flow_speed_valid = None
        if cfg.loss.covt_flow_gate:
            if gs_src is None:
                if first_step:
                    print("[flow_gate] WARNING: loss.covt_flow_gate is set but the batch has "
                          "no 'flow_residual' (set data.load_flow; aria4dgt only, multiscale "
                          "unsupported) — falling back to the legacy predicted-speed gate",
                          flush=True)
            else:
                fr = inp["flow_residual"].to(device, non_blocking=True).float()  # (B, Sin, H, W)
                fv = inp["flow_valid"].to(device, non_blocking=True)             # (B, Sin, H, W)
                B_fr, Sin_fr, H_fr, W_fr = fr.shape
                bidx = torch.arange(B_fr, device=device).view(-1, 1)
                fi0, ri0, ci0 = gs_src[..., 0], gs_src[..., 1], gs_src[..., 2]   # (B, N) each
                # Clamp source indices before sampling, then invalidate out-of-range
                # entries so the flow gate and static BCE cannot use the wrong pixel.
                fi = fi0.clamp(0, Sin_fr - 1)
                ri = ri0.clamp(0, H_fr - 1)
                ci = ci0.clamp(0, W_fr - 1)
                in_bounds = (fi == fi0) & (ri == ri0) & (ci == ci0)
                flow_speed = fr[bidx, fi, ri, ci]
                flow_speed_valid = fv[bidx, fi, ri, ci] & in_bounds

        loss, logs = criterion(rendered, tgt_img, predictions, gaussians, target_is_input=tgt_is_input,
                               target_is_future=tgt_is_future,
                               target_depth=tgt_depth, target_depth_valid=tgt_depth_valid,
                               flow_speed=flow_speed, flow_speed_valid=flow_speed_valid,
                               teacher_color=teacher_color,
                               mono_rendered=mono_rendered, mono_target=mono_target_img,
                               mono_alpha=mono_alpha)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(params, cfg.optim.grad_clip)
        finite = torch.tensor(float(bool(torch.isfinite(loss).all()) and bool(torch.isfinite(grad_norm))), device=device)
        if is_dist():
            dist.all_reduce(finite, op=dist.ReduceOp.MIN)
        if finite.item() < 1.0:
            optimizer.zero_grad(set_to_none=True)
            skip_count += 1
            if is_main:
                print(f"[step {step}] skipped non-finite loss/grad (total skips={skip_count})", flush=True)
        else:
            optimizer.step()
        scheduler.step()
        step += 1

        if is_main and step % cfg.log_every == 0:
            dt = time.time() - t0
            t0 = time.time()
            # Separate backbone vs head grad-norm so early backbone drift/forgetting is observable
            # (post-clip, so it shows the head/backbone balance). grads persist until next zero_grad.
            def _gn(ps):
                gs = [p.grad.detach().norm() for p in ps if p.grad is not None]
                return round(float(torch.norm(torch.stack(gs))), 3) if gs else 0.0
            rec = {"step": step, "lr": scheduler.get_last_lr()[0], "grad_norm": float(grad_norm),
                   "gn_backbone": _gn(backbone_params), "gn_head": _gn(head_params),
                   "imgs_per_s": round(cfg.log_every * cfg.batch_size * world_size / dt, 2),
                   **{k: float(v) for k, v in logs.items()}}
            if causal_ctx is not None:
                rec["k_win"] = causal_ctx["window"]
            if cfg.scene_mem_tokens > 0:
                # write keep-fraction (None on zero-eviction steps). Held near
                # ~(1 - novelty) by the quantile budget; only duplicate drops pull it
                # lower. Watch for ~0 on diverse content = centered space collapsed.
                wf = model.aggregator.scene_mem_write_frac()
                if wf is not None:
                    rec["mem_wf"] = round(wf, 3)
                # read-side vitals: gate magnitude (is the read opening?) and, when the
                # K/V adapters exist, their drift from identity (is alignment learning?)
                g = model.aggregator.scene_mem_gate.detach()
                rec["mem_gate"] = round(float(g.abs().max()), 4)
                ak = model.aggregator.scene_mem_adapt_k
                if ak is not None:
                    hd = ak.shape[-1]
                    eye = torch.eye(hd, device=ak.device)
                    rec["mem_adapt_d"] = round(float((ak.detach() - eye).abs().max()), 4)
            if max(cfg.emit_stride_set) > 1:
                # watch this alongside psnr_recon: recon of a DROPPED frame is a persistence
                # probe by design — expect psnr_recon to dip on k_emit>1 steps and recover
                # as sigma_t grows (the intended gradient).
                rec["k_emit"] = emit_stride
            if cfg.feedback_input:
                rec["n_fb"] = n_fb
            if s_anchor is not None:
                # watch this: the world unit is "median anchor scene depth"; if it sits far
                # from 1, retune gs_scale_min/max + gs_velocity_max accordingly.
                rec["s_anchor"] = round(float(s_anchor.mean()), 4)
                rec["anchor_scale_source"] = anchor_scale_source
            if cfg.renderer == "2dgs":
                rec["w_distort_eff"] = criterion.w_distort
                rec["w_normal_eff"] = criterion.w_normal
            print(f"[step {step}] " + " ".join(f"{k}={v}" for k, v in rec.items()), flush=True)
            with open(log_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            if use_wandb:
                import wandb
                wandb.log(rec, step=step)

        if is_main and step % cfg.viz_every == 0:
            # Cap the dumped views: at 128 targets the full target|render grid is a ~65k-px-tall
            # PNG whose CPU assemble/encode stalls rank0 (and so every rank) for tens of seconds.
            # An evenly-spaced subset still spans recon + novel times across the window.
            n_view = tgt_img.shape[1]
            vidx = torch.linspace(0, n_view - 1, min(8, n_view)).round().long()
            save_viz(os.path.join(cfg.output_dir, "viz", f"step_{step:06d}.png"),
                     tgt_img[0, vidx].detach(), rendered["color"][0, vidx].detach())
            # The mono (SLAM) views get their own grid. This is the pose/time-axis
            # check — a wrong timestamp or extrinsic shows up as wholesale misalignment
            # between the two columns, which the RGB grid cannot reveal.
            if mono_rendered is not None:
                save_viz(os.path.join(cfg.output_dir, "viz", f"step_{step:06d}_mono.png"),
                         mono_target_img[0].detach(), mono_rendered[0].detach())

        if is_main and step % cfg.ckpt_every == 0:
            ckpt = {"step": step,
                    "model": {k: v.detach().cpu() for k, v in model.named_parameters() if v.requires_grad},
                    "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                    "contract": checkpoint_contract(cfg)}
            ckdir = os.path.join(cfg.output_dir, "ckpt")
            _atomic_save(ckpt, os.path.join(ckdir, f"step_{step:06d}.pt"))
            _atomic_save(ckpt, os.path.join(ckdir, "latest.pt"))
            # Retain only the last N step_*.pt (each ~8GB with a trainable backbone) so the
            # disk does not fill over a long run. latest.pt (for resume) is always kept.
            steps_files = sorted(f for f in os.listdir(ckdir)
                                 if f.startswith("step_") and f.endswith(".pt"))
            for old in steps_files[:-cfg.ckpt_keep_last] if cfg.ckpt_keep_last > 0 else []:
                try:
                    os.remove(os.path.join(ckdir, old))
                except OSError:
                    pass

    if is_dist():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
