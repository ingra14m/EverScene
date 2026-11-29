"""CausalFuse trainer (experimental): a learned streaming fuse-and-refine head on top of
a frozen causal emission model. Head: ``memento/models/causalfuse.py``.

Per step, one causal backbone forward over the input window produces every frame's
emissions and fused DPT features; the step then simulates deployment: a hot window of
the last K frames' raw emissions, plus a refine pass (deposit -> attend -> residual
decode) each time a frame ages out of it, matching ``scripts/evaluation/run_streaming.py
--merge causalfuse``. Recurrence is bounded: each sampled render pass is replayed with
its immediate predecessor while the deployment rollout runs under no_grad. Only the
predecessor's feature graph crosses the pass boundary (fields are detached), so the
recurrent feature output receives photometric gradients through a two-pass graph
instead of a full-stream unroll.

Per sampled prefix c the loss renders NEAR targets (visible at c: the online task) and
OLD targets (older than the hot window: the anytime task, effectively map-only because
expired hot content contributes ~zero alpha). A target at tau << t_c backpropagates
directly into the sigma_t / t_c decode of the current pass, so long lifespans are
supervised without unrolling the chain. The render loss is a configurable mix of
MSE / L1 / SSIM and LPIPS (SplatVoxel also weights LPIPS heavily on its refine head).

``causalfuse.arm`` selects the training variant (same code path):
  "frozen": backbone and heads are fully frozen (no grad, no optimizer state); only the
      fuse head trains, so the emission model's outputs stay unchanged.
  "joint": SplatVoxel-style joint training. The head trains alone for
      ``joint_warmup`` steps (a random head must not pollute backbone gradients), then
      the backbone group unfreezes at ``lr * backbone_lr_mult``.

``causalfuse.online_render`` selects how NEAR targets render: "raw" (raw hot emissions
composited over the refined map) or "fused" (``build_online_set``, shared with the
streaming evaluator's ``--online_render fused``).

    torchrun --standalone --nproc_per_node=N -m memento.training.train_causalfuse \
        --config tests/fixtures/training/causal_fusion_head.yaml
"""

import argparse
import gc
import json
import os
import time
from contextlib import nullcontext
from dataclasses import dataclass, field

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from memento.data import build_4d_dataset
from memento.models import VGGTOmega
from memento.models.causalfuse import (
    CausalFuseConfig,
    CausalFuseHead,
    build_online_set,
    checkpoint_frame_clean,
    composite_hot_over_map,
    gather_frame_features,
    merge_state,
)
from memento.models.gaussian import Gaussian4DPredictor, GaussianRenderer4D
from memento.models.gaussian.gaussians import Gaussians4D
from memento.models.streaming import _G_FIELDS
from memento.training.checkpoint_contract import validate_checkpoint_contract
from memento.training.config import load_config
from memento.inference.stream import w2c_from_c2w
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


def parse_skip_exc_patterns(raw: str) -> list[str]:
    """causalfuse.skip_exc_patterns: comma-separated substrings; empty entries drop."""
    return [p.strip() for p in (raw or "").split(",") if p.strip()]


def classify_step_exception(err, oom_skip: bool, patterns: list[str],
                            consecutive_exc: int, max_consecutive: int) -> str:
    """What the step loop does with an exception from forward/backward:
    'skip-oom' | 'skip-exc' | 'raise'.

    Order matters: torch.OutOfMemoryError is a RuntimeError subclass, so OOM is
    tested first. The consecutive cap applies to pattern skips only: OOM skips are
    load-dependent and legitimately recur, while a pattern skip recurring every step on
    one rank indicates a deterministic bug and must crash instead."""
    if not oom_skip:
        return "raise"
    if isinstance(err, torch.OutOfMemoryError):
        return "skip-oom"
    if (isinstance(err, RuntimeError) and patterns
            and consecutive_exc < max_consecutive
            and any(p in str(err) for p in patterns)):
        return "skip-exc"
    return "raise"

from memento.training.train_4d import (
    batch_image_hw,
    compute_anchor_scale,
    normalize_intrinsics,
    validate_multi_aspect_batching,
)


@dataclass
class CausalFuseTrainConfig:
    """Parsed from the yaml's ``causalfuse:`` dict (config.py keeps the schema generic)."""
    arm: str = "frozen"                # "frozen" | "joint" (see the module docstring)
    emission_checkpoint: str = ""      # trained emission-model checkpoint (required)
    joint_warmup: int = 500            # joint arm: head-only steps before the backbone unfreezes
    hot_frames: int = 16               # deployment hot-window size (age-out period)
    n_prefix: int = 2                  # sampled render prefixes (= grad passes) per step
    n_near: int = 2                    # online targets per prefix (visible right at c)
    n_old: int = 2                     # anytime targets per prefix (older than the hot window)
    lambda_lpips: float = 4.0          # single-net perceptual weight (see below)
    lpips_net: str = "vgg"
    # --- render loss: w_mse·MSE + w_l1·L1 + w_ssim·(1-SSIM) + LPIPS. When either
    # lambda_lpips_vgg or lambda_lpips_alex is > 0 they supersede the single-net
    # lambda_lpips/lpips_net pair, combining AlexNet LPIPS (the evaluation metric) with
    # VGG's denser gradients. An L1 1.0 + SSIM 0.4 base matches the emission model's
    # photometric recipe and is less blur-seeking than MSE.
    w_mse: float = 1.0
    w_l1: float = 0.0
    w_ssim: float = 0.0
    lambda_lpips_vgg: float = 0.0
    lambda_lpips_alex: float = 0.0
    # Joint arm with fused online render: also supervise the RAW near render at this
    # weight, so the backbone cannot degrade raw emissions while the fuse head
    # compensates for them.
    w_raw_anchor: float = 0.0
    # Weights-only head warm-start from a prior head checkpoint (to continue under a
    # changed recipe, which resume would reject). Only online_raw_recent may differ from
    # the stored head config; everything shape- or semantics-bearing must match.
    head_warmstart: str = ""
    # NEAR-target render mode. "raw": raw hot emissions composited over the refined map.
    # "fused": NEAR targets render from build_online_set (raw recent k | frustum-fused
    # hot | untouched map rest), the same function the evaluator's
    # --online_render fused uses.
    online_render: str = "raw"
    # Per-step probability of one extra render point that fuses the entire causal
    # prefix in one shot (no map), so full-prefix fused evaluation
    # (stream_online_fullfuse) stays in-distribution.
    p_fullprefix: float = 0.0
    fullprefix_max: int = 48           # cap the fused prefix length (deposit VRAM bound)
    # Recompute each rendered group in backward instead of retaining its activations.
    # The rasterization + fuse graph costs several GiB per rendered view at 512x512, so
    # recipes with many rendered views exceed an 80 GB card. Both render entry points
    # are pure (no RNG, no in-place state), so recomputation is exact. Costs one extra
    # render forward per group.
    render_checkpoint: bool = False
    # Backward each rendered group as soon as its loss exists, instead of summing every
    # group into one graph and backpropagating once, so the peak is one group's graph
    # rather than all of them (render checkpointing alone is not enough with dense
    # emissions). Gradients are identical to the monolithic path:
    # d(sum L_i)/dw == sum dL_i/dw, and the 1/n_rendered normalisation is applied to the
    # accumulated .grad afterwards (n_rendered is only known once sampling is done).
    micro_backward: bool = False
    # Survive an out-of-memory step instead of losing the whole job. Three coupled parts:
    # (1) backward always runs under no_sync, so no implicit collective exists. DDP's
    #     async bucket all-reduces fire during backward, and a rank that OOMs mid-step
    #     has issued fewer of them than its peers, which then block until the NCCL
    #     timeout. A skip is only safe if every per-step collective is explicit and
    #     reached by every rank.
    # (2) grads are averaged by an explicit fixed-order all-reduce over all_params on
    #     every rank, every step, OOM or not (an OOM rank contributes zeros and the step
    #     is discarded at the finite gate anyway).
    # (3) an OOM in forward/backward is caught in the step loop, its traceback (which
    #     holds the step's retained graph and torch's suspended checkpoint generator) is
    #     dropped, and the step reports loss=nan so the finite MIN-gate skips it on all
    #     ranks together.
    # Same math as DDP (average -> clip -> gate -> step); only the floating-point
    # reduction order differs (bucketed vs per-tensor).
    oom_skip: bool = False
    # Extends oom_skip to non-OOM RuntimeErrors: when oom_skip is on and an exception's
    # text contains one of these comma-separated substrings (e.g. a data-dependent
    # "INTERNAL ASSERT FAILED" from a CUDA indexing kernel in backward), the step
    # degrades into the same synchronized skip. Guard rail: skip_exc_max_consecutive
    # matching skips in a row on one rank re-raise the exception, so a deterministic
    # bug still crashes instead of skipping every remaining step. Empty = off.
    skip_exc_patterns: str = ""
    skip_exc_max_consecutive: int = 3
    head: dict = field(default_factory=dict)   # CausalFuseConfig overrides


def parse_cf_config(cfg) -> tuple[CausalFuseTrainConfig, CausalFuseConfig]:
    raw = dict(cfg.causalfuse or {})
    head_over = dict(raw.pop("head", {}))
    cf = CausalFuseTrainConfig(**raw)
    if cf.arm not in ("frozen", "joint"):
        raise ValueError(f"causalfuse.arm must be 'frozen' or 'joint', got {cf.arm!r}")
    if not cf.emission_checkpoint:
        raise ValueError("causalfuse.emission_checkpoint is required (the frozen emission model)")
    if cf.hot_frames < 1 or cf.n_prefix < 1:
        raise ValueError("causalfuse.hot_frames and n_prefix must both be positive")
    if cf.online_render not in ("raw", "fused"):
        raise ValueError(f"causalfuse.online_render must be 'raw' or 'fused', "
                         f"got {cf.online_render!r}")
    if not (0.0 <= cf.p_fullprefix <= 1.0):
        raise ValueError(f"causalfuse.p_fullprefix must be in [0,1], got {cf.p_fullprefix}")
    if cf.p_fullprefix > 0 and cf.online_render != "fused":
        raise ValueError("p_fullprefix > 0 (full-prefix fused renders) requires "
                         "online_render='fused'")
    for name in ("w_mse", "w_l1", "w_ssim", "lambda_lpips", "lambda_lpips_vgg",
                 "lambda_lpips_alex", "w_raw_anchor"):
        if getattr(cf, name) < 0:
            raise ValueError(f"causalfuse.{name} must be non-negative")
    if cf.w_mse + cf.w_l1 + cf.w_ssim <= 0:
        raise ValueError("at least one photometric term (w_mse/w_l1/w_ssim) must be > 0")
    if cf.w_raw_anchor > 0 and (cf.arm != "joint" or cf.online_render != "fused"):
        raise ValueError("w_raw_anchor requires arm='joint' and online_render='fused' "
                         "(with a frozen backbone the raw render is constant)")
    if cf.oom_skip and cf.micro_backward:
        raise ValueError("causalfuse.oom_skip and micro_backward are mutually "
                         "exclusive: micro all-reduces grads BEFORE the finite gate, "
                         "so an OOM rank skipping that all-reduce would desync the "
                         "collective sequence oom_skip exists to protect")
    if parse_skip_exc_patterns(cf.skip_exc_patterns) and not cf.oom_skip:
        raise ValueError("causalfuse.skip_exc_patterns requires oom_skip=true — the "
                         "synchronized-skip machinery (no_sync + explicit collectives) "
                         "is what makes skipping an exception step safe under DDP")
    for pat in parse_skip_exc_patterns(cf.skip_exc_patterns):
        if len(pat) < 6:
            raise ValueError(f"skip_exc_patterns entry {pat!r} is too broad — a short "
                             f"substring would skip-list unrelated real bugs")
    if cf.skip_exc_max_consecutive < 1:
        raise ValueError("skip_exc_max_consecutive must be >= 1")
    head_over.setdefault("ms3_deg", cfg.ms3_deg)
    head_over.setdefault("omega_deg", cfg.omega_deg)
    if cf.online_render == "fused":
        # the fused render needs the grid-aware embed; make the intent explicit in the
        # stored head config rather than relying on a silent default
        head_over.setdefault("grid_channels", 2)
    hcfg = CausalFuseConfig(**head_over)
    if (hcfg.ms3_deg, hcfg.omega_deg) != (cfg.ms3_deg, cfg.omega_deg):
        raise ValueError("causalfuse.head degrees must match the emission contract "
                         f"({cfg.ms3_deg},{cfg.omega_deg})")
    if cf.online_render == "fused" and hcfg.grid_channels != 2:
        raise ValueError("online_render='fused' requires head.grid_channels=2")
    return cf, hcfg


def load_head_warmstart(head: CausalFuseHead, hcfg: CausalFuseConfig, path: str) -> dict:
    """Weights-only head init from a prior head checkpoint (resume would reject a
    changed recipe config). Everything shape- or semantics-bearing must match; only the
    serving geometry (online_raw_recent) may differ. Returns {step, arm, deltas} for
    the startup log."""
    ckh = torch.load(path, map_location="cpu")
    if "causalfuse" not in ckh or "head" not in ckh:
        raise ValueError(f"{path}: not a CausalFuse head checkpoint")
    prev = CausalFuseConfig(**ckh["causalfuse"])
    allowed_diff = {"online_raw_recent"}
    diffs = {k for k in vars(hcfg) if getattr(prev, k) != getattr(hcfg, k)}
    if diffs - allowed_diff:
        raise ValueError(
            f"head_warmstart config mismatch beyond {sorted(allowed_diff)}: "
            f"{sorted(diffs - allowed_diff)} — a changed field there needs a fresh "
            f"head, not a warm-start")
    head.load_state_dict(ckh["head"])
    return {"step": ckh.get("step"), "arm": ckh.get("arm"),
            "deltas": {k: (getattr(prev, k), getattr(hcfg, k)) for k in sorted(diffs)}}


class CausalFuseTrainStep(nn.Module):
    """The whole per-step computation as ONE forward (backbone -> emissions -> streaming
    simulation -> renders -> loss), so DDP sees a single forward/backward regardless of
    how many internal refine passes run, so the reducer never desyncs on pass counts
    (prefix sampling is additionally step-seeded and shared across ranks)."""

    def __init__(self, model: VGGTOmega, head: CausalFuseHead,
                 predictor: Gaussian4DPredictor, renderer: GaussianRenderer4D,
                 cfg, cf: CausalFuseTrainConfig) -> None:
        super().__init__()
        self.model = model
        self.head = head
        self.predictor = predictor
        self.renderer = renderer
        self.cfg = cfg
        self.cf = cf
        # perceptual nets: the vgg/alex split supersedes the single-net pair
        if cf.lambda_lpips_vgg > 0 or cf.lambda_lpips_alex > 0:
            weights = {name: w for name, w in (("vgg", cf.lambda_lpips_vgg),
                                               ("alex", cf.lambda_lpips_alex)) if w > 0}
        elif cf.lambda_lpips > 0:
            weights = {cf.lpips_net: cf.lambda_lpips}
        else:
            weights = {}
        import lpips as lpips_lib
        nets = {}
        for name in weights:
            net = lpips_lib.LPIPS(net=name, verbose=False)
            for p in net.parameters():
                p.requires_grad_(False)
            nets[name] = net.eval()
        self.lpips_weights = weights
        self.lpips_nets = nn.ModuleDict(nets)
        self._ssim_window = None

    def _photometric(self, rendered: torch.Tensor, gt: torch.Tensor):
        """The configurable render loss: w_mse·MSE + w_l1·L1 + w_ssim·(1−SSIM) +
        Σ_net λ_net·LPIPS_net. Returns (scalar loss, {term: float} for logging)."""
        cf = self.cf
        loss = rendered.new_zeros(())
        parts: dict[str, float] = {}
        if cf.w_mse > 0:
            v = torch.nn.functional.mse_loss(rendered, gt)
            loss = loss + cf.w_mse * v
            parts["mse"] = float(v.detach())
        if cf.w_l1 > 0:
            v = (rendered - gt).abs().mean()
            loss = loss + cf.w_l1 * v
            parts["l1"] = float(v.detach())
        if cf.w_ssim > 0:
            from memento.training.losses import _gaussian_window, ssim
            if self._ssim_window is None or self._ssim_window.device != rendered.device:
                self._ssim_window = _gaussian_window(11, 1.5).to(rendered.device)
            v = 1.0 - ssim(rendered, gt, self._ssim_window)
            loss = loss + cf.w_ssim * v
            parts["ssim"] = float(v.detach())
        for name, w in self.lpips_weights.items():
            v = self.lpips_nets[name](rendered * 2 - 1, gt * 2 - 1).mean()
            loss = loss + w * v
            parts[f"lpips_{name}"] = float(v.detach())
        return loss, parts

    # ---- streaming-simulation pieces -------------------------------------------------

    @staticmethod
    def _pass_schedule(n_anchor: int, hot: int, num_inputs: int) -> list[tuple[str, int]]:
        """Refine passes in ingest order: the anchor seed pass, then one age-out pass per
        ingest j once the hot window overflows (frame j-hot ages out; anchor frames never
        enter the hot buffer — they seed the map directly, matching the evaluator)."""
        passes = [("anchor", n_anchor - 1)]
        for j in range(n_anchor + hot, num_inputs):
            passes.append(("age", j))
        return passes

    @staticmethod
    def _render_segments(render_passes: set[int]) -> list[tuple[int, ...]]:
        """Independent replay segments, each ending at one supervised pass."""
        return [((p,) if p == 0 else (p - 1, p)) for p in sorted(render_passes)]

    def _frame_fields(self, gaussians: Gaussians4D, f0: int, f1: int, g_pf: int) -> dict:
        return {f: getattr(gaussians, f)[0, f0 * g_pf:f1 * g_pf].float() for f in _G_FIELDS}

    def _run_pass(self, pass_spec, gaussians, feats_fn, state, g_pf, ts_in, c2w_in,
                  n_anchor, hot, grad: bool):
        """One deposit->attend->refine pass; returns the new (fields, feat) state."""
        kind, j = pass_spec
        if kind == "anchor":
            f0, f1 = 0, n_anchor
            t_ref = float(ts_in[0, n_anchor - 1])
            cam = c2w_in[0, n_anchor - 1, :3, 3]
        else:                       # ingest j ages out frame j - hot
            f0, f1 = j - hot, j - hot + 1
            t_ref = float(ts_in[0, f0])
            cam = c2w_in[0, f0, :3, 3]
        new_fields = self._frame_fields(gaussians, f0, f1, g_pf)
        new_feat = feats_fn(f0, f1)
        ctx = nullcontext() if grad else torch.no_grad()
        with ctx:
            # Same fuse-only checkpointing as the online render: this pass's attend +
            # per-voxel decode is the other large part of the retained graph.
            refined, feat_out, consumed, stats = self._ckpt(
                self.head.fuse, new_fields, new_feat, state[0], state[1],
                t_ref=t_ref, cam_pos=cam)
            # merge_state returns (fields, feat, n_dropped_floor); the third value is the
            # opacity-floor drop count.
            fields, feat, n_dropped = merge_state(state[0], state[1], refined, feat_out,
                                                  consumed, opacity_floor=1e-3)
        stats = dict(stats)
        stats["n_dropped_floor"] = n_dropped
        return (fields, feat), stats

    def _ckpt(self, fn, *args, **kwargs):
        """Recompute ``fn`` in backward instead of retaining its activations, when
        ``causalfuse.render_checkpoint`` is on and we are building a graph.

        Scope: the fuse and the rasterizer must be checkpointed separately, never as one
        region. The fuse's CIC deposit uses atomics, so recomputation moves float
        last-bits, the splat radii move with them, and gsplat's tile-intersection list can
        change length. Non-reentrant checkpointing matches saved tensors to backward nodes
        by position, so that shape drift would hand the rasterizer's backward a mis-sized
        index tensor.

        With two regions the problem disappears: the fuse's output is a saved tensor, so
        the rasterizer region recomputes from bit-identical inputs and its intersection
        list is reproducible. The fuse region is safe on its own because its voxel count
        comes from integer cell hashing of exact input copies.

        Nesting: the fuse region is not a leaf. head.fuse checkpoints its per-voxel decode
        inside this one, so an OOM in the decode leaves two suspended generators. Both
        levels go through causalfuse.checkpoint_frame_clean, which finalises each region's
        generator at its own frame; otherwise the unwind would depend on gc collection
        order, and an outer-first finalisation would pop the inner region's hook entry.
        """
        # getattr: the CPU tests build this object via object.__new__ (no full config)
        cf = getattr(self, "cf", None)
        if not (cf is not None and cf.render_checkpoint and torch.is_grad_enabled()):
            return fn(*args, **kwargs)
        # ONE implementation, shared with the nested region inside head.fuse
        # (causalfuse.checkpoint_frame_clean) — every nesting level must clean its own
        # frame or the two suspended generators unwind in gc order, not LIFO.
        return checkpoint_frame_clean(fn, *args, **kwargs)

    def _raster(self, fields, c2w, intr, ts, hw):
        """Rasterize one already-built Gaussian field dict. Separated from the fuse so it
        can be checkpointed independently — see `_ckpt`. Returns (color, alpha)."""
        gs = Gaussians4D(**{f: fields[f][None] for f in _G_FIELDS})
        out = self.renderer(gs, c2w, intr, ts, hw)
        return out["color"][0].clamp(0, 1), out["alpha"][0][:, 0]

    def _render_targets(self, state, gaussians, g_pf, c, idxs, tgt_c2w, tgt_intr,
                        tgt_ts, hw, n_anchor, hot):
        """Deployment-faithful composite: hot = frames [max(anchor, c-hot), c) raw
        emissions in front, refined map behind. Old targets see ~zero hot alpha (their
        sigma_t has expired), so this is map-only there without a special case."""
        idx = torch.as_tensor(idxs, dtype=torch.long, device=tgt_ts.device)
        c2w = tgt_c2w[:, idx]
        intr = tgt_intr[:, idx]
        ts = tgt_ts[:, idx]
        map_img = None
        if state[0] is not None and state[0]["means"].shape[0] > 0:
            map_img, _ = self._ckpt(self._raster, state[0], c2w, intr, ts, hw)
        h0 = max(n_anchor, c - hot)
        if h0 < c:
            hot_fields = self._frame_fields(gaussians, h0, c, g_pf)
            hot_img, hot_alpha = self._ckpt(self._raster, hot_fields, c2w, intr, ts, hw)
            if map_img is None:
                return hot_img
            return composite_hot_over_map(hot_img, hot_alpha, map_img)
        if map_img is None:                       # nothing at all — white background
            height, width = hw
            return torch.ones(len(idxs), 3, height, width, device=tgt_ts.device)
        return map_img

    def _render_fused(self, frames, map_state, ref_frame, idxs, c2w_in, intr_in, ts_in,
                      tgt_c2w, tgt_intr, tgt_ts, hw):
        """Fused online render: trainer side of the shared build_online_set contract.
        frames: (fields, feat) list oldest->newest; map_state: (fields, feat) or
        (None, None); ref_frame: input index whose camera/time anchor the frustum."""
        render, ostats = self._ckpt(
            build_online_set,
            self.head, frames, map_state[0], map_state[1],
            camera_w2c=w2c_from_c2w(c2w_in[0, ref_frame]),
            camera_K=intr_in[0, ref_frame], hw=hw,
            t_ref=float(ts_in[0, ref_frame]),
            cam_pos=c2w_in[0, ref_frame, :3, 3])
        idx = torch.as_tensor(idxs, dtype=torch.long, device=tgt_ts.device)
        if render is None:
            height, width = hw
            return torch.ones(len(idxs), 3, height, width,
                              device=tgt_ts.device), ostats
        color, _ = self._ckpt(self._raster, render, tgt_c2w[:, idx], tgt_intr[:, idx],
                              tgt_ts[:, idx], hw)
        return color, ostats

    def _hot_frames(self, gaussians, feats_fn, g_pf, f0: int, f1: int) -> list:
        return [(self._frame_fields(gaussians, f, f + 1, g_pf), feats_fn(f, f + 1))
                for f in range(f0, f1)]

    # ---- the step ---------------------------------------------------------------------

    def forward(self, images, c2w_in, intr_in, ts_in, tgt_img, tgt_c2w, tgt_intr_norm,
                tgt_ts, step: int):
        cfg, cf = self.cfg, self.cf
        n_anchor = cfg.anchor_frames
        num_inputs = images.shape[1]
        H, W = images.shape[-2:]
        hot = cf.hot_frames
        joint = cf.arm == "joint" and step >= cf.joint_warmup

        # anchor-scale world (teacher source; stop-grad) + scaled cameras
        with torch.no_grad():
            s_anchor = compute_anchor_scale(self.model, images, n_anchor, source="teacher")
        c2w_s = c2w_in.clone()
        c2w_s[..., :3, 3] /= s_anchor.view(-1, 1, 1)
        tgt_c2w_s = tgt_c2w.clone()
        tgt_c2w_s[..., :3, 3] /= s_anchor.view(-1, 1, 1)

        # ONE causal backbone forward for the whole window (deployment window size).
        causal_ctx = {"n_anchor": n_anchor, "window": cfg.causal_window_max,
                      "keep_specials": cfg.causal_keep_specials}
        bb_ctx = nullcontext() if joint else torch.no_grad()
        with bb_ctx:
            predictions = self.model(images, causal_ctx=causal_ctx, skip_teacher=True,
                                     return_gs_fused=True)
            gaussians, gs_src = self.predictor(
                predictions, c2w_s, intr_in, ts_in, (H, W), depth_scale=1.0,
                return_source_ids=True)
        fused = predictions["gs_fused"]                       # (1, S, 256, H/4, W/4)
        g_pf = gaussians.means.shape[1] // num_inputs

        def feats_fn(f0: int, f1: int) -> torch.Tensor:
            return torch.cat([
                gather_frame_features(fused[0, f],
                                      gs_src[0, f * g_pf:(f + 1) * g_pf, 1:], (H, W))
                for f in range(f0, f1)])

        # Rank-shared prefix sampling (control flow must not desync collectives).
        # At least one prefix must follow an age-out pass: pass 0 has no predecessor,
        # so an anchor-only draw cannot train the recurrent feature output.
        g_sync = torch.Generator()
        g_sync.manual_seed(int(cfg.seed) + int(step))
        passes = self._pass_schedule(n_anchor, hot, num_inputs)
        if len(passes) < 2:
            raise ValueError("CausalFuse recurrent training needs num_input > "
                             "anchor_frames + hot_frames")
        # a render prefix c is served by the latest pass at ingest <= c-1
        c_lo, c_hi = n_anchor, num_inputs

        def pass_for(c: int) -> int:
            best = 0
            for pi, (kind, j) in enumerate(passes):
                if kind == "age" and j <= c - 1:
                    best = pi
            return best

        draws = [int(torch.randint(c_lo, c_hi + 1, (1,), generator=g_sync).item())
                 for _ in range(cf.n_prefix)]
        if all(pass_for(c) == 0 for c in draws):
            draws[-1] = passes[1][1] + 1
        cs = sorted(set(draws))

        grad_passes: dict[int, list[int]] = {}
        for c in cs:
            grad_passes.setdefault(pass_for(c), []).append(c)
        render_passes = set(grad_passes)
        replay_segments = {segment[-1]: segment
                           for segment in self._render_segments(render_passes)}

        # target pools per prefix, from the training-side searchsorted schedule
        visible = torch.searchsorted(ts_in[0].contiguous(), tgt_ts[0].contiguous(),
                                     right=True).clamp(min=n_anchor, max=num_inputs)

        empty_state = (None, None)
        # Value-only deployment rollout. ``state_before_prev`` and ``state_prev`` are
        # the detached states after passes p-2 and p-1 when processing pass p.
        state_before_prev = empty_state
        state_prev = empty_state
        loss_total = images.new_zeros(())
        part_sums: dict[str, float] = {}
        n_rendered = 0
        pass_stats: list[dict] = []
        online_stats: list[dict] = []
        viz_pair = None
        last_needed = max(grad_passes.keys())

        micro = cf.micro_backward and torch.is_grad_enabled()

        def _accumulate(rendered, gt, n, tag=None, weight=1.0):
            nonlocal loss_total
            # The photometric term is the third large retained block, alongside the fuse
            # and the rasterizer: dual LPIPS (vgg + alex) over 512x512 views keeps two
            # full CNN activation stacks per rendered group. It is pure and deterministic,
            # so recomputing it is free of the gsplat reproducibility problem.
            l_pt, parts = self._ckpt(self._photometric, rendered, gt)
            term = weight * l_pt * n
            if micro:
                # free this group's graph now; main() divides .grad by n_rendered and
                # performs the one gradient all-reduce itself (the wrapper runs under
                # no_sync, so DDP's reducer is not involved).
                term.backward()
                loss_total = loss_total + term.detach()
            else:
                loss_total = loss_total + term
            for k, v in parts.items():
                key = f"{tag}_{k}" if tag else k
                part_sums[key] = part_sums.get(key, 0.0) + v * n
        for pi, spec in enumerate(passes):
            if pi > last_needed:      # nothing renders after the last grad pass
                break
            state_value, _ = self._run_pass(
                spec, gaussians, feats_fn, state_prev, g_pf,
                ts_in, c2w_s, n_anchor, hot, grad=False)
            if pi in render_passes:
                segment = replay_segments[pi]
                if len(segment) == 1:
                    state, stats = self._run_pass(
                        spec, gaussians, feats_fn, empty_state, g_pf,
                        ts_in, c2w_s, n_anchor, hot, grad=True)
                else:
                    prev_state, _ = self._run_pass(
                        passes[pi - 1], gaussians, feats_fn, state_before_prev, g_pf,
                        ts_in, c2w_s, n_anchor, hot, grad=True)
                    # Preserve only the recurrent-feature graph across the boundary.
                    # Field persistence already receives direct supervision at the
                    # current pass; detaching fields keeps this replay exactly 2 deep.
                    prev_state = ({f: t.detach() for f, t in prev_state[0].items()},
                                  prev_state[1])
                    state, stats = self._run_pass(
                        spec, gaussians, feats_fn, prev_state, g_pf,
                        ts_in, c2w_s, n_anchor, hot, grad=True)
                pass_stats.append(stats)
                for c in grad_passes[pi]:
                    near_pool = ((visible <= c) & (visible > max(n_anchor, c - 4))
                                 ).nonzero().flatten()
                    old_pool = (visible <= max(n_anchor, c - hot)).nonzero().flatten()
                    near_picks: list[int] = []
                    old_picks: list[int] = []
                    for pool, n_want, out in ((near_pool, cf.n_near, near_picks),
                                              (old_pool, cf.n_old, old_picks)):
                        if pool.numel() and n_want:
                            sel = torch.randperm(pool.numel(), generator=g_sync)[:n_want]
                            out.extend(pool[sel].tolist())
                    # Fused online mode: NEAR targets render through the shared
                    # build_online_set construction (as the evaluator's
                    # --online_render fused); OLD targets keep the map path, since
                    # deployment serves them from the anytime pass, not the online set.
                    groups: list[tuple[list[int], bool]] = (
                        [(near_picks, True), (old_picks, False)]
                        if cf.online_render == "fused"
                        else [(near_picks + old_picks, False)])
                    for picks, fused_render in groups:
                        if not picks:
                            continue
                        if fused_render:
                            h0 = max(n_anchor, c - hot)
                            rendered, ostats = self._render_fused(
                                self._hot_frames(gaussians, feats_fn, g_pf, h0, c),
                                state, c - 1, picks, c2w_s, intr_in, ts_in,
                                tgt_c2w_s, tgt_intr_norm, tgt_ts, (H, W))
                            online_stats.append(ostats)
                        else:
                            rendered = self._render_targets(
                                state, gaussians, g_pf, c, picks, tgt_c2w_s,
                                tgt_intr_norm, tgt_ts, (H, W), n_anchor, hot)
                        gt = tgt_img[0, torch.as_tensor(picks, device=images.device)]
                        _accumulate(rendered, gt, len(picks))
                        if fused_render and cf.w_raw_anchor > 0:
                            # The RAW near render stays supervised so the joint backbone
                            # cannot degrade while the fuse head compensates.
                            raw_rendered = self._render_targets(
                                state, gaussians, g_pf, c, picks, tgt_c2w_s,
                                tgt_intr_norm, tgt_ts, (H, W), n_anchor, hot)
                            _accumulate(raw_rendered, gt, len(picks),
                                        tag="raw_anchor", weight=cf.w_raw_anchor)
                        n_rendered += len(picks)
                        if viz_pair is None:
                            viz_pair = (gt.detach(), rendered.detach())
            state_before_prev, state_prev = state_prev, state_value

        # ---- full-prefix point: one-shot fuse of an entire causal prefix (no map), so
        # full-prefix fused evaluation (stream_online_fullfuse) is in-distribution.
        # Independent of the rollout state; it adds no collectives (one wrapper forward
        # per rank regardless).
        n_fullfuse = 0
        if (cf.online_render == "fused" and cf.p_fullprefix > 0
                and float(torch.rand(1, generator=g_sync).item()) < cf.p_fullprefix):
            k_raw = self.head.cfg.online_raw_recent
            c_lo_f = n_anchor + k_raw + 1
            c_hi_f = min(num_inputs, max(cf.fullprefix_max, c_lo_f))
            c_full = int(torch.randint(c_lo_f, c_hi_f + 1, (1,),
                                       generator=g_sync).item())
            pool = ((visible <= c_full) & (visible > c_full - 4)).nonzero().flatten()
            n_want = cf.n_near + cf.n_old
            if pool.numel() and n_want:
                sel = torch.randperm(pool.numel(), generator=g_sync)[:n_want]
                picks = pool[sel].tolist()
                rendered, ostats = self._render_fused(
                    self._hot_frames(gaussians, feats_fn, g_pf, 0, c_full),
                    (None, None), c_full - 1, picks, c2w_s, intr_in, ts_in,
                    tgt_c2w_s, tgt_intr_norm, tgt_ts, (H, W))
                online_stats.append(ostats)
                gt = tgt_img[0, torch.as_tensor(picks, device=images.device)]
                _accumulate(rendered, gt, len(picks))
                n_rendered += len(picks)
                n_fullfuse = len(picks)

        if n_rendered == 0:
            # Degenerate sampling: return a zero loss that still TOUCHES the head params
            # so the DDP reducer's backward hooks fire on every rank (a graph-free zero
            # scalar would leave the allreduce waiting).
            zero = sum(p.sum() for p in self.head.parameters()) * 0.0
            return (zero.detach() if micro else zero), {"n_rendered": 0}, None
        loss = loss_total / n_rendered
        logs = {
            **{k: round(v / n_rendered, 5) for k, v in part_sums.items()},
            "n_rendered": n_rendered,
            "n_map": (0 if state_prev[0] is None
                      else int(state_prev[0]["means"].shape[0])),
            "n_active_mean": (sum(s["n_active"] for s in pass_stats)
                              / max(1, len(pass_stats))),
            "n_tokens_mean": (sum(s["n_tokens"] for s in pass_stats)
                              / max(1, len(pass_stats))),
            "cs": ",".join(str(c) for c in cs),
            "s_anchor": round(float(s_anchor.mean()), 4),
            "joint_active": int(joint),
            "online_render": cf.online_render,
        }
        if online_stats:
            logs["online_active_mean"] = (sum(s["n_active"] for s in online_stats)
                                          / len(online_stats))
            logs["online_unfused_mean"] = (sum(s["n_unfused"] for s in online_stats)
                                           / len(online_stats))
            logs["n_fullfuse"] = n_fullfuse
        return loss, logs, viz_pair


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    cf, hcfg = parse_cf_config(cfg)
    validate_multi_aspect_batching(cfg.data, cfg.batch_size)
    if cfg.batch_size != 1:
        raise ValueError("train_causalfuse requires batch_size=1 (streaming simulation)")
    if not cfg.causal or not cfg.anchor_scale or not cfg.gs_student:
        raise ValueError("train_causalfuse requires causal=True, anchor_scale=True, "
                         "gs_student=True (the emission model's recipe)")

    rank, world_size, local_rank = setup_distributed()
    device = torch.device("cuda", local_rank)
    is_main = rank == 0
    torch.manual_seed(cfg.seed + rank)
    if is_main:
        os.makedirs(os.path.join(cfg.output_dir, "viz"), exist_ok=True)
        os.makedirs(os.path.join(cfg.output_dir, "ckpt"), exist_ok=True)

    joint = cf.arm == "joint"
    model = VGGTOmega(enable_gaussian=True, dynamic_4d=True,
                      ms3_deg=cfg.ms3_deg, omega_deg=cfg.omega_deg,
                      gs_student=True, train_backbone=joint,
                      agg_use_checkpoint=cfg.agg_use_checkpoint,
                      static_bit=cfg.static_bit)
    if cfg.base_checkpoint:
        load_base_checkpoint(model, cfg.base_checkpoint)
    # Both arms need the base aggregator as the stationary anchor-scale source. The
    # frozen arm's live aggregator is overwritten by the emission checkpoint below and is
    # therefore not the base teacher the checkpoint contract expects, so snapshot it
    # before loading; the joint arm also needs it once the live backbone starts
    # updating after joint_warmup.
    model.build_frozen_teacher()
    hc = torch.load(cf.emission_checkpoint, map_location="cpu")
    validate_checkpoint_contract(
        hc, renderer=cfg.renderer,
        anchor_scale_source="student" if cfg.self_scale else "teacher",
        label=cf.emission_checkpoint)
    emission_step = int(hc.get("step", -1))
    missing, unexpected = model.load_state_dict(hc["model"], strict=False)
    if is_main:
        print(f"[causalfuse] emission ckpt {cf.emission_checkpoint} step {emission_step} "
              f"loaded ({len(unexpected)} unexpected keys)", flush=True)
    del hc
    gc.collect()
    if joint:
        freeze_backbone(model, train_backbone=True)
    else:
        for p in model.parameters():
            p.requires_grad_(False)
    model = model.to(device)
    model.train(joint)                       # frozen arm: pure feature extractor

    head = CausalFuseHead(hcfg).to(device)
    if cf.head_warmstart:
        info = load_head_warmstart(head, hcfg, cf.head_warmstart)
        if is_main:
            print(f"[causalfuse] head warm-start {cf.head_warmstart} step={info['step']} "
                  f"arm={info['arm']} deltas={info['deltas']}", flush=True)
        gc.collect()
    predictor = Gaussian4DPredictor(
        gaussian_stride=cfg.gaussian_stride,
        magic_num=cfg.magic_num if cfg.use_magic_predictor else 0,
        magic_patch=cfg.magic_patch, magic_coverage=cfg.magic_coverage,
        ms3_deg=cfg.ms3_deg, omega_deg=cfg.omega_deg,
        scale_min=cfg.gs_scale_min, scale_max=cfg.gs_scale_max,
        velocity_max=cfg.gs_velocity_max, duration_max=cfg.gs_duration_max,
        duration_log_space=cfg.gs_duration_log, duration_floor=cfg.gs_duration_floor,
        static_bit=cfg.static_bit).to(device)
    renderer = GaussianRenderer4D(background_color=cfg.background_color,
                                  renderer=cfg.renderer).to(device)

    train_step = CausalFuseTrainStep(model, head, predictor, renderer, cfg, cf).to(device)
    if is_main:
        n_head = sum(p.numel() for p in head.parameters())
        n_bb = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"[causalfuse] arm={cf.arm} head={n_head / 1e6:.2f}M trainable-backbone="
              f"{n_bb / 1e6:.2f}M fine_cell={hcfg.fine_cell} d={hcfg.d_model}x"
              f"{hcfg.n_layers}L tokens<={hcfg.max_tokens} "
              f"online_render={cf.online_render} grid_channels={hcfg.grid_channels} "
              f"k_raw={hcfg.online_raw_recent} p_fullprefix={cf.p_fullprefix}",
              flush=True)

    # Conditional per-rank paths exist by construction (a grad pass may see an empty
    # map -> the map-source branch is unused on that rank) -> find_unused=True.
    ddp = (DDP(train_step, device_ids=[local_rank], find_unused_parameters=True)
           if is_dist() else train_step)

    head_params = [p for p in head.parameters() if p.requires_grad]
    bb_params = [p for p in model.parameters() if p.requires_grad]
    param_groups = [{"params": head_params, "lr": cfg.optim.lr}]
    if bb_params:
        param_groups.append({"params": bb_params,
                             "lr": cfg.optim.lr * cfg.optim.backbone_lr_mult})
    optimizer = torch.optim.AdamW(param_groups, lr=cfg.optim.lr,
                                  weight_decay=cfg.optim.weight_decay,
                                  betas=(cfg.optim.beta1, cfg.optim.beta2))
    scheduler = build_scheduler(optimizer, cfg.optim)
    all_params = head_params + bb_params

    step = 0
    ck, ck_path = _load_resume_ckpt(cfg.output_dir, cfg.resume)
    if ck is not None:
        if ck.get("causalfuse") != hcfg.__dict__:
            raise RuntimeError(f"resume ckpt head config mismatch: {ck_path}")
        head.load_state_dict(ck["head"])
        if ck.get("model"):
            model.load_state_dict(ck["model"], strict=False)
        optimizer.load_state_dict(ck["optimizer"])
        for st in optimizer.state.values():
            for k, v in st.items():
                if torch.is_tensor(v):
                    st[k] = v.to(device)
        scheduler.load_state_dict(ck["scheduler"])
        step = int(ck["step"])
        if is_main:
            print(f"[causalfuse] resume {ck_path} -> step {step}", flush=True)
    if is_dist():                             # the resume step must agree across ranks
        smin = torch.tensor([float(step)], device=device)
        smax = smin.clone()
        dist.all_reduce(smin, op=dist.ReduceOp.MIN)
        dist.all_reduce(smax, op=dist.ReduceOp.MAX)
        if int(smin.item()) != int(smax.item()):
            raise RuntimeError(f"resume-step mismatch across ranks "
                               f"(min={int(smin.item())} max={int(smax.item())})")

    dataset = build_4d_dataset(cfg.data)
    loader = DataLoader(dataset, batch_size=cfg.batch_size, num_workers=cfg.num_workers,
                        pin_memory=True, drop_last=True,
                        persistent_workers=cfg.num_workers > 0)
    log_path = os.path.join(cfg.output_dir, "train_log.jsonl")

    skip_count = 0
    oom_count = 0
    exc_count = 0
    consecutive_exc = 0                    # per-rank run of pattern-matched skips
    skip_exc_list = parse_skip_exc_patterns(cf.skip_exc_patterns)
    t0 = time.time()
    data_iter = iter(loader)
    while step < cfg.optim.max_steps:
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            batch = next(data_iter)
        inp, tgt = batch["input"], batch["target"]
        H, W = batch_image_hw(inp, tgt)
        images = inp["image"].to(device, non_blocking=True)
        c2w_in = inp["extrinsics_c2w"].to(device).float()
        intr_in = inp["intrinsics_px"].to(device).float()
        ts_in = inp["timestamps"].to(device).float()
        tgt_img = tgt["image"].to(device, non_blocking=True)
        tgt_c2w = tgt["extrinsics_c2w"].to(device).float()
        tgt_intr_norm = normalize_intrinsics(tgt["intrinsics_px"].to(device).float(),
                                             (H, W))
        tgt_ts = tgt["timestamps"].to(device).float()

        # micro_backward: the wrapper backpropagates each rendered group itself, so the
        # grads must be cleared BEFORE the forward, DDP's reducer must stay out of the
        # way (no_sync), and the single all-reduce happens here afterwards.
        micro = cf.micro_backward
        # oom_skip: the backward also runs under no_sync. DDP's async bucket
        # all-reduces fire during backward, so a rank that OOMs mid-step would have
        # issued fewer collectives than its peers, which then hang until the NCCL
        # timeout. With the reducer out of the way, every per-step collective is
        # explicit and reached by every rank in the same order: [grad all-reduce ...,
        # finite all-reduce]. An OOM anywhere in forward/backward degrades into
        # loss=nan + zero grads on that rank, and the finite MIN-gate turns the step
        # into a synchronized skip.
        manual_sync = micro or cf.oom_skip
        if micro:
            optimizer.zero_grad(set_to_none=True)
        oom = False
        exc_skip = False
        try:
            with (ddp.no_sync() if manual_sync and is_dist() else nullcontext()):
                loss, logs, viz_pair = ddp(images, c2w_in, intr_in, ts_in, tgt_img,
                                           tgt_c2w, tgt_intr_norm, tgt_ts, step)
            if not micro:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
            consecutive_exc = 0            # a clean step ends any pattern-skip run
        except RuntimeError as err:        # torch.OutOfMemoryError is a subclass
            verdict = classify_step_exception(err, cf.oom_skip, skip_exc_list,
                                              consecutive_exc,
                                              cf.skip_exc_max_consecutive)
            if verdict == "raise":
                raise
            first_line = str(err).splitlines()[0][:160] if str(err) else type(err).__name__
            # The traceback holds the step's whole retained graph (its forward
            # frames) and any suspended checkpoint generator: drop it first, then
            # reclaim memory, then hand the step to the finite gate as nan.
            err.__traceback__ = None
            del err
            oom = verdict == "skip-oom"
            exc_skip = verdict == "skip-exc"
            consecutive_exc = consecutive_exc + 1 if exc_skip else consecutive_exc
            optimizer.zero_grad(set_to_none=True)
            gc.collect()
            torch.cuda.empty_cache()
            loss = torch.full((), float("nan"), device=device)
            logs = {"n_rendered": 0, ("oom" if oom else "exc"): 1}
            viz_pair = None
            if oom:
                print(f"[step {step}] rank {rank} OOM -> requesting synchronized skip",
                      flush=True)
            else:
                print(f"[step {step}] rank {rank} skip-listed exception -> requesting "
                      f"synchronized skip ({consecutive_exc}/"
                      f"{cf.skip_exc_max_consecutive} consecutive): {first_line}",
                      flush=True)

        if micro:
            n_rendered = max(1, int(logs.get("n_rendered", 0)))
            world = dist.get_world_size() if is_dist() else 1
            for p in all_params:
                if p.grad is None:
                    # every rank must contribute the same tensor set to the all-reduce
                    p.grad = torch.zeros_like(p)
                p.grad.div_(n_rendered)
                if is_dist():
                    dist.all_reduce(p.grad)
                    p.grad.div_(world)
        elif cf.oom_skip and is_dist():
            # Explicit replacement for the bypassed DDP reducer, ungated on purpose:
            # every rank walks the same fixed-order param list every step, OOM or
            # not (an OOM rank contributes zeros; the averaged grads are then thrown
            # away at the finite gate). Averaging before clipping keeps DDP's
            # average -> clip -> gate -> step math.
            world = dist.get_world_size()
            for p in all_params:
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
                dist.all_reduce(p.grad)
                p.grad.div_(world)
        grad_norm = torch.nn.utils.clip_grad_norm_(all_params, cfg.optim.grad_clip)
        finite = torch.tensor(float(bool(torch.isfinite(loss).all())
                                    and bool(torch.isfinite(grad_norm))), device=device)
        if is_dist():
            dist.all_reduce(finite, op=dist.ReduceOp.MIN)
        if cf.oom_skip:
            # Rank-agreed OOM/exception accounting, so rank 0's jsonl `oom_skips` /
            # `exc_skips` count skips across the whole job. Fixed-position
            # collective: every rank reaches it every step in this mode.
            flags = torch.tensor([float(oom), float(exc_skip)], device=device)
            if is_dist():
                dist.all_reduce(flags, op=dist.ReduceOp.MAX)
            oom_count += int(flags[0].item() > 0)
            exc_count += int(flags[1].item() > 0)
        if finite.item() < 1.0:
            optimizer.zero_grad(set_to_none=True)
            skip_count += 1
            if is_main:
                print(f"[step {step}] skipped non-finite loss/grad "
                      f"(total skips={skip_count})", flush=True)
        else:
            # Joint-arm warmup: the backbone group's lr is forced to 0 until joint_warmup
            # (grads exist but no update; AdamW applies decay*lr = 0 too).
            if joint and step < cf.joint_warmup and len(optimizer.param_groups) > 1:
                optimizer.param_groups[1]["lr"] = 0.0
            optimizer.step()
        scheduler.step()
        step += 1

        if is_main and step % cfg.log_every == 0:
            dt = time.time() - t0
            t0 = time.time()
            rec = {"step": step, "loss": float(loss.detach()),
                   "lr": scheduler.get_last_lr()[0],
                   "grad_norm": float(grad_norm), "skips": skip_count,
                   "oom_skips": oom_count, "exc_skips": exc_count,
                   "imgs_per_s": round(cfg.log_every * world_size / dt, 2), **logs}
            print(f"[step {step}] " + " ".join(f"{k}={v}" for k, v in rec.items()),
                  flush=True)
            with open(log_path, "a") as f:
                f.write(json.dumps(rec) + "\n")

        if is_main and viz_pair is not None and step % cfg.viz_every == 0:
            save_viz(os.path.join(cfg.output_dir, "viz", f"step_{step:06d}.png"),
                     viz_pair[0], viz_pair[1])

        if is_main and step % cfg.ckpt_every == 0:
            ckpt = {"step": step,
                    "head": {k: v.detach().cpu() for k, v in head.state_dict().items()},
                    "causalfuse": hcfg.__dict__,
                    "model": {k: v.detach().cpu()
                              for k, v in model.named_parameters() if v.requires_grad},
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "arm": cf.arm, "emission_checkpoint": cf.emission_checkpoint,
                    "emission_step": emission_step}
            ckdir = os.path.join(cfg.output_dir, "ckpt")
            _atomic_save(ckpt, os.path.join(ckdir, f"step_{step:06d}.pt"))
            _atomic_save(ckpt, os.path.join(ckdir, "latest.pt"))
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
