#!/usr/bin/env python3
"""Streaming inference over the fixed TUM/DyCheck benchmark clips, with optional scoring.

Each clip uses its fixed 128-frame native window of the novel-time protocol (camera 0,
native-FOV image shapes, anchor scale, PNG8 metrics and frame -> clip -> dataset
aggregation, all shared with ``memento.evaluation.harness``). The 64 even-position
inputs are ingested one frame at a time through the KV-cache ``StreamingEncoder`` and
merged into the persistent 4D Gaussian memory, as in ``memento.inference.stream``. The 64
odd-position frames are novel-time targets; DyCheck's held-out view cameras are excluded.

Rendering modes (one ingest pass per clip):

  stream_online          target T_j is rendered from the state present after ingesting
                         v(j) = clamp(searchsorted(input_t, t_j), anchor, 64) inputs
                         (T_0..T_7 right after the anchor init, then T_j right after
                         input I_j). With ``--merge none`` this matches the batch-causal
                         prefix render up to floating-point noise (batched vs per-frame
                         GEMM tiles), never bit-exactly.
  stream_anytime         after all 64 inputs, every target is rendered from the final
                         state (archive included; two-tier modes composite hot-over-map).
  stream_anytime_replay  (``--anytime_source replay|both``) every target is rendered from
                         a CPU-side frame-major archive of the original pre-merge
                         emissions, using the prefix visible at its timestamp (the
                         stream_online schedule). Under ``--merge none`` this reproduces
                         stream_online by construction, which is asserted.

Merge policies (``--merge``):

  none        frame-major append of every emission (no drop, no prune); the reference
              that matches batch-causal rendering.
  hybrid      two-tier evidence-gated renewal: a hot buffer with the last K frames' full
              emissions plus a persistent map. A frame enters the map when it ages out of
              the buffer, gated by the map's own render error at that frame; renders
              composite hot-over-map. ``--micro_opt_iters`` adds test-time map refinement.
  trackfuse   trajectory-consistent fusion: the map tier is a track-structured set merged
              in closed form (``memento.models.trackfuse``).
  prune       the trackfuse map tier without association (prune-only consolidation).
  causalfuse  learned fuse-and-refine map tier (experimental); needs ``--refine_head``.

Other options: ``--anchor_scale_fit`` / ``--exposure_fit`` calibrate scale and exposure
causally from the anchor frames only (target frames are never read);
``--online_polish_iters`` refines the most recent emissions against already-ingested
input views.

Outputs under ``--output``: ``records.jsonl`` (per-target metrics), ``stream_log.jsonl``
(per-ingest timings and set sizes) and ``summary.json``
(``dataset_means.<mode>.<dataset>.<scope>``, the layout of ``memento.evaluation.harness.summarize``).
Decode flags must match the checkpoint's training configuration.

Example::

    python scripts/evaluation/run_streaming.py --head_ckpt checkpoints/memento_base.pt \\
        --renderer 2dgs --align_cameras --scale_footprint \\
        --duration_log --duration_max 4000 --duration_floor 0.06 --gs_velocity_max 2 \\
        --ms3_downmax_mult 8 --omega_downmax_mult 8 --ms3_clamp 1e-4 --omega_clamp 1e-4 \\
        --anchor_scale_fit --exposure_fit \\
        --data_root data/4dgt_eval --merge hybrid --anytime_source both \\
        --output outputs/streaming_eval
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import gc
import json
import statistics
import sys
import time
from collections import defaultdict, deque
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# Metrics, model loading and aggregation come from memento.evaluation, which the baseline
# adapters also use, so all results are scored identically.
from memento.evaluation.metrics import frame_lpips, frame_psnr, frame_ssim, png8
from memento.evaluation.harness import (
    _diagnostic_reasons,
    _load_model,
    _source_sha256,
    apply_exposure,
    check_anchor_scale_flags,
    fit_anchor_scale,
    fit_exposure_probe,
    print_summary,
    protocol_metadata,
    summarize,
)
from memento.data.benchmarks.benchmark_4dgt import (
    BenchmarkClipBatch,
    load_benchmark_clip,
    benchmark_image_shapes,
    select_benchmark_clips,
)
from memento.models.causalfuse import (
    CausalFuseHead,
    RefineMap,
    build_online_set,
    diffuse_floor,
    gather_frame_features,
)
from memento.models.streaming import (
    _G_FIELDS,
    GaussianSetManager,
    HotBuffer,
    MergeStats,
    StreamingEncoder,
    advect_means,
    fields_to_gaussians,
    gate_by_projection,
    micro_opt_map,
)
from memento.models.trackfuse import TrackFuseManager
from memento.inference.stream import run_heads, w2c_from_c2w
from memento.inference.config import InferenceArgumentParser
from memento.training.train_4d import (
    canonical_from_anchor,
    compute_anchor_scale,
    normalize_intrinsics,
)

# --------------------------------------------------------------------------- pure helpers


def visible_inputs(target_index: int, anchor_frames: int, num_inputs: int) -> int:
    """Inputs ingested before target ``j`` is scored online: v(j) = clamp(j+1, anchor, S).

    Equivalent to searchsorted(right=True) + clamp on the interleaved even/odd benchmark
    windows, because target j sits at window position 2j+1, strictly between inputs j
    (position 2j) and j+1 (position 2j+2).
    """
    return min(max(target_index + 1, anchor_frames), num_inputs)


def prefix_frames(input_t: torch.Tensor, target_t: torch.Tensor, anchor_frames: int,
                  prefix_quantize: int = 0, lookahead: int = 0) -> torch.Tensor:
    """Per-target visible-input counts, matching ``causal_prefix_frames`` in the
    evaluation harness (searchsorted right=True, optional floor-to-multiple before the
    anchor clamp).

    ``lookahead`` (default 0 = the causal protocol) admits N inputs from after the
    target's timestamp. The even-in/odd-out protocol puts target j strictly between
    inputs j and j+1, so the default renders it from inputs 0..j: the nearest input is
    behind it and the read is one-frame extrapolation. ``lookahead=1`` renders it from
    0..j+1, i.e. from a neighbour on each side (for target 3: inputs 0, 2, 4), which is
    the interpolation read of the same clip and measures fitting capacity rather than
    prediction.

    Only the render prefix moves. The encoder's causal mask (anchor_frames/window) is
    untouched, so each input's features still come from its own causal prefix; this is
    not a bidirectional re-encode (setting anchor_frames >= num_inputs would be, and on
    a causally fine-tuned checkpoint that measures the distribution shift instead).
    """
    visible = torch.searchsorted(input_t.contiguous(), target_t.contiguous(), right=True)
    if lookahead:
        visible = visible + int(lookahead)
    if prefix_quantize > 0:
        visible = visible.div(prefix_quantize, rounding_mode="floor") * prefix_quantize
    return visible.clamp(min=anchor_frames, max=input_t.shape[-1])


def kv_cache_bytes(cache) -> int:
    """Total bytes held by a StreamingCache's K/V entries (fixed anchor blobs + FIFO
    window frames + retained evicted-frame specials + scene-memory ring)."""
    tensors = [t for t in cache.anchor_k if t is not None]
    tensors += [t for t in cache.anchor_v if t is not None]

    def _tensors_in(entry) -> list:
        # Window entries are (k, v, summary) tuples with scene memory (the pooled summary
        # is computed from the pre-cast values and kept until eviction). Count whatever
        # tensors an entry holds, so the scene-memory ring is included in the total.
        return [t for t in entry if torch.is_tensor(t)]

    for frames in cache.win:
        for entry in frames:
            tensors += _tensors_in(entry)
    for entries in cache.spec:
        for entry in entries:
            tensors += _tensors_in(entry)
    for ring in getattr(cache, "mem", []) or []:
        if ring is not None:
            tensors += _tensors_in(ring) if isinstance(ring, (tuple, list)) else [ring]
    return sum(t.numel() * t.element_size() for t in tensors)


def composite_hot_over_map(hot_img: torch.Tensor, hot_alpha: torch.Tensor,
                           map_img: torch.Tensor) -> torch.Tensor:
    """Two-layer premultiplied composite over the shared white background:
    composite = hot + (1 - a_hot) * (map - 1). The ``- 1`` removes the white background
    the map render already added, so it is not counted twice; hot in front, map fills the
    rest. Shapes (T,3,H,W), (T,H,W), (T,3,H,W).
    """
    return (hot_img + (1.0 - hot_alpha)[:, None] * (map_img - 1.0)).clamp(0, 1)


def fit_exposure(pred, gt, mask, iters: int = 2, clamp=(0.7, 1.4)):
    """Trimmed affine exposure fit ``a·pred + b ≈ gt`` on masked pixels.

    A single global least-squares fit is polluted by wrong-content regions exactly when
    the set degrades, so the fit is repeated on the best-residual half with a tight gain
    clamp. Returns (a, b)."""
    r = pred[:, mask].reshape(-1)
    o = gt[:, mask].reshape(-1)
    if r.numel() < 3000:
        return 1.0, 0.0
    keep = torch.ones_like(r, dtype=torch.bool)
    a, b = 1.0, 0.0
    for _ in range(iters):
        rr, oo = r[keep], o[keep]
        var = float(rr.var())
        if var < 1e-6 or rr.numel() < 1000:
            break
        a = float((rr * oo).mean() - rr.mean() * oo.mean()) / (var + 1e-8)
        a = min(clamp[1], max(clamp[0], a))
        b = float(oo.mean() - a * rr.mean())
        resid = (a * r + b - o).abs()
        keep = resid <= resid.median()
    return a, b


def causalfuse_gate(rm, hot_frames, renderer, n_views: int, err_thresh: float,
                    hw: tuple[int, int], no_exposure_align: bool) -> torch.Tensor | None:
    """Multi-view error-aware fusion gate for the causalfuse map tier (after SplatVoxel,
    extended from a 2-keyframe vote to the full hot window): render the refined map alone
    at ``n_views`` evenly subsampled hot-window views; a map Gaussian whose 3x3-min error
    exceeds ``err_thresh`` in more than half of the views where it is visible gets fusion
    weight 0. Polluted history is still consumed (replaced by the refined output) but
    contributes no evidence to the pooling.

    "Error in more than half the views" uses a fixed error threshold, the same evidence
    semantics as the hybrid hindsight/contradiction gates; a per-Gaussian error-history
    baseline would need extra recurrent state."""
    if rm.num_live == 0 or not hot_frames or n_views <= 0:
        return None
    height, width = hw
    g = rm.fields
    dev = g["means"].device
    step = max(1, len(hot_frames) // n_views)
    views = list(hot_frames)[::step][:n_views]
    bad_votes = torch.zeros(rm.num_live, device=dev)
    vis_votes = torch.zeros(rm.num_live, device=dev)
    snap = rm.snapshot()
    for vw in views:
        intr = normalize_intrinsics(vw["K_px"][None, None], hw)
        ts = torch.tensor([[vw["t"]]], device=dev, dtype=torch.float32)
        out = renderer(snap, vw["c2w"][None, None], intr, ts, hw)
        pred = out["color"][0, 0].clamp(0, 1)
        alpha = out["alpha"][0, 0, 0]
        src = pred
        if not no_exposure_align:
            a, b = fit_exposure(pred, vw["image"], alpha > 0.5)
            if a != 1.0 or b != 0.0:
                src = (a * pred + b).clamp(0, 1)
        err = (src - vw["image"]).abs().mean(0)
        err_min = -torch.nn.functional.max_pool2d(-err[None, None], 3, 1, 1)[0, 0]
        dt = float(vw["t"]) - g["t"]
        mu = advect_means(g["means"], g["ms3"], dt)
        w2c = w2c_from_c2w(vw["c2w"])
        cam = mu @ w2c[:3, :3].T + w2c[:3, 3]
        z = cam[:, 2].clamp_min(1e-6)
        u = (cam[:, 0] * vw["K_px"][0, 0] / z + vw["K_px"][0, 2]).round().long()
        v = (cam[:, 1] * vw["K_px"][1, 1] / z + vw["K_px"][1, 2]).round().long()
        vis = (cam[:, 2] > 0.05) & (u >= 0) & (u < width) & (v >= 0) & (v < height)
        vis_votes += vis.float()
        bad = torch.zeros_like(vis)
        bad[vis] = err_min[v[vis], u[vis]] > err_thresh
        bad_votes += bad.float()
    gate = (~((vis_votes > 0) & (bad_votes * 2 > vis_votes))).float()
    return gate


class AppendOnlySet:
    """``--merge none``: frame-major append of every emission (no opacity-floor drop, no
    prune, no archive). The concatenation order is exactly the batch predictor's
    frame-major layout, so after ingesting k inputs the set equals the batch path's first
    k·N_pf Gaussians (the prefix property the batch causal-prefix render slices).
    """

    def __init__(self) -> None:
        self.fields: dict[str, torch.Tensor] | None = None

    @property
    def num_live(self) -> int:
        return 0 if self.fields is None else self.fields["means"].shape[0]

    @property
    def num_archived(self) -> int:
        return 0

    def append(self, new_g) -> int:
        new = {f: getattr(new_g, f)[0] for f in _G_FIELDS}
        n = new["means"].shape[0]
        self.fields = (new if self.fields is None else
                       {f: torch.cat([self.fields[f], new[f]]) for f in _G_FIELDS})
        return n

    def snapshot(self):
        assert self.fields is not None and self.num_live > 0, "empty Gaussian set"
        return fields_to_gaussians(self.fields)


class ReplayArchive:
    """CPU-side frame-major archive of each frame's original decoded emissions: the raw
    per-frame predictor output before any merge gating/mutation, i.e. exactly the
    Gaussians the ``--merge none`` path accumulates (AppendOnlySet drops nothing).

    Feeds the ``stream_anytime_replay`` pass: a historical-time target renders from the
    prefix of original emissions visible at its timestamp, which with ``--merge none`` is
    tensor-identical to what ``stream_online`` rendered from, so replay reproduces online
    quality by construction instead of replaying a mutated final map.

    Tensors are detached, moved to CPU and kept fp32 for exactness (``copy=True`` so a
    CPU-resident source never aliases the archive). At 64 frames the archive equals the
    merge-none live set (~3.5M Gaussians, ~1 GiB fp32 on CPU); longer streams would need
    to chunk it to disk."""

    def __init__(self) -> None:
        self.blocks: list[dict[str, torch.Tensor]] = []  # per append call, frame-major
        self.block_frames: list[int] = []                # frames covered by each block
        self.frame_counts: list[int] = []                # Gaussians per ingested frame

    @property
    def num_frames(self) -> int:
        return len(self.frame_counts)

    @property
    def num_gaussians(self) -> int:
        return sum(self.frame_counts)

    @property
    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size()
                   for block in self.blocks for t in block.values())

    def append(self, new_g, num_frames: int) -> None:
        """Archive one predictor output (batch dim 1) covering ``num_frames`` frames
        (the anchor block, or 1 for per-frame ingest). Prefix replay relies on the
        frame-major order; never reorder."""
        fields = {f: getattr(new_g, f)[0].detach().to("cpu", torch.float32, copy=True)
                  for f in _G_FIELDS}
        n = fields["means"].shape[0]
        assert num_frames >= 1 and n % num_frames == 0, (n, num_frames)
        self.blocks.append(fields)
        self.block_frames.append(num_frames)
        self.frame_counts.extend([n // num_frames] * num_frames)

    def prefix_gaussians(self, visible_frames: int) -> int:
        """Archive prefix size (in Gaussians) for a target that may see the first
        ``visible_frames`` ingested frames — the online searchsorted+clamp count."""
        return sum(self.frame_counts[:visible_frames])

    def prefix_snapshot(self, visible_frames: int):
        """First ``prefix_gaussians(visible_frames)`` Gaussians as one renderable set
        (CPU; tests and small streams). The evaluator's anytime pass instead stages
        blocks to the GPU incrementally and trims per view with ``prefix_counts``."""
        n = self.prefix_gaussians(visible_frames)
        cat = {f: torch.cat([b[f] for b in self.blocks])[:n] for f in _G_FIELDS}
        return fields_to_gaussians(cat)

    def update_frame(self, frame_idx: int,
                     fields_update: dict[str, torch.Tensor]) -> None:
        """Write polished per-frame fields back into the archive (the frame-major rows of
        ``frame_idx``), keeping replay consistent with the online polish. Only the given
        fields (colors/opacities) change; values are stored as detached fp32 CPU copies.
        With polish active the archive holds each frame's LATEST causal state, so the
        merge-none replay == online identity no longer holds exactly (the caller skips
        that assertion when polishing)."""
        assert 0 <= frame_idx < self.num_frames, frame_idx
        block, fstart = 0, 0
        while frame_idx >= fstart + self.block_frames[block]:
            fstart += self.block_frames[block]
            block += 1
        r0 = sum(self.frame_counts[fstart:frame_idx])
        n = self.frame_counts[frame_idx]
        for f, t in fields_update.items():
            assert t.shape[0] == n, (f, tuple(t.shape), n)
            self.blocks[block][f][r0:r0 + n] = t.detach().to("cpu", torch.float32)


def polish_recent_emissions(opt_fields: dict, frozen_fields: dict | None, renderer,
                            views: list[dict], iters: int, lr: float,
                            hw: tuple[int, int], map_cache: list | None = None,
                            lambda_dssim: float = 0.2) -> dict:
    """Online polish (3DGStream-style test-time refinement) of the most recent emissions.

    Map-tier refinement (``micro_opt_map``) improves anytime but not online quality,
    because the online render is dominated by the hot tier / recent emissions. This
    polishes exactly those: colors + opacities of ``opt_fields`` in logit space (geometry
    frozen), Adam eps 1e-15, one buffered input view per iteration (round-robin), loss
    (1-λ)·L1 + λ·(1-SSIM). Causal: ``views`` are already-ingested input frames; target
    frames are never seen.

    Rendering matches evaluation semantics: merge none passes ``frozen_fields`` (the
    older rows, rendered jointly but frozen, so the recent slice is not pushed to absorb
    older content); two-tier modes pass ``map_cache`` (per-view no-grad map renders) and
    the loss composites hot-over-map exactly like the online render.

    Returns ``{"polish_loss", "polish_iters"}`` (empty dict when there is nothing to do).
    The polished values are written back into ``opt_fields`` as new tensors; the caller
    copies them into the live structures (and the replay archive)."""
    n_opt = opt_fields["means"].shape[0]
    if n_opt == 0 or iters <= 0 or not views:
        return {}
    dev = opt_fields["means"].device
    col = torch.logit(
        opt_fields["colors"].clamp(1e-4, 1 - 1e-4)).detach().requires_grad_(True)
    op = torch.logit(
        opt_fields["opacities"].clamp(1e-4, 1 - 1e-4)).detach().requires_grad_(True)
    optim = torch.optim.Adam([{"params": [col, op], "lr": lr}], eps=1e-15)
    window = ssim_fn = None
    if lambda_dssim > 0:
        from memento.training.losses import _gaussian_window, ssim  # lazy import
        window, ssim_fn = _gaussian_window(11, 1.5).to(dev), ssim
    last = 0.0
    with torch.enable_grad():
        for it in range(iters):
            vw = views[it % len(views)]
            live = dict(opt_fields)
            live["colors"] = torch.sigmoid(col)
            live["opacities"] = torch.sigmoid(op)
            if frozen_fields is not None:
                live = {f: torch.cat([frozen_fields[f], live[f]]) for f in _G_FIELDS}
            out = renderer(fields_to_gaussians(live), vw["c2w"][None, None],
                           vw["intr_norm"],
                           torch.as_tensor([[vw["t"]]], device=dev, dtype=torch.float32),
                           hw)
            pred = out["color"][0, 0].clamp(0, 1)
            if map_cache is not None:
                alpha = out["alpha"][0, 0, 0]
                pred = (pred + (1.0 - alpha)[None]
                        * (map_cache[it % len(views)] - 1.0)).clamp(0, 1)
            gtv = vw["image"]
            loss = (1.0 - lambda_dssim) * (pred - gtv).abs().mean()
            if window is not None:
                loss = loss + lambda_dssim * (1.0 - ssim_fn(pred[None], gtv[None], window))
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
            last = float(loss.detach())
    with torch.no_grad():
        opt_fields["colors"] = torch.sigmoid(col).detach()
        opt_fields["opacities"] = torch.sigmoid(op).detach()
    return {"polish_loss": last, "polish_iters": iters}


class StepTimer:
    """Wall-clock milliseconds with CUDA synchronize brackets when the device is CUDA
    (kernel launches are async; without the sync the number is queue-submission time)."""

    def __init__(self, device: torch.device) -> None:
        self._cuda = device.type == "cuda" and torch.cuda.is_available()
        self._device = device
        self.ms = 0.0

    def __enter__(self):
        if self._cuda:
            torch.cuda.synchronize(self._device)
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        if self._cuda:
            torch.cuda.synchronize(self._device)
        self.ms = (time.perf_counter() - self._t0) * 1e3
        return False


# ------------------------------------------------------------------------ clip evaluation


@torch.no_grad()  # no_grad (not inference_mode): micro_opt_map re-enables grad internally
def evaluate_clip_stream(batch: BenchmarkClipBatch, args, model, predictor, renderer,
                         lpips_net, device: torch.device, step: int | None,
                         use_feedback: bool, stream_log_path: Path,
                         clip_key: str, refine_head=None) -> tuple[list[dict], dict]:
    """One ingest pass over the clip's 64 inputs, scoring stream_online along the way and
    stream_anytime at the end. Returns (records, per-clip system stats)."""
    inp, target = batch.input, batch.target
    height, width = inp["image"].shape[-2:]
    if target["image"].shape[-2:] != (height, width):
        raise ValueError("input and target image shapes differ")
    n_anchor = args.anchor_frames
    num_inputs = inp["image"].shape[0]
    num_targets = target["image"].shape[0]

    cuda = device.type == "cuda" and torch.cuda.is_available()
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    amp_dtype = None
    if cuda:
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    def amp_ctx():
        return (torch.autocast(device_type="cuda", dtype=amp_dtype)
                if cuda else contextlib.nullcontext())

    def fp32_ctx():
        return (torch.autocast(device_type="cuda", enabled=False)
                if cuda else contextlib.nullcontext())

    # Merge-mode flags are needed by the anchor encode (causalfuse asks for fused features).
    hyb = args.merge == "hybrid"
    tfz = args.merge in ("trackfuse", "prune")
    cfz = args.merge == "causalfuse"
    two_tier = hyb or tfz or cfz   # all compose hot-over-map; only hybrid has renewal
    # Fused online render and full-prefix fuse row: causalfuse only, both need a
    # grid-aware head (validated in main()).
    fused_on = cfz and args.online_render == "fused"
    ff_on = cfz and args.fullfuse_online

    images = inp["image"][None].to(device)
    input_c2w = inp["extrinsics_c2w"][None].to(device).float()
    input_k = inp["intrinsics_px"][None].to(device).float()
    input_t = inp["timestamps"][None].to(device).float()

    # A checkpoint trained with align_cameras saw every window in the anchor-block
    # canonical frame; raw world axes would present an out-of-distribution pose
    # convention. Rigid alignment first, then anchor scale, in the trainer's order
    # (align_T is applied to c2w_in before the s_anchor division).
    align_T = None
    if args.align_cameras:
        align_T = canonical_from_anchor(input_c2w[:, :n_anchor])
        input_c2w = torch.matmul(align_T[:, None], input_c2w)

    # Anchor scale: median frozen-teacher depth over the first n_anchor frames only
    # (compute_anchor_scale slices images[:, :n_anchor] itself; same call as the batch
    # harness).
    scale0 = float(compute_anchor_scale(
        model, images[:, :n_anchor].to(device), n_anchor, source=args.anchor_scale_source)[0])

    # ---- anchor init encode: one bidirectional pass among I_0..I_{n_anchor-1}, KV kept
    # for the whole stream. Runs before any world-frame tensor is derived because the
    # optional anchor-scale fit below must fix scale_value first (the encode itself is
    # pose-independent). feedback=None: the anchor sees the empty-map default (training
    # semantics; the encoder substitutes empty_feedback internally for feedback-trained
    # checkpoints). ----
    enc = StreamingEncoder(model.aggregator, window=args.window,
                           keyframe_interval=args.keyframe_interval,
                           cache_dtype=amp_dtype, keep_specials=args.keep_specials)
    a_img = images[:, :n_anchor].to(device)
    fused = None
    with StepTimer(device) as t_enc:
        with amp_ctx():
            outs, pts = enc.init_anchor(a_img)
        with fp32_ctx():
            if cfz:
                depth, raw, fused = run_heads(model, outs, pts, a_img, return_fused=True)
            else:
                depth, raw = run_heads(model, outs, pts, a_img)

    fit_info = None
    if args.anchor_scale_fit:
        # Causal fit: only the anchor frames exist at fit time. Probe anchor frames
        # 2..n_anchor-1, each rendered from its strictly-earlier anchor prefix,
        # re-running only the pose-independent Gaussian predictor per candidate (shared
        # two-stage grid, see fit_anchor_scale in the evaluation harness).
        probe = list(range(2, n_anchor))
        if not probe:
            raise ValueError("--anchor_scale_fit needs anchor_frames >= 3")
        with StepTimer(device) as t_fit:
            fit_mult, fit_curve = fit_anchor_scale(
                {"depth": depth, "gaussian_params": raw}, predictor, renderer,
                a_img, input_c2w[:, :n_anchor].to(device), input_k[:, :n_anchor].to(device),
                input_t[:, :n_anchor].to(device), (height, width), scale0, probe,
                # score candidates with the colour decode the model was trained with
                pixel_color=args.pixel_color)
        scale_value = scale0 * fit_mult
        fit_info = {
            "chosen_mult": fit_mult,
            "source": args.anchor_scale_source,
            "s_anchor_unfitted": scale0,
            "s_anchor_fitted": scale_value,
            "probe_anchor_indices": probe,
            "probe_psnr": {f"{m:g}": round(v, 4) for m, v in sorted(fit_curve.items())},
            "fit_ms": round(t_fit.ms, 1),
        }
        print(f"[stream] {clip_key} anchor-scale fit (anchor-only): "
              f"mult={fit_mult:g} ({args.anchor_scale_source} s={scale0:.4f} "
              f"-> {scale_value:.4f}, "
              f"{len(fit_curve)} candidates, {t_fit.ms:.0f} ms)", flush=True)
    else:
        scale_value = scale0 * args.anchor_scale_mult

    def scaled(c2w: torch.Tensor) -> torch.Tensor:
        out = c2w.clone()
        out[..., :3, 3] /= scale_value
        return out

    input_c2w_s = scaled(input_c2w)
    input_k_norm = normalize_intrinsics(input_k, (height, width))
    target_c2w = target["extrinsics_c2w"][None].to(device).float()
    if align_T is not None:                    # targets must land in the SAME frame
        target_c2w = torch.matmul(align_T[:, None], target_c2w)
    target_c2w_s = scaled(target_c2w)
    target_k = normalize_intrinsics(
        target["intrinsics_px"][None].to(device).float(), (height, width))
    target_t = target["timestamps"][None].to(device).float()
    anchor_ready_t = float(input_t[0, n_anchor - 1])

    # Online schedule from timestamps (authoritative; identical to
    # memento.evaluation.harness.causal_prefix_frames and equal to visible_inputs(j, ...) on the un-subsampled
    # protocol with prefix_quantize=0).
    vis_list = prefix_frames(input_t, target_t, n_anchor,
                             args.prefix_quantize,
                             getattr(args, "target_lookahead", 0))[0].tolist()
    targets_by_count: dict[int, list[int]] = defaultdict(list)
    for k, v in enumerate(vis_list):
        targets_by_count[int(v)].append(k)

    final_state_on = args.anytime_source in ("final_state", "both")
    replay = ReplayArchive() if args.anytime_source in ("replay", "both") else None
    exposure_gain = exposure_bias = None    # set by --exposure_fit in the anchor section
    exposure_info: dict | None = None
    # Online-polish bookkeeping: per-frame Gaussian counts + global frame ids (for
    # tail slicing and archive sync-back) and a small FIFO of recent input views.
    frame_counts_live: list[int] = []
    frame_ids: list[int] = []
    hot_ids: deque = deque()
    view_buf: deque = deque(maxlen=max(1, args.online_polish_frames))
    polish_ms_all: list[float] = []
    store = manager = hot = tf = rm = None
    if hyb:
        # Map tier: lifespan renewal on; the optional cleaning options of
        # GaussianSetManager (colour EMA, probation, demote-drop, supersede) stay off.
        manager = GaussianSetManager(
            max_live=args.max_live,
            refresh_err_thresh=args.refresh_err_thresh,
            refresh_speed_thresh=args.refresh_speed_thresh,
            archive=True,
            renew_mult=args.renew_mult, renew_cap=args.renew_cap,
            contradict_err_thresh=args.contradict_err_thresh,
            contradict_warmup=args.contradict_warmup,
            refresh_disp_cap=args.refresh_disp_cap,
            demote_floor=args.demote_floor)
        hot = HotBuffer(args.hot_frames)
    elif cfz:
        # Map tier: the learned fuse-and-refine head replaces the renewal/track
        # heuristics; the hot tier and replay archive are unchanged.
        assert refine_head is not None, "--merge causalfuse requires --refine_head"
        rm = RefineMap(refine_head, max_live=args.max_live)
        hot = HotBuffer(args.hot_frames)
    elif tfz:
        # Map tier: closed-form track fusion replaces renewal; hot tier unchanged.
        tf = TrackFuseManager(
            association_enabled=args.merge != "prune",
            pos_thresh=args.trackfuse_pos_thresh,
            color_thresh=args.trackfuse_color_thresh,
            depth_thresh=args.trackfuse_depth_thresh,
            fit_resid=args.trackfuse_fit_resid,
            margin=args.trackfuse_margin,
            max_live=args.max_live,
            spawn_err_thresh=args.spawn_err_thresh,
            spawn_alpha_thresh=args.spawn_alpha_thresh,
            min_obs_fuse=args.trackfuse_min_obs,
            veto_decay=args.trackfuse_veto_decay,
            curv_span_max=args.trackfuse_curv_span,
            px_radius=args.trackfuse_px_radius,
            scale_thresh=args.trackfuse_scale_thresh,
            consolidate_cell=args.consolidate_cell,
            consolidate_color=args.consolidate_color,
            consolidate_vmax=args.consolidate_vmax,
            consolidate_scale_max=args.consolidate_scale_max)
        hot = HotBuffer(args.hot_frames)
    else:
        store = AppendOnlySet()

    records: list[dict] = []
    render_events: list[tuple[float, int]] = []
    demo_render_ms: list[float] = []
    enc_ms_all: list[float] = []
    pred_ms_all: list[float] = []
    merge_ms_all: list[float] = []

    def n_live():
        if hyb:
            return manager.num_live
        if tfz:
            return tf.num_live
        if cfz:
            return rm.num_live
        return store.num_live

    def n_archived():
        return manager.num_archived if hyb else 0

    def map_snapshot(include_archive: bool = False):
        """The back tier of the composite (hybrid/track-fuse/refined map), or None."""
        if hyb and manager.num_live > 0:
            return manager.snapshot(include_archive=include_archive)
        if tfz and tf.num_live > 0:
            return tf.snapshot()
        if cfz and rm.num_live > 0:
            return rm.snapshot()
        return None

    def log_row(row):
        with stream_log_path.open("a") as f:
            f.write(json.dumps(row) + "\n")

    demo_enabled = bool(getattr(args, "dump_demo_frames", False))
    demo_mode = getattr(args, "demo_mode", "stream_online")
    demo_root_arg = getattr(args, "demo_frame_root", "")
    demo_root = (Path(demo_root_arg) if demo_root_arg
                 else stream_log_path.parent / "demo_frames")
    demo_pred_dir = demo_root / clip_key.replace("/", "_") / "pred"
    if demo_enabled:
        demo_pred_dir.mkdir(parents=True, exist_ok=True)

    def save_demo_frames(kind: str, indices: list[int], rendered: torch.Tensor) -> None:
        """Save reconstructed inputs and predicted targets on one native-frame grid.

        ``BenchmarkClipBatch.input['index']`` and ``target_meta[*]['native_index']`` are
        authoritative.  SpatialVID uses the native even/odd frame indices here, so the
        two streams become one gap-free chronological sequence without ever scoring the
        input reconstructions.
        """
        if not demo_enabled:
            return
        import numpy as np
        from PIL import Image as _Image

        if kind == "input":
            native = [int(inp["index"][j]) for j in indices]
        elif kind == "target":
            native = [int(batch.target_meta[j]["native_index"]) for j in indices]
        else:
            raise ValueError(f"unknown demo frame kind: {kind}")
        for frame_index, image in zip(native, rendered):
            arr = (image.clamp(0, 1).permute(1, 2, 0).float().cpu().numpy() * 255.0)
            _Image.fromarray(arr.round().astype(np.uint8)).save(
                demo_pred_dir / f"{frame_index:06d}.png")

    def render_target_indices(indices: list[int], include_archive: bool = False,
                              final_hot=None, override_set=None,
                              floor: bool = False) -> torch.Tensor:
        """Render the given target indices from the current persistent state. Returns
        (T,3,H,W). Two-tier modes composite hot-over-map (the archive is folded into the
        map only for the final anytime pass). ``override_set`` (e.g.
        --anchor_native_online) renders directly from a given Gaussian set instead.
        ``floor`` (--online_floor diffuse): replace white-hole bleed with the render's
        own low-frequency fill, on single-set paths only (the two-tier composite is
        unchanged)."""
        idx = torch.as_tensor(indices, dtype=torch.long, device=device)
        c2w = target_c2w_s[:, idx].to(device)
        k_n = target_k[:, idx].to(device)
        t_q = target_t[:, idx].to(device)
        if override_set is not None:
            out = renderer(override_set, c2w, k_n, t_q, (height, width))
            if floor:
                return diffuse_floor(out["color"][0], out["alpha"][0][:, 0])
            return out["color"][0]
        if not two_tier:
            out = renderer(store.snapshot(), c2w, k_n, t_q, (height, width))
            if floor:
                return diffuse_floor(out["color"][0], out["alpha"][0][:, 0])
            return out["color"][0]
        map_gs = map_snapshot(include_archive=include_archive)
        if map_gs is not None:
            map_img = renderer(map_gs, c2w, k_n, t_q,
                               (height, width))["color"][0].clamp(0, 1)
        else:  # an empty map renders pure background
            map_img = torch.ones(len(indices), 3, height, width, device=device)
        hot_gs = (hot.snapshot() if hot.num_live else None) if final_hot is None else final_hot
        if hot_gs is None:
            return map_img
        hout = renderer(hot_gs, c2w, k_n, t_q, (height, width))
        return composite_hot_over_map(hout["color"][0].clamp(0, 1),
                                      hout["alpha"][0][:, 0], map_img)

    def render_input_indices(indices: list[int], include_archive: bool = False,
                             final_hot=None, override_set=None,
                             floor: bool = False) -> torch.Tensor:
        """Render already-ingested input views from the current persistent state.

        This is qualitative self-reconstruction only.  It is deliberately separate
        from ``score_targets`` so input frames can never enter the reported metrics.
        """
        idx = torch.as_tensor(indices, dtype=torch.long, device=device)
        c2w = input_c2w_s[:, idx].to(device)
        k_n = input_k_norm[:, idx].to(device)
        t_q = input_t[:, idx].to(device)
        if override_set is not None:
            out = renderer(override_set, c2w, k_n, t_q, (height, width))
            if floor:
                return diffuse_floor(out["color"][0], out["alpha"][0][:, 0])
            return out["color"][0]
        if not two_tier:
            out = renderer(store.snapshot(), c2w, k_n, t_q, (height, width))
            if floor:
                return diffuse_floor(out["color"][0], out["alpha"][0][:, 0])
            return out["color"][0]
        map_gs = map_snapshot(include_archive=include_archive)
        if map_gs is not None:
            map_img = renderer(map_gs, c2w, k_n, t_q,
                               (height, width))["color"][0].clamp(0, 1)
        else:
            map_img = torch.ones(len(indices), 3, height, width, device=device)
        hot_gs = (hot.snapshot() if hot.num_live else None) if final_hot is None else final_hot
        if hot_gs is None:
            return map_img
        hout = renderer(hot_gs, c2w, k_n, t_q, (height, width))
        return composite_hot_over_map(hout["color"][0].clamp(0, 1),
                                      hout["alpha"][0][:, 0], map_img)

    def dump_input_recon(indices: list[int], rendered: torch.Tensor) -> None:
        if exposure_gain is not None:
            rendered = apply_exposure(rendered, exposure_gain, exposure_bias)
        rendered = png8(rendered)
        save_demo_frames("input", indices, rendered)

    def score_targets(mode_name: str, indices: list[int], rendered: torch.Tensor):
        rendered = rendered.to(device)
        if exposure_gain is not None:
            # causal per-clip exposure correction (--exposure_fit), applied uniformly to
            # online, anytime and replay renders, so the replay == online identity holds
            rendered = apply_exposure(rendered, exposure_gain, exposure_bias)
        gt = target["image"][indices].to(device)
        mask = batch.masks[indices].to(device) if batch.masks is not None else None
        rendered, gt = png8(rendered), png8(gt)
        if demo_enabled and mode_name == demo_mode:
            save_demo_frames("target", indices, rendered)
        if args.save_viz and mode_name == args.viz_mode:
            # qualitative dump of the same tensors the metrics see (post exposure fit,
            # post png8), so a picture and its PSNR agree
            import numpy as np
            from PIL import Image as _Image
            vdir = stream_log_path.parent / "viz"
            vdir.mkdir(parents=True, exist_ok=True)
            for local, j in enumerate(indices[:args.viz_frames]):
                for tag, img in (("pred", rendered[local]), ("gt", gt[local])):
                    arr = (img.clamp(0, 1).permute(1, 2, 0).float().cpu().numpy() * 255.0)
                    _Image.fromarray(arr.round().astype(np.uint8)).save(
                        vdir / f"{clip_key.replace('/', '_')}_t{j:03d}_{tag}.png")
        if args.dump_renders and mode_name == args.viz_mode:
            # Cross-method dump: the directory layout every baseline evaluator shares, so
            # comparison figures can be assembled mechanically. Same post-png8 tensors the
            # metrics see, so a saved PNG and its recorded PSNR always agree.
            from memento.evaluation.viz import dump_scored_renders
            ds, _, cl = clip_key.partition("/")
            dump_scored_renders(
                rendered.float().cpu(), gt.float().cpu(),
                stream_log_path.parent, ds, cl or ds, "ours",
                frame_labels=[f"t{int(j):05d}" for j in indices])

        psnrs = frame_psnr(rendered, gt, mask)
        ssims = frame_ssim(rendered, gt, mask)
        lp = {f"lpips_{name}": frame_lpips(rendered, gt, net, mask)
              for name, net in (lpips_net or {}).items()}
        for local, psnr_value in enumerate(psnrs):
            j = indices[local]
            meta = batch.target_meta[j]
            timestamp = float(target["timestamps"][j])
            per_frame = {k: v[local] for k, v in lp.items()}
            records.append({
                **meta,
                "mode": mode_name,
                "checkpoint_step": step,
                "timestamp": timestamp,
                "after_anchor": timestamp >= anchor_ready_t,
                "s_anchor": scale_value,
                "psnr": psnr_value,
                "ssim": ssims[local],
                # legacy key: the single net when one was requested, else alex
                "lpips": per_frame.get(f"lpips_{args.lpips_net}",
                                       per_frame.get("lpips_alex")),
                **per_frame,
                "target_index": j,
                "visible_inputs": vis_list[j],
            })

    floor_on = args.online_floor == "diffuse"

    def render_score_online(count_ingested: int, override_set=None) -> float:
        """Render every target due at ``count_ingested`` inputs, then score them.
        Returns the total render time in ms."""
        total_ms = 0.0
        pending = []
        idxs = targets_by_count.get(count_ingested, [])
        for begin in range(0, len(idxs), args.render_chunk):
            sub = idxs[begin:begin + args.render_chunk]
            with StepTimer(device) as t_r:
                rendered = render_target_indices(sub, override_set=override_set,
                                                 floor=floor_on)
            render_events.append((t_r.ms, len(sub)))
            total_ms += t_r.ms
            pending.append((sub, rendered))
        for sub, rendered in pending:
            score_targets("stream_online", sub, rendered)
        return total_ms

    # ---- causalfuse: fused online render and full-prefix fuse ----------------------
    # ff_frames: per-frame original (fields fp32, feats bf16) on GPU, appended at
    # ingest; the full-prefix row fuses the first c of them in one shot. The fused online
    # set instead fuses the hot window over the map; both go through build_online_set,
    # the constructor the trainer also uses.
    ff_frames: list[tuple[dict, torch.Tensor]] = []
    online_stats_last: dict = {}

    def build_fused_online_set(latest_j: int):
        """Transient fused render set from the current hot window + refined map, anchored
        at input frame ``latest_j``'s camera/time. Returns a Gaussians4D or None."""
        frames = [(fr["fields"], fr["aux"]["feat"].float()) for fr in hot.frames]
        render_fields, ostats = build_online_set(
            refine_head, frames, rm.fields, rm.feat,
            camera_w2c=w2c_from_c2w(input_c2w_s[0, latest_j]),
            camera_K=input_k[0, latest_j], hw=(height, width),
            t_ref=float(input_t[0, latest_j]),
            cam_pos=input_c2w_s[0, latest_j, :3, 3])
        online_stats_last.clear()
        online_stats_last.update(ostats)
        if render_fields is None:
            return None
        return fields_to_gaussians(render_fields)

    def render_score_fullfuse(count_ingested: int) -> None:
        """Full-prefix row: one-shot fuse of the entire causal prefix (causal but
        memory-unbounded, an upper reference for the streaming row), scored as
        ``stream_online_fullfuse`` on the same targets/schedule as stream_online."""
        idxs = targets_by_count.get(count_ingested, [])
        if not idxs:
            return
        ref = count_ingested - 1
        frames = [(f, ft.float()) for f, ft in ff_frames[:count_ingested]]
        render_fields, _ = build_online_set(
            refine_head, frames, None, None,
            camera_w2c=w2c_from_c2w(input_c2w_s[0, ref]),
            camera_K=input_k[0, ref], hw=(height, width),
            t_ref=float(input_t[0, ref]), cam_pos=input_c2w_s[0, ref, :3, 3])
        if render_fields is None:
            return
        e1_set = fields_to_gaussians(render_fields)
        for begin in range(0, len(idxs), args.render_chunk):
            sub = idxs[begin:begin + args.render_chunk]
            with StepTimer(device) as t_r:
                rendered = render_target_indices(sub, override_set=e1_set,
                                                 floor=floor_on)
            render_events.append((t_r.ms, len(sub)))
            score_targets("stream_online_fullfuse", sub, rendered)

    # ---- anchor Gaussians (the anchor encode ran above, before the scale fit) ----
    feats0 = None
    with StepTimer(device) as t_pred:
        if cfz:
            g0, src0 = predictor({"depth": depth, "gaussian_params": raw},
                                 input_c2w_s[:, :n_anchor].to(device), input_k[:, :n_anchor].to(device),
                                 input_t[:, :n_anchor].to(device), (height, width),
                                 depth_scale=1.0, return_source_ids=True)
            # per-Gaussian backbone evidence: sample each anchor frame's fused DPT map
            # at the magic-selected source pixels (frame-major rows).
            g_pf0 = g0.means.shape[1] // n_anchor
            feats0 = torch.cat([
                gather_frame_features(fused[0, f],
                                      src0[0, f * g_pf0:(f + 1) * g_pf0, 1:],
                                      (height, width))
                for f in range(n_anchor)])
        else:
            g0 = predictor({"depth": depth, "gaussian_params": raw},
                           input_c2w_s[:, :n_anchor].to(device), input_k[:, :n_anchor].to(device),
                           input_t[:, :n_anchor].to(device), (height, width), depth_scale=1.0,
                           pixel_colors=(a_img if args.pixel_color else None))
    if replay is not None:
        replay.append(g0, n_anchor)   # original anchor emissions, pre-merge
    frame_counts_live.extend([g0.means.shape[1] // n_anchor] * n_anchor)
    frame_ids.extend(range(n_anchor))
    if args.online_polish_iters > 0:
        for i in range(n_anchor):
            view_buf.append({"image": images[0, i], "c2w": input_c2w_s[0, i],
                             "intr_norm": normalize_intrinsics(
                                 input_k[:, i:i + 1], (height, width)),
                             "t": float(input_t[0, i])})

    if args.exposure_fit:
        # Causal per-clip exposure fit (anchor probes only): anchor frames 2..n_anchor-1
        # rendered from their strictly-earlier anchor prefixes, pooled robust affine
        # toward the input RGB, applied to every scored render below.
        exp_probe = list(range(2, n_anchor))
        if not exp_probe:
            raise ValueError("--exposure_fit needs anchor_frames >= 3")
        with StepTimer(device) as t_exp:
            pidx = torch.as_tensor(exp_probe, dtype=torch.long, device=device)
            intr_a = normalize_intrinsics(input_k[:, :n_anchor].to(device), (height, width))
            probe_render = renderer(
                g0, input_c2w_s[:, pidx.to(device)].to(device),
                intr_a[:, pidx], input_t[:, pidx.to(device)].to(device),
                (height, width),
                prefix_counts=pidx[None] * (g0.means.shape[1] // n_anchor))["color"][0]
            exposure_gain, exposure_bias = fit_exposure_probe(
                probe_render, a_img[0, pidx])
        exposure_info = {"gain": [round(float(v), 5) for v in exposure_gain],
                         "bias": [round(float(v), 5) for v in exposure_bias],
                         "probe_anchor_indices": exp_probe,
                         "fit_ms": round(t_exp.ms, 1)}
        print(f"[stream] {clip_key} exposure fit (anchor-only): "
              f"gain={[round(float(v), 3) for v in exposure_gain]} "
              f"bias={[round(float(v), 3) for v in exposure_bias]}", flush=True)

    with StepTimer(device) as t_merge:
        if hyb:
            # the anchor seeds the map with the entry sigma_t floor
            n_new = manager.append(g0, min_sigma=args.entry_sigma_floor)
        elif cfz:
            # anchor seeds the refined map through the SAME learned pass every later
            # frame takes (deposit -> attend -> residual decode); t_ref = the last
            # anchor time, camera = the last anchor frame's position.
            cf_stats0 = rm.integrate(
                {f: getattr(g0, f)[0] for f in _G_FIELDS}, feats0,
                t_ref=float(input_t[0, n_anchor - 1]),
                cam_pos=input_c2w_s[0, n_anchor - 1, :3, 3])
            n_new = cf_stats0["n_refined"]
        elif tfz:
            # the anchor seeds fresh native tracks (per-row emission times; no sigma-floor
            # mutation, so anchor-period online renders keep the original lifespans)
            n_new = tf.seed_native(g0, input_t[0, :n_anchor])
        else:
            n_new = store.append(g0)
    del outs, depth, raw
    fused = None
    stats0 = MergeStats(n_spawned=n_new)
    if ff_on:
        # full-prefix storage: per-frame original anchor emissions + features
        # (frame-major slices)
        g_pf0 = g0.means.shape[1] // n_anchor
        for f in range(n_anchor):
            ff_frames.append((
                {fd: getattr(g0, fd)[0, f * g_pf0:(f + 1) * g_pf0] for fd in _G_FIELDS},
                feats0[f * g_pf0:(f + 1) * g_pf0].to(torch.bfloat16)))
    # --anchor_native_online: the map's entry-sigma floor mutates the anchor Gaussians'
    # lifespans, so render the anchor-period targets from the original emissions instead.
    if (hyb or cfz) and args.anchor_native_online:
        anchor_override = g0
    elif fused_on:
        # fused online render at the anchor count: hot is empty, so this is the refined
        # anchor map through the shared constructor (map passthrough).
        anchor_override = build_fused_online_set(n_anchor - 1)
    else:
        anchor_override = None
    render_ms = render_score_online(n_anchor, override_set=anchor_override)
    if demo_enabled:
        for begin in range(0, n_anchor, args.render_chunk):
            sub = list(range(begin, min(begin + args.render_chunk, n_anchor)))
            with StepTimer(device) as t_demo:
                reconstructed = render_input_indices(
                    sub, override_set=anchor_override, floor=floor_on)
            demo_render_ms.append(t_demo.ms)
            dump_input_recon(sub, reconstructed)
    if ff_on:
        render_score_fullfuse(n_anchor)
    del g0, feats0, anchor_override
    enc_ms_all.append(t_enc.ms)
    pred_ms_all.append(t_pred.ms)
    merge_ms_all.append(t_merge.ms)
    anchor_row = {"clip": clip_key, "merge": args.merge, "frame": n_anchor - 1,
                  "anchor": True, "encode_ms": round(t_enc.ms, 1),
                  "predict_ms": round(t_pred.ms, 1), "merge_ms": round(t_merge.ms, 1),
                  "render_ms": round(render_ms, 1), "n_live": n_live(),
                  "n_archived": n_archived(), "kv_cache_bytes": kv_cache_bytes(enc.cache),
                  **dataclasses.asdict(stats0)}
    log_row(anchor_row)

    # ---- per-frame ingest of I_{n_anchor}..I_{63} ----
    for j in range(n_anchor, num_inputs):
        img_j = images[:, j:j + 1].to(device)                                # (1,1,3,H,W)
        c2w_j = input_c2w_s[:, j:j + 1].to(device)                           # (1,1,4,4)
        k_j = input_k[:, j:j + 1].to(device)                                 # (1,1,3,3) pixels
        ts_j = input_t[:, j:j + 1].to(device)                                # (1,1)
        t_now = float(ts_j[0, 0])
        gt_j = img_j[0, 0]

        fb = None
        err_map = depth_exp = None
        if hyb:
            # pre-ingest map render: back tier of the composite and the evidence source
            # for refresh/renewal (map only)
            intr_norm_j = normalize_intrinsics(k_j, (height, width))
            if manager.num_live > 0:
                out = renderer(manager.snapshot(), c2w_j, intr_norm_j, ts_j,
                               (height, width))
                map_img = out["color"][0, 0].clamp(0, 1)
                alpha = out["alpha"][0, 0, 0]
                map_dep = out["depth"].reshape(-1, height, width)[0]
            else:
                map_img = torch.ones_like(gt_j)
                alpha = torch.zeros(height, width, device=device)
                map_dep = torch.zeros(height, width, device=device)
            pred_img = map_img
            if hot.num_live > 0:
                hout = renderer(hot.snapshot(), c2w_j, intr_norm_j, ts_j, (height, width))
                pred_img = composite_hot_over_map(
                    hout["color"][0].clamp(0, 1), hout["alpha"][0][:, 0],
                    map_img[None])[0]
            # exposure-aligned error, used for gating only
            err_src = map_img
            if not args.no_exposure_align:
                exp_a, exp_b = fit_exposure(map_img, gt_j, alpha > 0.5)
                if exp_a != 1.0 or exp_b != 0.0:
                    err_src = (exp_a * map_img + exp_b).clamp(0, 1)
            err_map = (err_src - gt_j).abs().mean(0)
            # occlusion reference: expected depth of the current map render
            depth_exp = torch.where(alpha > 0.5, map_dep / alpha.clamp_min(1e-6),
                                    torch.full_like(map_dep, float("inf")))
            if use_feedback:
                # composite render + raw map alpha = the training feedback definition
                from memento.models.aggregator import assemble_feedback
                fb = assemble_feedback(pred_img[None, None], alpha[None, None, None],
                                       img_j)
        # merge none: feedback stays None, so the encoder substitutes the empty-map
        # default for feedback-trained checkpoints, matching the batch path's
        # empty_feedback (required for the online == batch-causal equivalence).

        with StepTimer(device) as t_enc:
            with amp_ctx():
                outs, pts, is_kf = enc.step(img_j, feedback=fb)
            with fp32_ctx():
                if cfz:
                    depth, raw, fused_j = run_heads(model, outs, pts, img_j,
                                                    return_fused=True)
                else:
                    depth, raw = run_heads(model, outs, pts, img_j)
        feats_j = None
        with StepTimer(device) as t_pred:
            if cfz:
                new_g, src_j = predictor({"depth": depth, "gaussian_params": raw},
                                         c2w_j, k_j, ts_j, (height, width),
                                         depth_scale=1.0, return_source_ids=True)
                feats_j = gather_frame_features(fused_j[0, 0], src_j[0, :, 1:],
                                                (height, width))
                del fused_j
            else:
                new_g = predictor({"depth": depth, "gaussian_params": raw},
                                  c2w_j, k_j, ts_j, (height, width), depth_scale=1.0,
                                  pixel_colors=(img_j if args.pixel_color
                                                else None))
        del outs, depth, raw
        if replay is not None:
            # original decoded emission, archived before any merge gating/mutation:
            # exactly the Gaussians the merge-none path would accumulate
            replay.append(new_g, 1)

        frame_counts_live.append(new_g.means.shape[1])
        frame_ids.append(j)
        if args.online_polish_iters > 0:
            view_buf.append({"image": gt_j, "c2w": c2w_j[0, 0],
                             "intr_norm": normalize_intrinsics(k_j, (height, width)),
                             "t": t_now})

        stats = MergeStats()
        opt_stats: dict = {}
        tf_stats: dict | None = None
        with StepTimer(device) as t_merge:
            if hyb:
                # ---- hybrid two-tier step ----
                aged = hot.push(new_g, gt_j, c2w_j[0, 0], k_j[0, 0], t_now)
                hot_ids.append(j)
                if aged is not None:
                    hot_ids.popleft()
                if manager.num_live > 0:
                    (stats.n_refreshed, stats.n_contradicted,
                     stats.n_demoted) = manager.refresh(
                        t_now, w2c_from_c2w(c2w_j[0, 0]), k_j[0, 0], err_map,
                        (height, width), depth_map=depth_exp, stats=stats)
                if aged is not None:
                    n_total = aged["fields"]["means"].shape[0]
                    if manager.num_live > 0:
                        # hindsight spawn gate at the aged frame's own view
                        a_intr = normalize_intrinsics(aged["K_px"][None, None],
                                                      (height, width))
                        a_ts = torch.tensor([[aged["t"]]], device=device)
                        m_out = renderer(manager.snapshot(), aged["c2w"][None, None],
                                         a_intr, a_ts, (height, width))
                        m_img = m_out["color"][0, 0].clamp(0, 1)
                        m_alpha = m_out["alpha"][0, 0, 0]
                        src = m_img
                        if not args.no_exposure_align:
                            aa, bb = fit_exposure(m_img, aged["image"], m_alpha > 0.5)
                            if aa != 1.0 or bb != 0.0:
                                src = (aa * m_img + bb).clamp(0, 1)
                        err_j = (src - aged["image"]).abs().mean(0)
                        keep_j = ((err_j > args.spawn_err_thresh)
                                  | (m_alpha < args.spawn_alpha_thresh))
                        # gradient spawn signal accumulated by test-time map refinement
                        ga = manager.g.get("grad_accum")
                        if (args.grad_spawn_topq > 0 and ga is not None
                                and float(ga.max()) > 0):
                            hi = ga >= torch.quantile(ga, 1.0 - args.grad_spawn_topq)
                            if bool(hi.any()):
                                w2c_a = w2c_from_c2w(aged["c2w"])
                                dt_a = float(aged["t"]) - manager.g["t"][hi]
                                mu_a = advect_means(manager.g["means"][hi],
                                                    manager.g["ms3"][hi], dt_a)
                                cam_a = mu_a @ w2c_a[:3, :3].T + w2c_a[:3, 3]
                                z_a = cam_a[:, 2].clamp_min(1e-6)
                                u_a = (cam_a[:, 0] * aged["K_px"][0, 0] / z_a
                                       + aged["K_px"][0, 2]).round().long()
                                v_a = (cam_a[:, 1] * aged["K_px"][1, 1] / z_a
                                       + aged["K_px"][1, 2]).round().long()
                                ok_a = ((cam_a[:, 2] > 0.05) & (u_a >= 0)
                                        & (u_a < width) & (v_a >= 0) & (v_a < height))
                                keep_j[v_a[ok_a], u_a[ok_a]] = True
                    else:
                        keep_j = torch.ones(height, width, dtype=torch.bool,
                                            device=device)
                    gated_f = gate_by_projection(aged["fields"],
                                                 w2c_from_c2w(aged["c2w"]),
                                                 aged["K_px"], keep_j, (height, width))
                    if gated_f["means"].shape[0] > 0:
                        stats.n_spawned = manager.append(
                            fields_to_gaussians(gated_f),
                            min_sigma=args.entry_sigma_floor)
                    stats.n_dropped_doa = n_total - stats.n_spawned
                manager.prune(t_now, stats)
                # test-time map refinement after merge/prune
                if (args.micro_opt_iters > 0 and manager.num_live > 0 and hot.frames):
                    step_v = max(1, len(hot.frames) // args.micro_opt_views)
                    views = [{"image": fr["image"], "c2w": fr["c2w"],
                              "intr_norm": normalize_intrinsics(
                                  fr["K_px"][None, None], (height, width)),
                              "t": fr["t"]}
                             for fr in list(hot.frames)[::step_v]]
                    opt_stats = micro_opt_map(
                        manager, renderer, views, args.micro_opt_iters,
                        args.micro_opt_lr, (height, width),
                        means_lr=args.micro_opt_means_lr,
                        track_grad=args.grad_spawn_topq > 0)
            elif cfz:
                # ---- causalfuse step: hot tier unchanged; the aged frame's full
                # original emission + its backbone features run one learned
                # deposit->attend->refine pass at the aged frame's own time (as in
                # training). The multi-view error gate zeroes the fusion weight of map
                # entries the hot window contradicts.
                aged = hot.push(new_g, gt_j, c2w_j[0, 0], k_j[0, 0], t_now,
                                aux={"feat": feats_j})
                hot_ids.append(j)
                if aged is not None:
                    hot_ids.popleft()
                    gate = causalfuse_gate(
                        rm, list(hot.frames), renderer, args.fuse_gate_views,
                        args.fuse_gate_err, (height, width), args.no_exposure_align)
                    cf_stats = rm.integrate(
                        aged["fields"], aged["aux"]["feat"],
                        t_ref=float(aged["t"]), cam_pos=aged["c2w"][:3, 3],
                        gate=gate)
                    stats.n_spawned = cf_stats["n_refined"]
                    stats.n_dropped_doa = cf_stats["n_dropped"]
                    stats.n_budget_evicted = cf_stats["n_evicted"]
                    stats.n_superseded = cf_stats["n_consumed"]
                    if gate is not None:
                        stats.n_contradicted = int((gate == 0).sum())
            elif tfz:
                # ---- track-fusion step: hot tier unchanged; the aged frame's full
                # original emission is associated + merged in closed form. No refresh,
                # no renewal, no sigma floor.
                aged = hot.push(new_g, gt_j, c2w_j[0, 0], k_j[0, 0], t_now)
                hot_ids.append(j)
                if aged is not None:
                    hot_ids.popleft()
                    tf_stats = tf.integrate(
                        fields_to_gaussians(aged["fields"]), aged["image"],
                        aged["c2w"], aged["K_px"],
                        normalize_intrinsics(aged["K_px"][None, None],
                                             (height, width)),
                        float(aged["t"]), renderer, (height, width),
                        exposure_fit=(None if args.no_exposure_align else fit_exposure))
                    stats.n_spawned = tf_stats["n_spawned"]
                    stats.n_budget_evicted = tf_stats["n_evicted"]
                # optional periodic cross-time refinement (default off): views are
                # sampled across all ingested inputs so the objective matches the anytime
                # query rather than only the recent views. Causal: only frames 0..j are
                # sampled.
                if (args.trackfuse_opt_every > 0 and tf.num_live > 0
                        and (j - n_anchor + 1) % args.trackfuse_opt_every == 0):
                    picks = torch.linspace(0, j, args.trackfuse_opt_views).round()
                    views = [{"image": images[0, int(i)],
                              "c2w": input_c2w_s[0, int(i)],
                              "intr_norm": normalize_intrinsics(
                                  input_k[:, int(i):int(i) + 1], (height, width)),
                              "t": float(input_t[0, int(i)])}
                             for i in picks.tolist()]
                    opt_stats = polish_recent_emissions(
                        tf.fields, None, renderer, views,
                        args.trackfuse_opt_iters, args.trackfuse_opt_lr,
                        (height, width))
                    if opt_stats:
                        tf.sync_optimized_appearance()
            else:
                stats.n_spawned = store.append(new_g)
        del new_g

        # ---- online polish: refine the recent emissions against buffered input
        # views, then propagate into the live structures + the replay archive ----
        polish_ms = 0.0
        polish_stats: dict = {}
        if args.online_polish_iters > 0 and view_buf:
            with StepTimer(device) as t_pol:
                stride = max(1, len(view_buf) // args.online_polish_views)
                views = list(view_buf)[::stride][:args.online_polish_views]
                if two_tier:
                    if hot.frames:
                        opt = {f: torch.cat([fr["fields"][f] for fr in hot.frames])
                               for f in _G_FIELDS}
                        map_snap = map_snapshot()
                        if map_snap is not None:
                            map_cache = [
                                renderer(map_snap, vw["c2w"][None, None],
                                         vw["intr_norm"],
                                         torch.as_tensor([[vw["t"]]], device=device,
                                                         dtype=torch.float32),
                                         (height, width)
                                         )["color"][0, 0].clamp(0, 1).detach()
                                for vw in views]
                        else:
                            map_cache = [torch.ones(3, height, width,
                                                    device=device)] * len(views)
                        polish_stats = polish_recent_emissions(
                            opt, None, renderer, views, args.online_polish_iters,
                            args.online_polish_lr, (height, width),
                            map_cache=map_cache)
                        if polish_stats:
                            off = 0
                            for fi, fr in enumerate(hot.frames):
                                n = fr["fields"]["means"].shape[0]
                                fr["fields"]["colors"] = opt["colors"][off:off + n]
                                fr["fields"]["opacities"] = (
                                    opt["opacities"][off:off + n])
                                if replay is not None:
                                    replay.update_frame(
                                        hot_ids[fi],
                                        {"colors": fr["fields"]["colors"],
                                         "opacities": fr["fields"]["opacities"]})
                                off += n
                else:
                    k_frames = min(args.online_polish_frames, len(frame_counts_live))
                    n_tail = sum(frame_counts_live[-k_frames:])
                    r0 = store.num_live - n_tail
                    opt = {f: store.fields[f][r0:] for f in _G_FIELDS}
                    frozen = ({f: store.fields[f][:r0] for f in _G_FIELDS}
                              if r0 > 0 else None)
                    polish_stats = polish_recent_emissions(
                        opt, frozen, renderer, views, args.online_polish_iters,
                        args.online_polish_lr, (height, width))
                    if polish_stats:
                        store.fields["colors"][r0:] = opt["colors"]
                        store.fields["opacities"][r0:] = opt["opacities"]
                        if replay is not None:
                            off = r0
                            for fid, cnt in zip(frame_ids[-k_frames:],
                                                frame_counts_live[-k_frames:]):
                                replay.update_frame(
                                    fid,
                                    {"colors": store.fields["colors"][off:off + cnt],
                                     "opacities": store.fields["opacities"][
                                         off:off + cnt]})
                                off += cnt
            polish_ms = t_pol.ms
            polish_ms_all.append(polish_ms)


        if ff_on:
            # full-prefix storage: the hot entry holds this frame's original fields; the
            # tuple keeps them alive past hot eviction. feats stored bf16 (whole-clip
            # memory budget).
            ff_frames.append((hot.frames[-1]["fields"],
                              feats_j.to(torch.bfloat16)))
        fuse_ms = 0.0
        online_override = None
        if fused_on:
            # rebuild the transient fused render set (raw recent k | fused hot | map
            # rest): the per-frame cost of serving the head at the current time
            with StepTimer(device) as t_fuse:
                online_override = build_fused_online_set(j)
            fuse_ms = t_fuse.ms
        render_ms = render_score_online(j + 1, override_set=online_override)
        if demo_enabled:
            with StepTimer(device) as t_demo:
                reconstructed = render_input_indices(
                    [j], override_set=online_override, floor=floor_on)
            demo_render_ms.append(t_demo.ms)
            dump_input_recon([j], reconstructed)
        if ff_on:
            render_score_fullfuse(j + 1)
        online_override = None
        enc_ms_all.append(t_enc.ms)
        pred_ms_all.append(t_pred.ms)
        merge_ms_all.append(t_merge.ms)
        row = {"clip": clip_key, "merge": args.merge, "frame": j,
               "keyframe": bool(is_kf), "encode_ms": round(t_enc.ms, 1),
               "predict_ms": round(t_pred.ms, 1), "merge_ms": round(t_merge.ms, 1),
               "render_ms": round(render_ms, 1), "n_live": n_live(),
               "n_archived": n_archived(),
               "kv_cache_bytes": kv_cache_bytes(enc.cache),
               **dataclasses.asdict(stats)}
        if fused_on:
            row["fuse_ms"] = round(fuse_ms, 1)
            row["online_active"] = online_stats_last.get("n_active", 0)
            row["online_unfused"] = online_stats_last.get("n_unfused", 0)
            row["online_map_rest"] = online_stats_last.get("n_map_rest", 0)
        if two_tier:
            row["n_hot"] = hot.num_live
            if opt_stats:
                row["opt_loss"] = round(
                    opt_stats.get("opt_loss", opt_stats.get("polish_loss", 0.0)), 5)
        if tfz and tf_stats is not None:
            row["tf_matched"] = tf_stats["n_matched"]
            row["tf_fused"] = tf_stats["n_fused"]
            row["tf_tiled"] = tf_stats["n_tiled"]
            row["tf_vetoed"] = tf_stats.get("n_vetoed", 0)
            row["tf_collapsed"] = tf_stats.get("n_collapsed", 0)
            row["tf_consolidated"] = tf_stats.get("n_consolidated", 0)
            row["tf_tracks"] = tf.num_tracks
        if polish_stats:
            row["polish_ms"] = round(polish_ms, 1)
            row["polish_loss"] = round(polish_stats.get("polish_loss", 0.0), 5)
        log_row(row)

    # ---- anytime pass(es): all targets at their historical timestamps ----
    if final_state_on:
        # stream_anytime: everything from the final state (archive included)
        final_hot = hot.snapshot() if two_tier else None
        for begin in range(0, num_targets, args.render_chunk):
            sub = list(range(begin, min(begin + args.render_chunk, num_targets)))
            with StepTimer(device) as t_r:
                rendered = render_target_indices(sub, include_archive=True,
                                                 final_hot=final_hot)
            render_events.append((t_r.ms, len(sub)))
            score_targets("stream_anytime", sub, rendered)

    if replay is not None:
        # stream_anytime_replay: each target renders from the archive prefix visible at
        # its timestamp (the same searchsorted + anchor-clamp schedule stream_online
        # used, vis_list), so historical-time replay reproduces online quality by
        # construction instead of replaying a mutated final map. Archive blocks are
        # staged to the GPU incrementally as the prefix grows (frame-major); per-view
        # trimming happens inside the renderer via prefix_counts.
        order = sorted(range(num_targets), key=lambda j: (int(vis_list[j]), j))
        staged: list[dict[str, torch.Tensor]] = []
        staged_frames = 0
        next_block = 0
        replay_gs = None
        for begin in range(0, num_targets, args.render_chunk):
            sub = order[begin:begin + args.render_chunk]
            need = max(int(vis_list[j]) for j in sub)
            while staged_frames < need and next_block < len(replay.blocks):
                blk = replay.blocks[next_block]
                staged.append({f: t.to(device) for f, t in blk.items()})
                staged_frames += replay.block_frames[next_block]
                next_block += 1
                replay_gs = None
            if replay_gs is None:
                replay_gs = fields_to_gaussians(
                    {f: torch.cat([p[f] for p in staged]) for f in _G_FIELDS})
            idx = torch.as_tensor(sub, dtype=torch.long, device=device)
            counts = torch.tensor(
                [[replay.prefix_gaussians(int(vis_list[j])) for j in sub]],
                dtype=torch.long, device=device)
            with StepTimer(device) as t_r:
                rendered = renderer(replay_gs, target_c2w_s[:, idx], target_k[:, idx],
                                    target_t[:, idx], (height, width),
                                    prefix_counts=counts)["color"][0]
            render_events.append((t_r.ms, len(sub)))
            score_targets("stream_anytime_replay", sub, rendered)
        del staged, replay_gs
        if args.merge == "none" and args.online_polish_iters == 0:
            # By construction stream_anytime_replay == stream_online under --merge none:
            # identical fp32 tensors in identical frame-major order through the same
            # renderer (prefix_counts slices [:n]). Enforce it: a mismatch is a bug in
            # the archive or the prefix schedule, not noise (the tolerance covers only
            # PNG8-level pixel flips, orders of magnitude below any real defect).
            # Skipped when the online polish is active: the archive then holds each
            # frame's latest polished state, while online targets rendered from the
            # state at that time, so the identity intentionally no longer holds.
            online_by_j = {r["target_index"]: r["psnr"] for r in records
                           if r["mode"] == "stream_online"}
            replay_by_j = {r["target_index"]: r["psnr"] for r in records
                           if r["mode"] == "stream_anytime_replay"}
            worst = max(abs(replay_by_j[j] - online_by_j[j]) for j in replay_by_j)
            # 2DGS re-derives its tile-intersection list per rasterization and that list is
            # not bit-reproducible (the same drift that trips torch.utils.checkpoint's
            # metadata guard when training with 2DGS). Replay re-renders, so it inherits
            # that jitter (~1e-4 dB vs ~1e-5 for 3DGS). Give 2DGS a 10x band, still orders
            # of magnitude below a real archive/schedule defect, which shows up as whole dB.
            tol = 1e-3 if args.renderer == "2dgs" else 1e-4
            if worst > tol:
                raise RuntimeError(
                    f"{clip_key}: stream_anytime_replay != stream_online under "
                    f"--merge none (max |dPSNR| = {worst:.6f} dB); the replay archive or "
                    "prefix schedule is buggy")
            print(f"[stream] {clip_key} replay == online check OK "
                  f"(max |dPSNR| = {worst:.2e} dB)", flush=True)

    total_render_ms = sum(ms for ms, _ in render_events)
    total_rendered = sum(n for _, n in render_events)
    mean_render = total_render_ms / max(1, total_rendered)
    system = {
        "merge": args.merge,
        "s_anchor": scale_value,
        "frames_ingested": num_inputs,
        "targets_scored": num_targets,
        "peak_cuda_bytes": int(torch.cuda.max_memory_allocated(device)) if cuda else None,
        "mean_encode_ms": round(statistics.fmean(enc_ms_all), 2),
        "mean_predict_ms": round(statistics.fmean(pred_ms_all), 2),
        "mean_merge_ms": round(statistics.fmean(merge_ms_all), 2),
        "mean_render_ms_per_target": round(mean_render, 2),
        "implied_render_fps": round(1000.0 / mean_render, 2) if mean_render > 0 else None,
        "final_live": n_live(),
        "final_archived": n_archived(),
        "final_kv_cache_bytes": kv_cache_bytes(enc.cache),
    }
    if demo_render_ms:
        system["demo_input_reconstruction"] = {
            "frames": num_inputs,
            "mean_render_ms": round(statistics.fmean(demo_render_ms), 2),
            "directory": str(demo_pred_dir),
            "scored": False,
        }
    system["anytime_source"] = args.anytime_source
    if fit_info is not None:
        system["anchor_scale_fit"] = fit_info
    if exposure_info is not None:
        system["exposure_fit"] = exposure_info
    if polish_ms_all:
        system["mean_polish_ms"] = round(statistics.fmean(polish_ms_all), 2)
        system["online_polish"] = {"iters": args.online_polish_iters,
                                   "frames": args.online_polish_frames,
                                   "views": args.online_polish_views,
                                   "lr": args.online_polish_lr}
    if replay is not None:
        system["replay_archive"] = {
            "frames": replay.num_frames,
            "gaussians": replay.num_gaussians,
            "cpu_bytes": replay.nbytes,
        }
    if hyb:
        system["hot"] = {"frames": args.hot_frames,
                         "entry_sigma_floor": args.entry_sigma_floor,
                         "n_hot_final": hot.num_live}
    if tfz:
        system["hot"] = {"frames": args.hot_frames, "n_hot_final": hot.num_live}
        system["trackfuse"] = {
            "final_live": tf.num_live,
            "final_total_live": tf.num_live + hot.num_live,
            "tracks": tf.num_tracks,
            "opt_every": args.trackfuse_opt_every,
        }
    if cfz:
        system["hot"] = {"frames": args.hot_frames, "n_hot_final": hot.num_live}
        system["causalfuse"] = {
            "refine_head": args.refine_head,
            "final_live": rm.num_live,
            "final_total_live": rm.num_live + hot.num_live,
            "fine_cell": refine_head.cfg.fine_cell,
            "gate_views": args.fuse_gate_views,
            "gate_err": args.fuse_gate_err,
            "online_render": args.online_render,
            "fullfuse_online": args.fullfuse_online,
            "online_geometry": {
                "px": refine_head.cfg.online_px,
                "disp_bins": refine_head.cfg.online_disp_bins,
                "margin": refine_head.cfg.online_margin,
                "raw_recent": refine_head.cfg.online_raw_recent,
            } if (fused_on or ff_on) else None,
        }
    n_modes = 1 + int(final_state_on) + int(replay is not None)
    print(f"[stream] {clip_key} merge={args.merge}: {num_targets} targets x "
          f"{n_modes} modes, live={n_live()} archived={n_archived()} "
          f"render {system['mean_render_ms_per_target']} ms/target", flush=True)
    return records, system


# --------------------------------------------------------------------------------- CLI


def build_parser() -> argparse.ArgumentParser:
    parser = InferenceArgumentParser(description=__doc__)
    # ---- shared flags: names and defaults match memento.evaluation.harness.parse_args ----
    parser.add_argument("--base_ckpt", default="checkpoints/vggt_omega_1b_512.pt")
    parser.add_argument("--head_ckpt", default="outputs/recipe/04_init_flow/ckpt/step_010000.pt")
    parser.add_argument("--data_root", default="data/4dgt_eval")
    parser.add_argument("--dycheck_source_root", default="iphone")
    parser.add_argument("--cache_root", default="cache/4dgt_eval")
    parser.add_argument("--output", default="outputs/streaming_eval")
    parser.add_argument("--pixel_color", action="store_true",
                        help="decode colour as source pixel + predicted residual instead "
                             "of an absolute sigmoid; required for residual-colour "
                             "checkpoints")
    parser.add_argument("--dump_renders", action="store_true",
                        help="write EVERY scored render + its GT + a contact sheet under "
                             "<output>/{renders,gt,compare}, the layout every baseline "
                             "evaluator shares (memento/evaluation/viz.py)")
    parser.add_argument("--dump_demo_frames", action="store_true",
                        help="also render every ingested input view (qualitative only) "
                             "and save it together with one selected target mode on the "
                             "native frame-index grid under <output>/demo_frames. Input "
                             "reconstructions never enter metrics")
    parser.add_argument("--demo_mode", default="stream_online",
                        choices=("stream_online", "stream_anytime",
                                 "stream_anytime_replay"),
                        help="target prediction mode paired with input reconstructions "
                             "under --dump_demo_frames")
    parser.add_argument("--demo_frame_root", default="",
                        help="optional root for --dump_demo_frames; default is "
                             "<output>/demo_frames")
    parser.add_argument("--save_viz", action="store_true",
                        help="dump pred/gt PNGs (post exposure-fit + png8, i.e. exactly "
                             "what the metrics score) for qualitative figures")
    parser.add_argument("--viz_frames", type=int, default=3,
                        help="how many targets per clip to dump under --save_viz")
    parser.add_argument("--viz_mode", default="stream_online",
                        help="which render mode --save_viz captures")
    parser.add_argument("--datasets", nargs="+", choices=("tum", "dycheck"),
                        default=("tum", "dycheck"))
    parser.add_argument("--only", nargs="*", default=())
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--image_size", type=int, default=None,
                        help="diagnostic fixed square size; default preserves the native FOV")
    parser.add_argument("--nominal_size", type=int, default=504,
                        help="4DGT's nominal square pixel budget (input_image_res), applied at "
                             "full field of view")
    parser.add_argument("--anchor_frames", type=int, default=8)
    parser.add_argument("--window", type=int, default=56)
    parser.add_argument("--target_lookahead", type=int, default=0,
                        help="admit N inputs from AFTER the target's time into its render "
                             "prefix. 0 (default) = the causal protocol, one-frame "
                             "EXTRAPOLATION. 1 = INTERPOLATION: target 3 renders from "
                             "inputs 0,2,4 (a neighbour on each side). Encoder mask "
                             "untouched -- this is not a bidirectional re-encode.")
    parser.add_argument("--prefix_quantize", type=int, default=0,
                        help="floor online visible counts to a multiple of N before the "
                             "anchor clamp (0 = exact), matching the causal-prefix schedule "
                             "of memento.evaluation.harness.causal_prefix_frames")
    parser.add_argument("--render_chunk", type=int, default=8)
    parser.add_argument("--renderer", choices=("3dgs", "2dgs"), default="3dgs",
                        help="spatial rasterizer; must match checkpoint metadata")
    parser.add_argument("--anchor_scale_source", choices=("teacher", "student"),
                        default="teacher",
                        help="anchor-depth source; must match checkpoint metadata")
    parser.add_argument("--allow_legacy_contract_override", action="store_true",
                        help="plumbing only: allow a metadata-free legacy checkpoint through "
                             "an explicitly different runtime contract")
    parser.add_argument("--anchor_scale_mult", type=float, default=1.0,
                        help="multiply the selected-source anchor scale by this factor "
                             "(diagnostic scale-sensitivity sweeps; 1.0 = no change); "
                             "records carry the effective s_anchor")
    parser.add_argument("--anchor_scale_fit", action="store_true",
                        help="causal anchor-scale fit: probes only the "
                             "anchor frames (2..anchor_frames-1, each rendered from its "
                             "strictly-earlier anchor prefix). Never reads target "
                             "frames. Mutually exclusive with a non-1.0 "
                             "--anchor_scale_mult")
    parser.add_argument("--exposure_fit", action="store_true",
                        help="causal per-clip exposure fit from anchor probes "
                             "only (frames 2..anchor-1 rendered from their strictly-"
                             "earlier anchor prefixes), pooled robust affine toward the "
                             "input RGB, applied to every scored render (online, anytime, "
                             "replay). Never reads target GT")
    parser.add_argument("--max_targets_per_group", type=int, default=0,
                        help="diagnostic only: cap the time-target group; 0 = all targets")
    parser.add_argument("--lpips", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--lpips_both", action="store_true",
                        help="score every frame with BOTH the alex and vgg LPIPS nets "
                             "(records get lpips_alex + lpips_vgg); --lpips_net then "
                             "only selects which one the legacy 'lpips' key mirrors")
    parser.add_argument("--lpips_net", choices=("vgg", "alex"), default="alex",
                        help="LPIPS backbone mirrored by the 'lpips' record key (alex is "
                             "the protocol default)")
    parser.set_defaults(png8_metrics=True)
    parser.add_argument("--overwrite", action="store_true")

    # Gaussian decode contract (same defaults as harness.parse_args); must match the
    # checkpoint's training configuration. A linear duration decode (duration_log off /
    # duration_max 4) silently mis-decodes every lifespan of a log-trained checkpoint.
    parser.add_argument("--ms3_deg", type=int, default=4)
    parser.add_argument("--omega_deg", type=int, default=2)
    parser.add_argument("--gaussian_stride", type=int, default=1)
    parser.add_argument("--magic_num", type=int, default=64)
    parser.add_argument("--magic_patch", type=int, default=16)
    parser.add_argument("--magic_coverage", type=int, default=2)
    parser.add_argument("--duration_max", type=float, default=4000.0)
    parser.add_argument("--duration_log", action=argparse.BooleanOptionalAction,
                        default=True)
    parser.add_argument("--duration_floor", type=float, default=0.06)
    # 2DGS decode and camera-alignment options; these must match the values the
    # checkpoint was trained with.
    parser.add_argument("--align_cameras", action="store_true",
                        help="canonicalise poses to the anchor-block average frame "
                             "(for checkpoints trained with camera alignment)")
    parser.add_argument("--gs_scale_min", type=float, default=0.001)
    parser.add_argument("--gs_scale_max", type=float, default=0.03)
    parser.add_argument("--gs_velocity_max", type=float, default=3.0)
    parser.add_argument("--ms3_downmax_mult", type=float, default=4.0)
    parser.add_argument("--omega_downmax_mult", type=float, default=4.0)
    parser.add_argument("--ms3_clamp", type=float, default=0.0)
    parser.add_argument("--omega_clamp", type=float, default=0.0)
    parser.add_argument("--scale_footprint", action="store_true")
    parser.add_argument("--footprint_mult_min", type=float, default=0.25)
    parser.add_argument("--footprint_mult_max", type=float, default=8.0)
    parser.add_argument("--footprint_cap", type=float, default=0.12)
    parser.add_argument("--static_bit", action="store_true")
    parser.add_argument("--keep_specials", action="store_true")
    # Bounded scene memory (consumed by the shared _load_model; the streaming
    # encoder then derives the ring from the aggregator itself). Negative = AUTO from
    # the checkpoint contract; explicit values are validated against it.
    parser.add_argument("--scene_mem_tokens", type=int, default=-1)
    parser.add_argument("--scene_mem_grid", type=int, default=-1)
    parser.add_argument("--scene_mem_novelty", type=float, default=-1.0)
    parser.add_argument("--full_capture", type=int, default=0,
                        help="diagnostic, not the benchmark protocol: score the whole "
                             "capture per clip, capped at N raw frames (N/2 inputs, N/2 "
                             "targets), starting at frame 0. The fixed protocol scores one "
                             "128-frame window (4.27 s) per capture no matter how long the "
                             "capture is; this tests persistence. Single-camera time "
                             "scope only. 0 = off.")
    parser.add_argument("--long_clip", type=int, default=0,
                        help="diagnostic, not the benchmark protocol: stream N inputs per "
                             "clip instead of 64 (raw window = 2N frames from the same "
                             "start, shifted back if it overruns). The protocol's 64 inputs "
                             "leave the scene-memory ring empty at window 56, so a long "
                             "clip is needed to exercise scene memory. TUM only "
                             "(single-camera time scope). 0 = off.")

    # ---- streaming flags ----
    parser.add_argument("--keyframe_interval", type=int, default=1,
                        help="cache append period; must stay 1 for the online == "
                             "batch-causal equivalence (skip-append changes the context)")
    parser.add_argument("--merge", choices=("none", "hybrid", "trackfuse", "prune", "causalfuse"),
                        default="none",
                        help="none = frame-major append (batch-causal reference); "
                             "hybrid = two-tier hot buffer + persistent map with "
                             "evidence-gated renewal; trackfuse = trajectory-consistent "
                             "track fusion map tier; prune = the trackfuse map tier "
                             "without association; causalfuse = learned fuse-and-refine "
                             "map tier (requires --refine_head)")
    parser.add_argument("--anytime_source", choices=("off", "final_state", "replay", "both"),
                        default="final_state",
                        help="off = score only stream_online; final_state = render "
                             "stream_anytime from the final mutated "
                             "state; replay = mode "
                             "stream_anytime_replay instead: render each target from the "
                             "CPU archive of original pre-merge emissions visible at its "
                             "timestamp (online-quality anytime by construction; ~1 GiB "
                             "fp32 at 64 frames); "
                             "both = compute both anytime modes")
    # hybrid / two-tier options
    parser.add_argument("--hot_frames", type=int, default=16)
    parser.add_argument("--entry_sigma_floor", type=float, default=2.0)
    parser.add_argument("--spawn_err_thresh", type=float, default=0.08)
    parser.add_argument("--spawn_alpha_thresh", type=float, default=0.5)
    parser.add_argument("--refresh_err_thresh", type=float, default=0.10)
    parser.add_argument("--refresh_speed_thresh", type=float, default=0.05)
    parser.add_argument("--renew_mult", type=float, default=2.0)
    parser.add_argument("--renew_cap", type=float, default=600.0)
    parser.add_argument("--contradict_err_thresh", type=float, default=0.35)
    parser.add_argument("--contradict_warmup", type=int, default=5)
    parser.add_argument("--demote_floor", type=float, default=0.3)
    parser.add_argument("--refresh_disp_cap", type=float, default=0.1)
    parser.add_argument("--max_live", type=int, default=4_000_000)
    parser.add_argument("--no_exposure_align", action="store_true")
    # test-time map refinement (hybrid only; default off)
    parser.add_argument("--micro_opt_iters", type=int, default=0)
    parser.add_argument("--micro_opt_lr", type=float, default=5e-3)
    parser.add_argument("--micro_opt_views", type=int, default=4)
    parser.add_argument("--micro_opt_means_lr", type=float, default=0.0)
    parser.add_argument("--grad_spawn_topq", type=float, default=0.0)
    # anchor-period rendering (hybrid / causalfuse; default off)
    parser.add_argument("--anchor_native_online", action="store_true",
                        help="hybrid/causalfuse: render the anchor-period online targets "
                             "(T_0..T_7) from the original anchor emissions instead of the "
                             "map, whose entry-sigma floor mutates anchor lifespans")
    # Track fusion (--merge trackfuse / prune): closed-form temporal state merging. The
    # map tier becomes a track-structured set (association by the model's own motion
    # prediction + pixel-aligned projection; merge = trajectory refit on sufficient
    # statistics or temporal window tiling, chosen by fit residual). No optimization on
    # the critical path; --trackfuse_opt_every enables optional cross-time refinement.
    parser.add_argument("--trackfuse_pos_thresh", type=float, default=0.05)
    parser.add_argument("--trackfuse_color_thresh", type=float, default=0.15)
    parser.add_argument("--trackfuse_depth_thresh", type=float, default=0.1)
    parser.add_argument("--trackfuse_fit_resid", type=float, default=0.02)
    parser.add_argument("--trackfuse_margin", type=float, default=0.15,
                        help="temporal crossfade margin (seconds) added to each "
                             "segment's half-span")
    # Association robustness: probation, veto decay, curvature retention, neighbourhood
    # association, log-scale gate.
    parser.add_argument("--trackfuse_min_obs", type=int, default=3,
                        help="observations required before an irreversible fuse; "
                             "earlier matches tile provisionally with inherited stats")
    parser.add_argument("--trackfuse_veto_decay", type=float, default=0.25,
                        help="sufficient-statistics forgetting factor applied when a "
                             "mature fuse is vetoed by residual; recovery horizon after "
                             "a hard jump = 1 obs at 0.0, 5 at 0.25, "
                             "10 at 0.5")
    parser.add_argument("--trackfuse_curv_span", type=float, default=1.0,
                        help="fused spans up to this many seconds retain the latest "
                             "native deg>=2 translation + angular motion (rebased); "
                             "longer spans zero it")
    parser.add_argument("--trackfuse_px_radius", type=int, default=1,
                        help="pixel neighborhood radius for association (0 = exact "
                             "source-pixel lookup)")
    parser.add_argument("--trackfuse_scale_thresh", type=float, default=1.0,
                        help="log-scale ratio gate for association")
    # Moment-matching consolidation (same-surface N:1 merge; default off).
    # Track fusion handles "the same point across time"; this merges "the same surface
    # across samples" — the within-frame and cross-frame redundancy tracks cannot see.
    parser.add_argument("--consolidate_cell", type=float, default=0.0,
                        help="spatial hash cell size (anchor-scaled world units) for "
                             "the moment-matching merge; 0 = off")
    parser.add_argument("--consolidate_color", type=float, default=0.1,
                        help="color bin width for consolidation clustering")
    parser.add_argument("--consolidate_vmax", type=float, default=0.02,
                        help="quasi-static speed ceiling for consolidation candidates")
    parser.add_argument("--consolidate_scale_max", type=float, default=0.1,
                        help="cap on moment-matched merged scales")
    parser.add_argument("--trackfuse_opt_every", type=int, default=0,
                        help="0 = pure closed-form; K>0 runs the cross-time "
                             "refinement every K ingests (views sampled over all "
                             "ingested frames: the anytime objective, still causal)")
    parser.add_argument("--trackfuse_opt_iters", type=int, default=20)
    parser.add_argument("--trackfuse_opt_views", type=int, default=4)
    parser.add_argument("--trackfuse_opt_lr", type=float, default=5e-3)
    # CausalFuse (--merge causalfuse, experimental): the learned streaming fuse-and-refine
    # map tier. The head checkpoint carries its own architecture config; only the
    # runtime gate is a flag here.
    parser.add_argument("--refine_head", default="",
                        help="CausalFuse head checkpoint (written by "
                             "memento.training.train_causalfuse); required for "
                             "--merge causalfuse. Its stored ms3/omega "
                             "degrees must match the emission checkpoint contract")
    parser.add_argument("--refine_backbone", choices=["auto", "off"], default="auto",
                        help="jointly trained heads only: 'auto' (default) applies the "
                             "fine-tuned backbone/emission params stored in the refine "
                             "checkpoint, reproducing the trained configuration; 'off' "
                             "serves the head on the --head_ckpt backbone (mismatch "
                             "ablation). No-op for frozen-backbone heads, whose "
                             "ck['model'] is empty")
    parser.add_argument("--fuse_gate_views", type=int, default=5,
                        help="hot-window views voting in the multi-view error-aware "
                             "fusion gate (after SplatVoxel); 0 = off")
    parser.add_argument("--fuse_gate_err", type=float, default=0.10,
                        help="3x3-min error bar for a gate vote (a map Gaussian above "
                             "this in > half its visible views deposits at weight 0)")
    # Grid geometry (px/disp-bins/margin/k_raw) is read from the head checkpoint, never
    # from flags, so serving cannot silently diverge from training.
    parser.add_argument("--online_render", choices=("raw", "fused"), default="raw",
                        help="raw = the hot tier renders the raw emissions; fused = the "
                             "transient frustum fuse of the hot window over the map "
                             "(requires a grid-aware head, grid_channels=2)")
    parser.add_argument("--online_floor", choices=("off", "diffuse"), default="off",
                        help="fail-gracefully floor for ONLINE renders (single-set "
                             "paths: fused/fullfuse/merge-none): replace white-hole "
                             "bleed with the render's own alpha-weighted low-frequency "
                             "fill (pyramid 8/32 px; larger holes stay white). No "
                             "training involved; 4DGT's TLoD coarse level is "
                             "the learned analogue")
    parser.add_argument("--fullfuse_online", action="store_true",
                        help="also score stream_online_fullfuse: each target renders "
                             "from a one-shot fuse of its entire causal prefix (causal, "
                             "memory-unbounded). Needs a "
                             "grid-aware head; ~2-4 GB extra GPU memory for retained "
                             "per-frame emissions+features")
    # Online polish of the most recent emissions (all merge modes; default off):
    # 3DGStream-style test-time refinement against buffered input views. It reaches the
    # online render (map-tier --micro_opt_iters only affects anytime). merge none renders
    # the full joint set per iteration, so cost grows with the stream (seconds per frame
    # late in a 64-frame clip at 20 iterations); two-tier modes polish the bounded hot
    # tier against cached map renders (cost similar to map refinement).
    parser.add_argument("--online_polish_iters", type=int, default=0)
    parser.add_argument("--online_polish_frames", type=int, default=16)
    parser.add_argument("--online_polish_views", type=int, default=4)
    parser.add_argument("--online_polish_lr", type=float, default=5e-3)
    return parser


def parse_args():
    parser = build_parser()
    args = parser.parse_args()
    check_anchor_scale_flags(parser, args)
    if args.merge == "causalfuse" and not args.refine_head:
        parser.error("--merge causalfuse requires --refine_head <ckpt>")
    if args.online_render == "fused" and args.merge != "causalfuse":
        parser.error("--online_render fused requires --merge causalfuse")
    if args.fullfuse_online and args.merge != "causalfuse":
        parser.error("--fullfuse_online requires --merge causalfuse")
    return args


def stream_protocol_metadata(args, specs, image_shapes, reference_shapes,
                             mask_files_found, step) -> dict:
    """Batch-harness protocol block plus the streaming-specific configuration."""
    proto = protocol_metadata(args, specs, image_shapes, reference_shapes,
                              mask_files_found, step)
    proto["metric_scopes"] = {
        "official": "camera-0 odd frames (novel-time only; held-out view cameras excluded)",
        "time": "camera-0 odd frames only (== official for this evaluator)",
    }
    modes = ["stream_online"]
    if args.fullfuse_online:
        modes.append("stream_online_fullfuse")
    if args.anytime_source in ("final_state", "both"):
        modes.append("stream_anytime")
    if args.anytime_source in ("replay", "both"):
        modes.append("stream_anytime_replay")
    proto["streaming"] = {
        "merge": args.merge,
        "keyframe_interval": args.keyframe_interval,
        "modes": modes,
        "anytime_source": args.anytime_source,
        "online_schedule": "T_j rendered after ingesting v(j)=clamp(searchsorted, "
                           f"{args.anchor_frames}, 64) inputs (post-integrate state)",
        "anytime": ("all targets from the final state, archive included"
                    if args.anytime_source in ("final_state", "both") else None),
        "anytime_replay": ("all targets from the CPU archive of ORIGINAL pre-merge "
                           "emissions, prefix-sliced at each target's online visible "
                           "count" if args.anytime_source in ("replay", "both") else None),
        "anchor_native_online": args.anchor_native_online,
        "online_polish": {
            "iters": args.online_polish_iters,
            "frames": args.online_polish_frames,
            "views": args.online_polish_views,
            "lr": args.online_polish_lr,
        } if args.online_polish_iters > 0 else None,
        "hybrid": {
            "hot_frames": args.hot_frames,
            "entry_sigma_floor": args.entry_sigma_floor,
            "spawn_err_thresh": args.spawn_err_thresh,
            "spawn_alpha_thresh": args.spawn_alpha_thresh,
            "refresh_err_thresh": args.refresh_err_thresh,
            "refresh_speed_thresh": args.refresh_speed_thresh,
            "renew_mult": args.renew_mult,
            "renew_cap": args.renew_cap,
            "contradict_err_thresh": args.contradict_err_thresh,
            "contradict_warmup": args.contradict_warmup,
            "demote_floor": args.demote_floor,
            "refresh_disp_cap": args.refresh_disp_cap,
            "max_live": args.max_live,
            "exposure_align": not args.no_exposure_align,
            "micro_opt_iters": args.micro_opt_iters,
            "micro_opt_lr": args.micro_opt_lr,
            "micro_opt_views": args.micro_opt_views,
            "micro_opt_means_lr": args.micro_opt_means_lr,
            "grad_spawn_topq": args.grad_spawn_topq,
        } if args.merge == "hybrid" else None,
        "trackfuse": {
            "pos_thresh": args.trackfuse_pos_thresh,
            "color_thresh": args.trackfuse_color_thresh,
            "depth_thresh": args.trackfuse_depth_thresh,
            "fit_resid": args.trackfuse_fit_resid,
            "margin": args.trackfuse_margin,
            "min_obs_fuse": args.trackfuse_min_obs,
            "veto_decay": args.trackfuse_veto_decay,
            "curv_span_max": args.trackfuse_curv_span,
            "px_radius": args.trackfuse_px_radius,
            "scale_thresh": args.trackfuse_scale_thresh,
            "consolidate_cell": args.consolidate_cell,
            "consolidate_color": args.consolidate_color,
            "consolidate_vmax": args.consolidate_vmax,
            "consolidate_scale_max": args.consolidate_scale_max,
            "opt_every": args.trackfuse_opt_every,
            "opt_iters": args.trackfuse_opt_iters,
            "opt_views": args.trackfuse_opt_views,
            "opt_lr": args.trackfuse_opt_lr,
            "hot_frames": args.hot_frames,
            "spawn_err_thresh": args.spawn_err_thresh,
            "spawn_alpha_thresh": args.spawn_alpha_thresh,
            "exposure_align": not args.no_exposure_align,
            "max_live": args.max_live,
        } if args.merge == "trackfuse" else None,
        "causalfuse": {
            "refine_head": args.refine_head,
            "fuse_gate_views": args.fuse_gate_views,
            "fuse_gate_err": args.fuse_gate_err,
            "hot_frames": args.hot_frames,
            "exposure_align": not args.no_exposure_align,
            "max_live": args.max_live,
            "online_render": args.online_render,
            "fullfuse_online": args.fullfuse_online,
        } if args.merge == "causalfuse" else None,
        "online_floor": args.online_floor,
    }
    repo_root = Path(__file__).resolve().parents[2]
    proto["evaluator_sha256"]["scripts/evaluation/run_streaming.py"] = _source_sha256(
        Path(__file__).resolve())
    proto["evaluator_sha256"]["memento/models/streaming.py"] = _source_sha256(
        repo_root / "memento/models/streaming.py")
    if args.merge == "trackfuse":
        proto["evaluator_sha256"]["memento/models/trackfuse.py"] = _source_sha256(
            repo_root / "memento/models/trackfuse.py")
    if args.merge == "causalfuse":
        proto["evaluator_sha256"]["memento/models/causalfuse.py"] = _source_sha256(
            repo_root / "memento/models/causalfuse.py")
        proto["evaluator_sha256"]["refine_head_ckpt"] = _source_sha256(
            Path(args.refine_head).resolve())
    return proto


def main():
    args = parse_args()
    if args.image_size is not None and args.image_size % args.magic_patch:
        raise ValueError(
            f"image_size={args.image_size} must be divisible by magic_patch={args.magic_patch}"
        )
    output = Path(args.output)
    records_path = output / "records.jsonl"
    summary_path = output / "summary.json"
    stream_log_path = output / "stream_log.jsonl"
    existing = [p for p in (records_path, summary_path, stream_log_path) if p.exists()]
    if existing and not args.overwrite:
        raise FileExistsError(f"output exists under {output}; pass --overwrite to replace it")
    output.mkdir(parents=True, exist_ok=True)
    if args.overwrite:
        for p in (records_path, summary_path, stream_log_path):
            p.unlink(missing_ok=True)

    diagnostic_reasons = _diagnostic_reasons(args)
    if diagnostic_reasons:
        print("[stream] DIAGNOSTIC ONLY; not comparable to the benchmark protocol: "
              + ", ".join(diagnostic_reasons), flush=True)

    device = torch.device(args.device)
    model, predictor, renderer, step, use_feedback = _load_model(args, device)
    refine_head = None
    if args.merge == "causalfuse":
        refine_head = CausalFuseHead.from_checkpoint(args.refine_head).to(device).eval()
        for p in refine_head.parameters():
            p.requires_grad_(False)
        hc = refine_head.cfg
        if (hc.ms3_deg, hc.omega_deg) != (args.ms3_deg, args.omega_deg):
            raise ValueError(
                f"refine head degrees ({hc.ms3_deg},{hc.omega_deg}) != emission decode "
                f"contract ({args.ms3_deg},{args.omega_deg}); wrong head for this ckpt")
        if (args.online_render == "fused" or args.fullfuse_online) \
                and hc.grid_channels != 2:
            raise ValueError(
                "--online_render fused / --fullfuse_online need a grid-aware head "
                f"(grid_channels=2); {args.refine_head} has "
                "grid_channels=0; serve it with --online_render raw")
        # Jointly trained heads: the CausalFuse trainer saves the unfrozen
        # backbone/emission params it optimised under ck["model"] (frozen-backbone heads
        # save an empty dict). _load_model only reads --head_ckpt, so apply them here;
        # otherwise the head would be served on a backbone it was never trained with.
        _rck = torch.load(args.refine_head, map_location="cpu", weights_only=False)
        _rarm, _rmodel = _rck.get("arm", "frozen"), _rck.get("model") or {}
        if _rarm == "joint" and not _rmodel:
            raise ValueError(f"{args.refine_head}: ck['arm']=joint but no backbone params in "
                             "ck['model']; cannot reproduce the trained configuration")
        if _rarm != "joint" and _rmodel:
            raise ValueError(f"{args.refine_head}: ck['arm']={_rarm} yet ck['model'] holds "
                             f"{len(_rmodel)} tensors; checkpoint provenance is unclear")
        if _rmodel and args.refine_backbone != "off":
            _inc = model.load_state_dict(
                {k: v.to(device) for k, v in _rmodel.items()}, strict=False)
            if _inc.unexpected_keys:
                raise RuntimeError("joint refine ckpt has params absent from the model: "
                                   f"{_inc.unexpected_keys[:10]}")
            print(f"[stream] joint head: applied {len(_rmodel)} fine-tuned backbone/"
                  f"emission tensors from {args.refine_head} (step {_rck.get('step')})",
                  flush=True)
        elif _rmodel:
            print(f"[stream] joint head: --refine_backbone off, serving the head on "
                  f"the unmodified {args.head_ckpt} backbone (ablation, not the trained "
                  "configuration)", flush=True)
        del _rck, _rmodel
        gc.collect()

        n_par = sum(p.numel() for p in refine_head.parameters())
        print(f"[stream] CausalFuse head: {args.refine_head} "
              f"({n_par / 1e6:.2f}M params, fine_cell={hc.fine_cell}, "
              f"d={hc.d_model}x{hc.n_layers}L, grid_channels={hc.grid_channels}, "
              f"online: px={hc.online_px} bins={hc.online_disp_bins} "
              f"k_raw={hc.online_raw_recent})", flush=True)
    # A dict of {net_name: module}. --lpips_both scores every frame with alex AND vgg
    # (both Zhang v0.1, the weights 3DGS's lpipsPyTorch also loads); the single-net path
    # also writes the bare "lpips" record key.
    lpips_net = None
    if args.lpips:
        import lpips
        nets = ("alex", "vgg") if args.lpips_both else (args.lpips_net,)
        lpips_net = {n: lpips.LPIPS(net=n, verbose=False).to(device).eval() for n in nets}
        print(f"[stream] LPIPS nets: {', '.join(nets)} (Zhang v0.1, inputs mapped "
              f"to [-1,1])", flush=True)

    records: list[dict] = []
    specs = select_benchmark_clips(tuple(args.datasets), tuple(args.only))
    if args.long_clip and args.full_capture:
        raise ValueError("--long_clip and --full_capture are mutually exclusive")
    if args.long_clip:
        print(f"[stream] LONG-CLIP DIAGNOSTIC: {args.long_clip} inputs/clip instead "
              f"of 64; not the benchmark protocol, results are not comparable to it",
              flush=True)
    if args.full_capture:
        # Camera 0 only (the clip loop below drops views[1:]), so DyCheck's held-out
        # cameras and their covisibility masks never enter: nothing here is bound to
        # the 128-frame protocol. Camera-0 frames have no covisibility file by
        # construction, so DyCheck scores full-image either way.
        print(f"[stream] FULL-CAPTURE DIAGNOSTIC: whole capture per clip, capped at "
              f"{args.full_capture} raw frames; not the benchmark protocol, results are "
              f"not comparable to it", flush=True)
    image_shapes = {}
    reference_shapes = {}
    mask_files_found = {}
    system_rows = {}
    for spec in specs:
        image_shape, reference_shape = benchmark_image_shapes(
            spec, args.data_root, nominal_size=args.nominal_size,
            model_multiple=args.magic_patch)
        if args.image_size is not None:
            image_shape = (args.image_size, args.image_size)
        if any(size % args.magic_patch for size in image_shape):
            raise ValueError(f"image shape {image_shape} must be divisible by "
                             f"magic_patch={args.magic_patch}")
        # camera-0 pure-time scope: drop the DyCheck held-out view cameras BEFORE
        # loading (views[0] only, 64 odd-frame time targets). The dycheck camera-0
        # covisibility masks resolve to all-ones (camera 0 has no covisible files),
        # so the metric path is unchanged.
        clip_frames = 2 * args.long_clip if args.long_clip else 128
        time_spec = dataclasses.replace(spec, views=(spec.views[0],),
                                        expected_targets=clip_frames // 2)
        batch = load_benchmark_clip(
            time_spec,
            data_root=args.data_root,
            cache_root=args.cache_root,
            image_shape=image_shape,
            dycheck_source_root=args.dycheck_source_root,
            max_targets_per_group=args.max_targets_per_group,
            clip_frames=clip_frames,
            full_capture_max=args.full_capture,
        )
        n_inputs = batch.input["image"].shape[0]
        key = f"{spec.dataset}/{spec.label}"
        image_shapes[key] = list(image_shape)
        reference_shapes[key] = list(reference_shape)
        mask_files_found[key] = batch.mask_files_found
        print(f"[stream] loaded {key} @ {image_shape[0]}x{image_shape[1]}: "
              f"{n_inputs} inputs, {len(batch.target_meta)} time targets"
              + ("  [LONG-CLIP DIAGNOSTIC]" if args.long_clip else "")
              + ("  [FULL-CAPTURE DIAGNOSTIC]" if args.full_capture else ""),
              flush=True)
        clip_records, system = evaluate_clip_stream(
            batch, args, model, predictor, renderer, lpips_net, device, step,
            use_feedback, stream_log_path, key, refine_head=refine_head)
        records.extend(clip_records)
        system_rows[key] = system
        with records_path.open("w") as file:
            for row in records:
                file.write(json.dumps(row) + "\n")
        del batch
        gc.collect()

    summary = summarize(records)
    summary["protocol"] = stream_protocol_metadata(
        args, specs, image_shapes, reference_shapes, mask_files_found, step)
    summary["system"] = system_rows
    with summary_path.open("w") as file:
        json.dump(summary, file, indent=2)
    print_summary(summary)
    print(f"[stream] records: {records_path}\n"
          f"[stream] stream log: {stream_log_path}\n"
          f"[stream] summary: {summary_path}")


if __name__ == "__main__":
    main()
