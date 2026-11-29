#!/usr/bin/env python3
"""Shared harness for the fixed 4DGT TUM/DyCheck evaluation protocol.

Model loading with checkpoint-contract validation, causal test-time anchor-scale and
exposure calibration, frame -> clip -> dataset aggregation, result-summary metadata, and
``parse_args``: the reference parser for the protocol and Gaussian-decode flags, whose
defaults ``scripts/evaluation/run_streaming.py`` mirrors.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.metadata
import math
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from memento.evaluation.metrics import METRIC_KEYS, frame_psnr
from memento.models import VGGTOmega
from memento.models.gaussian import Gaussian4DPredictor, GaussianRenderer4D
from memento.training.checkpoint_contract import (
    resolve_scene_mem,
    validate_checkpoint_contract,
)
from memento.training.train import freeze_backbone
from memento.training.train_4d import normalize_intrinsics


# Published 4DGT results on the official scopes, printed next to ours for reference. The
# DyCheck value is 4DGT's six-capture mean; this protocol's DyCheck mean also includes wheel.
PUBLISHED = {
    "tum": {"psnr": 21.02, "lpips": 0.349},
    "dycheck": {"psnr": 16.12, "lpips": 0.408},
}


# The student confidence output and the Gaussian head's depth/confidence outputs are never
# consumed (only student depth + gaussian_params are used), so training omits these frozen
# projections from its trainable-state checkpoint. Keep this whitelist exact.
INTENTIONAL_HEAD_MISSING = {
    "dense_head_student.proj_conf.weight",
    "dense_head_student.proj_conf.bias",
    "gs_head.proj.weight",
    "gs_head.proj.bias",
    "gs_head.proj_conf.weight",
    "gs_head.proj_conf.bias",
}


def _mean(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def _finite_mean(values: list[float]) -> float | None:
    """Mean over finite values; whole non-finite (e.g. fully masked) clip means are dropped."""
    finite = [value for value in values if math.isfinite(value)]
    return statistics.fmean(finite) if finite else None


def summarize(records: list[dict]) -> dict:
    """Frame -> clip mean -> equal-weight dataset mean (each clip counts once, whatever its
    frame count)."""
    clip_rows: dict[tuple, list[dict]] = defaultdict(list)
    for row in records:
        clip_rows[(row["mode"], row["dataset"], row["clip"])].append(row)

    clip_means: dict[str, dict] = defaultdict(dict)
    for (mode, dataset, clip), rows in clip_rows.items():
        scopes = {
            "official": rows,
            "time": [r for r in rows if r["kind"] == "time"],
            "view": [r for r in rows if r["kind"] == "view"],
            "after_anchor": [r for r in rows if r["after_anchor"]],
        }
        clip_means[mode][f"{dataset}/{clip}"] = {
            scope: {
                "frames": len(items),
                **{key: _mean([r[key] for r in items if r.get(key) is not None])
                   for key in METRIC_KEYS
                   if any(r.get(key) is not None for r in items)},
            }
            for scope, items in scopes.items() if items
        }

    dataset_means: dict[str, dict] = defaultdict(dict)
    for mode, clips in clip_means.items():
        for dataset in ("tum", "dycheck"):
            selected = [value for name, value in clips.items() if name.startswith(dataset + "/")]
            if not selected:
                continue
            scopes = sorted({scope for clip in selected for scope in clip})
            dataset_means[mode][dataset] = {}
            for scope in scopes:
                scoped = [clip[scope] for clip in selected if scope in clip]
                dataset_means[mode][dataset][scope] = {
                    "clips": len(scoped),
                    **{key: _finite_mean([item[key] for item in scoped
                                          if item.get(key) is not None])
                       for key in METRIC_KEYS
                       if any(item.get(key) is not None for item in scoped)},
                }

    avg2 = {}
    for mode, datasets in dataset_means.items():
        official = [value["official"] for value in datasets.values() if "official" in value]
        if len(official) == 2:
            avg2[mode] = {
                "psnr": _finite_mean(
                    [item["psnr"] for item in official if item["psnr"] is not None]),
                "lpips": _finite_mean(
                    [item["lpips"] for item in official if item["lpips"] is not None]),
            }
    return {"clip_means": dict(clip_means), "dataset_means": dict(dataset_means),
            "avg2": avg2}


def _load_model(args, device: torch.device):
    """Build model, Gaussian predictor and renderer from a base + trainable-state checkpoint."""
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError(
            "Gaussian rendering requires an NVIDIA GPU and a CUDA-enabled PyTorch "
            "installation; gsplat does not support CPU or MPS."
        )
    head = torch.load(args.head_ckpt, map_location="cpu", weights_only=False, mmap=True)
    if not isinstance(head, dict) or "model" not in head:
        raise ValueError(f"head checkpoint has no model state: {args.head_ckpt}")
    # Scene memory is resolved from the checkpoint itself (gate key + contract); negative
    # flag defaults mean auto. The resolved values join the decode validation, so an
    # explicit but wrong flag fails loudly instead of building a different encoder.
    sm_tokens, sm_grid, sm_novelty, sm_adapter = resolve_scene_mem(
        head, head["model"], tokens=args.scene_mem_tokens, grid=args.scene_mem_grid,
        novelty=args.scene_mem_novelty, label=args.head_ckpt)
    contract = validate_checkpoint_contract(
        head,
        renderer=args.renderer,
        anchor_scale_source=args.anchor_scale_source,
        allow_legacy_override=args.allow_legacy_contract_override,
        # Checked only against the keys the checkpoint recorded, so checkpoints without a
        # decode contract are unaffected. A forgotten --align_cameras or --scale_footprint
        # becomes a hard error instead of a silent mis-decode.
        decode={
            "scene_mem_tokens": sm_tokens,
            "scene_mem_grid": sm_grid,
            "scene_mem_novelty": sm_novelty,
            "align_cameras": getattr(args, "align_cameras", False),
            "gs_velocity_max": args.gs_velocity_max,
            "gs_ms3_downmax_mult": args.ms3_downmax_mult,
            "gs_omega_downmax_mult": args.omega_downmax_mult,
            "gs_ms3_clamp": args.ms3_clamp,
            "gs_omega_clamp": args.omega_clamp,
            "gs_scale_footprint": args.scale_footprint,
            "gs_footprint_mult_min": args.footprint_mult_min,
            "gs_footprint_mult_max": args.footprint_mult_max,
            "gs_footprint_cap": args.footprint_cap,
            "gs_scale_min": args.gs_scale_min,
            "gs_scale_max": args.gs_scale_max,
            "gs_duration_max": args.duration_max,
            "gs_duration_log": args.duration_log,
            "gs_duration_floor": args.duration_floor,
            "ms3_deg": args.ms3_deg,
            "omega_deg": args.omega_deg,
            "magic_num": args.magic_num,
            "magic_patch": args.magic_patch,
            "magic_coverage": args.magic_coverage,
            # getattr: a caller whose parser has no --pixel_color gets the absolute
            # colour decode. Scoring a residual-colour checkpoint that way would read a
            # zero-centred residual as an absolute colour, which the contract refuses.
            "gs_pixel_color": getattr(args, "pixel_color", False),
        },
        label=args.head_ckpt,
    )
    head_state = head.pop("model")
    step = head.get("step")
    del head
    gc.collect()
    use_feedback = any(k.startswith("aggregator.feedback_embed") for k in head_state)
    model = VGGTOmega(
        enable_gaussian=True,
        dynamic_4d=True,
        ms3_deg=args.ms3_deg,
        omega_deg=args.omega_deg,
        gs_student=True,
        feedback_input=use_feedback,
        static_bit=args.static_bit,
        scene_mem_tokens=sm_tokens,
        scene_mem_grid=sm_grid,
        scene_mem_novelty=sm_novelty,
        scene_mem_adapter=sm_adapter,
    ).eval()
    expected_head_keys = set(freeze_backbone(model, train_backbone=True))
    actual_head_keys = set(head_state)
    if expected_head_keys != actual_head_keys:
        raise RuntimeError(
            "incomplete or incompatible trainable-state checkpoint: "
            f"missing={sorted(expected_head_keys - actual_head_keys)[:10]} "
            f"unexpected={sorted(actual_head_keys - expected_head_keys)[:10]}"
        )
    model = model.to(device)

    base = torch.load(args.base_ckpt, map_location="cpu", weights_only=False, mmap=True)
    base = base.get("model", base) if isinstance(base, dict) else base
    base_keys = set(base)
    model.load_state_dict(base, strict=False)
    del base
    gc.collect()
    model.build_frozen_teacher()
    incompatible = model.load_state_dict(head_state, strict=False)
    real_missing = [key for key in incompatible.missing_keys
                    if (key not in base_keys
                        and key not in INTENTIONAL_HEAD_MISSING
                        and not key.startswith(("teacher_aggregator.", "teacher_dense_head.")))]
    if real_missing or incompatible.unexpected_keys:
        raise RuntimeError(
            f"checkpoint architecture mismatch: missing={real_missing[:10]} "
            f"unexpected={incompatible.unexpected_keys[:10]}"
        )
    print(f"[4dgt-eval] loaded step={step}; runtime_teacher_keys="
          f"{len(incompatible.missing_keys)} feedback={use_feedback} "
          f"contract={contract} runtime={args.renderer}/{args.anchor_scale_source}", flush=True)
    del head_state
    gc.collect()

    predictor = Gaussian4DPredictor(
        gaussian_stride=args.gaussian_stride,
        magic_num=args.magic_num,
        magic_patch=args.magic_patch,
        magic_coverage=args.magic_coverage,
        ms3_deg=args.ms3_deg,
        omega_deg=args.omega_deg,
        duration_max=args.duration_max,
        duration_log_space=args.duration_log,
        duration_floor=args.duration_floor,
        # Scale-band / motion / footprint decode parameters. They must equal the values
        # the checkpoint was trained with; any mismatch silently mis-decodes every
        # Gaussian, which is why they are explicit flags.
        scale_min=args.gs_scale_min,
        scale_max=args.gs_scale_max,
        velocity_max=args.gs_velocity_max,
        ms3_downmax_mult=args.ms3_downmax_mult,
        omega_downmax_mult=args.omega_downmax_mult,
        ms3_clamp=args.ms3_clamp,
        omega_clamp=args.omega_clamp,
        scale_footprint=args.scale_footprint,
        footprint_mult_min=args.footprint_mult_min,
        footprint_mult_max=args.footprint_mult_max,
        footprint_cap=args.footprint_cap,
        static_bit=args.static_bit,
    ).to(device).eval()
    renderer = GaussianRenderer4D(renderer=args.renderer).to(device).eval()
    return model, predictor, renderer, step, use_feedback


def causal_prefix_frames(input_t: torch.Tensor, target_t: torch.Tensor,
                         anchor_frames: int, prefix_quantize: int = 0) -> torch.Tensor:
    """Per-target visible-input frame counts for causal-prefix rendering.

    ``prefix_quantize > 0`` floors the searchsorted count to a multiple of N before the
    anchor clamp, matching the 4DGT baseline's ``--context aligned_prefix``
    (``baselines/fourdgt/eval_4dgt.py``; TLoD-L3 needs frame counts divisible by its local_split
    of 4), so both causal protocols expose the identical input set per target. ``0``
    keeps exact counts.
    """
    visible = torch.searchsorted(input_t.contiguous(), target_t.contiguous(), right=True)
    if prefix_quantize > 0:
        visible = visible.div(prefix_quantize, rounding_mode="floor") * prefix_quantize
    return visible.clamp(min=anchor_frames, max=input_t.shape[-1])


# Stage-1 multiplier grid for the test-time anchor-scale fit. The teacher-depth anchor
# scale is systematically misestimated on out-of-distribution data, so the grid brackets
# 1.0 asymmetrically toward larger scales.
ANCHOR_FIT_STAGE1: tuple[float, ...] = (0.8, 0.9, 1.0, 1.15, 1.3, 1.5)


def anchor_fit_select(curve: dict[float, float]) -> float:
    """Argmax multiplier of a {mult: probe PSNR} curve; ties resolve to the multiplier
    closest to 1.0 (then to the smaller multiplier, for determinism)."""
    return max(curve, key=lambda m: (curve[m], -abs(m - 1.0), -m))


def anchor_fit_stage2(stage1_curve: dict[float, float],
                      stage1: tuple[float, ...] = ANCHOR_FIT_STAGE1) -> list[float]:
    """Stage-2 candidates: the two midpoints bracketing the stage-1 argmax (a single
    midpoint when the argmax sits on a grid boundary), minus already-scored multipliers."""
    grid = sorted(stage1)
    best = anchor_fit_select({m: stage1_curve[m] for m in grid})
    i = grid.index(best)
    mids = []
    if i > 0:
        mids.append((grid[i - 1] + grid[i]) / 2.0)
    if i + 1 < len(grid):
        mids.append((grid[i] + grid[i + 1]) / 2.0)
    return [m for m in mids if m not in stage1_curve]


def anchor_fit_search(score_fn, stage1: tuple[float, ...] = ANCHOR_FIT_STAGE1) \
        -> tuple[float, dict[float, float]]:
    """Two-stage grid search over anchor-scale multipliers (pure; shared with
    ``run_streaming.py``). ``score_fn(mult) -> mean probe PSNR``; stage 2 refines
    around the stage-1 argmax, so at most ``len(stage1) + 2`` (= 8) candidates are scored.
    Returns ``(best_mult, full curve)``; ties resolve toward 1.0."""
    curve = {float(m): float(score_fn(float(m))) for m in stage1}
    for m in anchor_fit_stage2(curve, stage1):
        curve[m] = float(score_fn(m))
    return anchor_fit_select(curve), curve


def anchor_fit_probe_indices(anchor_frames: int, num_inputs: int,
                             count: int = 8) -> list[int]:
    """Batch-fit probe set: ``count`` input indices evenly spaced over
    ``[anchor_frames + 4, num_inputs - 1]``. Every probe has a non-trivial
    strictly-earlier prefix, so its prefix render is scale-sensitive instead of
    degenerating to same-frame reconstruction."""
    lo, hi = anchor_frames + 4, num_inputs - 1
    if lo > hi:
        raise ValueError(
            f"anchor-scale fit needs inputs past index {lo}, got {num_inputs} inputs")
    picks = np.linspace(lo, hi, min(count, hi - lo + 1))
    return sorted({int(round(p)) for p in picks})


def fit_anchor_scale(predictions: dict, predictor, renderer, images: torch.Tensor,
                     input_c2w: torch.Tensor, input_k: torch.Tensor,
                     input_t: torch.Tensor, image_shape: tuple[int, int], scale0: float,
                     probe_indices: list[int],
                     pixel_color: bool = False) -> tuple[float, dict[float, float]]:
    """CAUSAL test-time anchor-scale fit: search multipliers of the selected-source scale
    ``scale0``, scoring each candidate by the mean float-path PSNR of the probe INPUT
    frames rendered from their STRICTLY-EARLIER prefixes (frame-major: the first
    ``i * N_pf`` Gaussians for probe input ``i`` — the probe's own frame is excluded,
    otherwise the probe degenerates to reconstruction and becomes scale-insensitive).

    Legality: the 1B encoder consumes images only, so ``predictions`` (depth +
    gaussian_params) are pose-independent — per candidate only the Gaussian predictor and
    the probe renders re-run on the single shared encoder pass. Every tensor here belongs
    to INPUT frames; target frames/GT are never touched, keeping the fit causal-in-inputs.
    Probes may span all inputs (``anchor_fit_probe_indices``); the streaming runner passes
    the anchor slice only, which keeps the fit online. Returns ``(best_mult, curve)``.
    """
    device = images.device
    num_frames = images.shape[1]
    idx = torch.as_tensor(list(probe_indices), dtype=torch.long, device=device)
    if idx.numel() == 0 or int(idx.min()) < 1 or int(idx.max()) >= num_frames:
        raise ValueError(f"invalid anchor-fit probe indices {probe_indices}")
    intr_norm = normalize_intrinsics(input_k, image_shape)
    gt = images[0, idx]

    def score(mult: float) -> float:
        c2w = input_c2w.clone()
        c2w[..., :3, 3] /= scale0 * mult
        candidate = predictor(predictions, c2w, input_k, input_t, image_shape,
                              depth_scale=1.0,
                              pixel_colors=images if pixel_color else None)
        # frame-major layout: the first idx*N_pf Gaussians == frames strictly before idx
        counts = idx[None] * (candidate.means.shape[1] // num_frames)
        rendered = renderer(candidate, c2w[:, idx], intr_norm[:, idx], input_t[:, idx],
                            image_shape, prefix_counts=counts)["color"][0]
        del candidate
        return statistics.fmean(frame_psnr(rendered, gt))

    return anchor_fit_search(score)


def check_anchor_scale_flags(parser: argparse.ArgumentParser, args) -> None:
    """--anchor_scale_fit owns the effective multiplier; combining it with a manual
    non-1.0 --anchor_scale_mult would silently ignore one of them, so reject it."""
    if getattr(args, "anchor_scale_fit", False) and args.anchor_scale_mult != 1.0:
        parser.error("--anchor_scale_fit is mutually exclusive with a non-1.0 "
                     "--anchor_scale_mult")


def fit_exposure_probe(rendered: torch.Tensor, gt: torch.Tensor
                       ) -> tuple[torch.Tensor, torch.Tensor]:
    """CAUSAL per-clip exposure fit shared with ``run_streaming.py``.

    Pooled per-channel affine (gain, bias) mapping probe RENDERS -> probe INPUT RGB,
    refit on the best-residual half (the trimming convention of ``fit_exposure`` in
    ``scripts/evaluation/run_streaming.py``) so render artifacts cannot poison the fit. Both tensors are (N, 3, H, W) INPUT-frame
    probes — target frames/GT are never touched. Gains clamp to [0.5, 2.0]; biased
    variance matches the biased covariance (correction=0). Returns per-channel
    ``(gain, bias)`` shaped (3,).
    """
    gains, biases = [], []

    def _affine(r: torch.Tensor, g: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        gain = (((r - r.mean()) * (g - g.mean())).mean()
                / r.var(correction=0).clamp_min(1e-8)).clamp(0.5, 2.0)
        return gain, g.mean() - gain * r.mean()

    for c in range(rendered.shape[1]):
        r, g = rendered[:, c].reshape(-1), gt[:, c].reshape(-1)
        gain, bias = _affine(r, g)
        # Iterative best-half trimming (IRLS-style, 3 iterations): a single trim is not
        # enough when a large artifact region (e.g. the TUM bottom noise band) biases
        # the initial fit into the gain clamp.
        for _ in range(3):
            resid = (r * gain + bias - g).abs()
            keep = resid <= resid.median()
            if int(keep.sum()) < 16:
                break
            gain, bias = _affine(r[keep], g[keep])
        gains.append(gain)
        biases.append(bias)
    return torch.stack(gains), torch.stack(biases)


def apply_exposure(img: torch.Tensor, gain: torch.Tensor,
                   bias: torch.Tensor) -> torch.Tensor:
    """Apply a per-channel affine exposure correction to (N, 3, H, W), clamped to [0,1]."""
    return (img * gain.view(1, -1, 1, 1) + bias.view(1, -1, 1, 1)).clamp(0.0, 1.0)


def print_summary(summary: dict) -> None:
    """Print dataset means per mode/scope next to the published 4DGT PSNR."""
    nan = float("nan")
    print("\n=== 4DGT fixed-protocol appearance metrics ===")
    print(f"{'mode':14s} {'dataset':9s} {'scope':12s} {'PSNR':>8s} {'SSIM':>8s} "
          f"{'LP-alex':>8s} {'LP-vgg':>8s} {'4DGT':>8s}")
    for mode, datasets in summary["dataset_means"].items():
        for dataset, scopes in datasets.items():
            for scope in ("official", "time", "view", "after_anchor"):
                if scope not in scopes:
                    continue
                item = scopes[scope]
                # `lpips` is the single-net key; show it when the dual-net keys are
                # absent.
                alex = item.get("lpips_alex", item.get("lpips"))
                published = PUBLISHED.get(dataset, {}).get("psnr") if scope == "official" else None
                print(f"{mode:14s} {dataset:9s} {scope:12s} "
                      f"{item.get('psnr') or nan:8.2f} "
                      f"{item.get('ssim') or nan:8.4f} "
                      f"{alex if alex is not None else nan:8.3f} "
                      f"{item.get('lpips_vgg') or nan:8.3f} "
                      f"{published if published is not None else nan:8.2f}")


def parse_args():
    """Parse the protocol, calibration and Gaussian-decode flags of the 4DGT protocol.

    The decode flags must match the values the checkpoint was trained with; the streaming
    runner's parser keeps identical defaults for every shared flag.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base_ckpt", default="checkpoints/vggt_omega_1b_512.pt")
    parser.add_argument("--head_ckpt", default="outputs/recipe/04_init_flow/ckpt/step_010000.pt")
    parser.add_argument("--data_root", default="data/4dgt_eval")
    parser.add_argument("--dycheck_source_root", default="iphone")
    parser.add_argument("--cache_root", default="cache/4dgt_eval")
    parser.add_argument("--output", default="outputs/4dgt_benchmark")
    parser.add_argument("--datasets", nargs="+", choices=("tum", "dycheck"),
                        default=("tum", "dycheck"))
    parser.add_argument("--only", nargs="*", default=())
    parser.add_argument("--modes", nargs="+", choices=("fullset", "causal_prefix"),
                        default=("fullset", "causal_prefix"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--image_size", type=int, default=None,
                        help="diagnostic fixed square size; default preserves the native FOV")
    parser.add_argument("--nominal_size", type=int, default=504,
                        help="4DGT's nominal square pixel budget (input_image_res), applied at "
                             "full field of view")
    parser.add_argument("--anchor_frames", type=int, default=8)
    parser.add_argument("--window", type=int, default=56)
    parser.add_argument("--prefix_quantize", type=int, default=0,
                        help="floor causal-prefix visible counts to a multiple of N before "
                             "the anchor clamp (0 = exact counts); use 4 to align with "
                             "the 4DGT baseline's --context aligned_prefix")
    parser.add_argument("--render_chunk", type=int, default=8)
    parser.add_argument("--renderer", choices=("3dgs", "2dgs"), default="3dgs",
                        help="spatial rasterizer; must match checkpoint metadata")
    parser.add_argument("--anchor_scale_source", choices=("teacher", "student"),
                        default="teacher",
                        help="anchor-depth source; must match checkpoint metadata")
    parser.add_argument("--allow_legacy_contract_override", action="store_true",
                        help="plumbing only: allow a metadata-free legacy checkpoint through "
                             "an explicitly different runtime contract; never overrides new metadata")
    parser.add_argument("--anchor_scale_mult", type=float, default=1.0,
                        help="diagnostic only: multiply the selected-source anchor scale by "
                             "this factor (scale-sensitivity sweeps); 1.0 = unmodified "
                             "scale; records carry the effective s_anchor")
    parser.add_argument("--anchor_scale_fit", action="store_true",
                        help="causal test-time anchor-scale fit: two-stage grid search over "
                             "multipliers of the selected-source scale, each scored by rendering "
                             "probe INPUT frames from their strictly-earlier prefixes "
                             "(all-input prefixes here; scripts/evaluation/run_streaming.py fits on "
                             "the anchor frames only). Never reads target frames. Mutually "
                             "exclusive with a non-1.0 --anchor_scale_mult")
    parser.add_argument("--exposure_fit", action="store_true",
                        help="causal per-clip exposure fit: pooled robust affine color fit "
                             "of probe INPUT-frame prefix renders toward the input RGB, "
                             "applied to all target renders (all-input probes here; the "
                             "streaming runner fits on anchor probes only). Never reads "
                             "target GT; composes with --anchor_scale_fit")
    parser.add_argument("--diag_exposure_fit", action="store_true",
                        help="diagnostic only: add per-target psnr_expfit after a per-frame "
                             "affine color fit to GT (fits on target GT, so never a reported "
                             "metric; bounds the exposure share of the raw-PSNR deficit)")
    parser.add_argument("--max_targets_per_group", type=int, default=0,
                        help="diagnostic only: cap each time/view-camera group; 0 keeps "
                             "every target")
    parser.add_argument("--lpips", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--lpips_net", choices=("vgg", "alex"), default="alex",
                        help="protocol default is alex; vgg is a diagnostic setting")
    parser.set_defaults(png8_metrics=True)
    parser.add_argument("--save_viz", action="store_true")
    parser.add_argument("--viz_frames", type=int, default=4)
    parser.add_argument("--overwrite", action="store_true")

    # Gaussian decode contract: must match the values the checkpoint was trained with.
    parser.add_argument("--ms3_deg", type=int, default=4)
    parser.add_argument("--omega_deg", type=int, default=2)
    parser.add_argument("--gaussian_stride", type=int, default=1)
    # Residual-colour checkpoints decode colour as source pixel + residual; the decode
    # contract refuses them unless this flag is set.
    parser.add_argument("--pixel_color", action="store_true",
                        help="colour = source pixel + predicted residual; required "
                             "for residual-colour checkpoints")
    parser.add_argument("--magic_num", type=int, default=64)
    parser.add_argument("--magic_patch", type=int, default=16)
    parser.add_argument("--magic_coverage", type=int, default=2)
    parser.add_argument("--duration_max", type=float, default=4000.0)
    parser.add_argument("--duration_log", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--duration_floor", type=float, default=0.06)
    # Scale-band / motion / footprint decode parameters; these must match the values the
    # checkpoint was trained with.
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
    # Bounded scene memory. Negative = auto (resolved from the checkpoint's own contract
    # + gate parameter); explicit values are validated against the contract.
    parser.add_argument("--scene_mem_tokens", type=int, default=-1)
    parser.add_argument("--scene_mem_grid", type=int, default=-1)
    parser.add_argument("--scene_mem_novelty", type=float, default=-1.0)
    args = parser.parse_args()
    check_anchor_scale_flags(parser, args)
    return args


def _source_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _diagnostic_reasons(args) -> list[str]:
    reasons = []
    if args.image_size is not None:
        reasons.append("fixed square --image_size override")
    if args.max_targets_per_group:
        reasons.append("target subsampling")
    if not args.lpips or args.lpips_net != "alex":
        reasons.append("non-default LPIPS setting")
    if args.allow_legacy_contract_override:
        reasons.append("legacy checkpoint contract override")
    return reasons


def protocol_metadata(args, specs, image_shapes: dict, reference_shapes: dict,
                      mask_files_found: dict, step: int | None) -> dict:
    """Self-contained configuration and source identity for a result summary."""
    diagnostic_reasons = _diagnostic_reasons(args)
    shape_policy = (
        "match the 4DGT effective pixel count at the nearest magic-patch multiple"
        if args.image_size is None
        else f"diagnostic fixed square override: {args.image_size}x{args.image_size}"
    )
    repo_root = Path(__file__).resolve().parents[2]
    return {
        "datasets": list(args.datasets),
        "clips": [f"{spec.dataset}/{spec.label}" for spec in specs],
        "image_shapes": image_shapes,
        "reference_4dgt_shapes": reference_shapes,
        "image_source": "original per-frame images; full native FOV; float torch bilinear",
        "shape_policy": shape_policy,
        "nominal_size": args.nominal_size,
        "benchmark_comparable_settings": not diagnostic_reasons,
        "diagnostic_reasons": diagnostic_reasons,
        "camera_frame": "raw dataset c2w plus anchor scale; 4DGT self-align is model-specific",
        "input_indices": "0:128:2 within each fixed native window",
        "metric_scopes": {
            "tum_official": "camera-0 odd frames (novel-time only)",
            "dycheck_official": ("camera-0 odd frames plus held-out cameras 1/2 "
                                 "(mixed novel-time and novel-view)"),
            "time": "camera-0 odd frames only",
            "view": "held-out cameras 1/2 only",
        },
        "png8_metrics": True,
        "lpips_net": args.lpips_net if args.lpips else None,
        "max_targets_per_group": args.max_targets_per_group,
        "mask_files_found": mask_files_found,
        "checkpoint": args.head_ckpt,
        "base_checkpoint": args.base_ckpt,
        "checkpoint_step": step,
        "causal_context": {
            "anchor_frames": args.anchor_frames,
            "window": args.window,
            "keep_specials": args.keep_specials,
            "prefix_quantize": args.prefix_quantize,
        },
        "anchor_scale_mult": args.anchor_scale_mult,
        "anchor_scale_source": args.anchor_scale_source,
        "anchor_scale_fit": args.anchor_scale_fit,
        "exposure_fit": args.exposure_fit,
        "renderer": args.renderer,
        "gaussian_decode": {
            "ms3_deg": args.ms3_deg,
            "omega_deg": args.omega_deg,
            "gaussian_stride": args.gaussian_stride,
            "magic_num": args.magic_num,
            "magic_patch": args.magic_patch,
            "magic_coverage": args.magic_coverage,
            "duration_max": args.duration_max,
            "duration_log": args.duration_log,
            "duration_floor": args.duration_floor,
            "static_bit": args.static_bit,
            # -1 = auto-resolved from the checkpoint contract (see _load_model)
            "scene_mem_tokens": args.scene_mem_tokens,
            "scene_mem_grid": args.scene_mem_grid,
            "scene_mem_novelty": args.scene_mem_novelty,
        },
        "render_chunk": args.render_chunk,
        "software": {
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "lpips": _package_version("lpips") if args.lpips else None,
        },
        "evaluator_sha256": {
            "memento/evaluation/harness.py": _source_sha256(Path(__file__).resolve()),
            "memento/data/benchmarks/benchmark_4dgt.py": _source_sha256(
                repo_root / "memento/data/benchmarks/benchmark_4dgt.py"),
            "memento/data/datasets/aria4dgt.py": _source_sha256(
                repo_root / "memento/data/datasets/aria4dgt.py"),
        },
    }
