"""Shared definitions for the Shape-of-Motion novel-time adapter."""

from __future__ import annotations

import math
import statistics
from collections import defaultdict
from dataclasses import dataclass

import torch


NUM_INPUT_FRAMES = 64
RELEASED_NUM_EPOCHS = 500
RELEASED_BATCH_SIZE = 8
EXPECTED_TRAIN_STEPS = RELEASED_NUM_EPOCHS * (NUM_INPUT_FRAMES // RELEASED_BATCH_SIZE)
EXPECTED_FINAL_EPOCH = RELEASED_NUM_EPOCHS - 1


EXPECTED_RELEASED_RECIPE = {
    "num_fg": 140_000,
    "num_bg": 0,
    "num_motion_bases": 10,
    "num_epochs": RELEASED_NUM_EPOCHS,
    "batch_size": RELEASED_BATCH_SIZE,
    "use_2dgs": False,
    "lr": {
        "fg": {
            "means": 1.6e-4,
            "opacities": 1e-2,
            "scales": 5e-3,
            "quats": 1e-3,
            "colors": 1e-2,
            "motion_coefs": 1e-2,
        },
        "bg": {
            "means": 1.6e-4,
            "opacities": 5e-2,
            "scales": 5e-3,
            "quats": 1e-3,
            "colors": 1e-2,
        },
        "motion_bases": {"rots": 1.6e-4, "transls": 1.6e-4},
        "camera_poses": {"Rs": 1e-3, "ts": 1e-3},
        "camera_scales": {"camera_scales": 1e-4},
    },
    "loss": {
        "w_rgb": 1.0,
        "w_depth_reg": 0.5,
        "w_depth_const": 0.1,
        "w_depth_grad": 1,
        "w_track": 2.0,
        "w_mask": 1.0,
        "w_smooth_bases": 0.1,
        "w_smooth_tracks": 2.0,
        "w_scale_var": 0.01,
        "w_z_accel": 1.0,
    },
    "optim": {
        "max_steps": 5000,
        "warmup_steps": 200,
        "control_every": 100,
        "reset_opacity_every_n_controls": 30,
        "stop_control_by_screen_steps": 4000,
        "stop_control_steps": 4000,
        "densify_xys_grad_threshold": 0.0002,
        "densify_scale_threshold": 0.01,
        "densify_screen_threshold": 0.05,
        "stop_densify_steps": 15000,
        "cull_opacity_threshold": 0.1,
        "cull_scale_threshold": 0.5,
        "cull_screen_threshold": 0.15,
    },
}


@dataclass(frozen=True)
class ClipSpec:
    dataset: str
    label: str
    sequence: str
    start: int
    stop: int


CLIPS: tuple[ClipSpec, ...] = (
    ClipSpec("tum", "desk", "rgbd_dataset_freiburg2_desk_with_person", -256, -128),
    ClipSpec("tum", "talk", "rgbd_dataset_freiburg3_sitting_halfsphere", 0, 128),
    ClipSpec("tum", "rotate", "rgbd_dataset_freiburg3_walking_halfsphere", 450, 578),
    ClipSpec("dycheck", "teddy", "teddy", 0, 128),
    ClipSpec("dycheck", "space-out", "space-out", 180, 308),
    ClipSpec("dycheck", "block", "block", 128, 256),
    ClipSpec("dycheck", "apple", "apple", 84, 212),
    ClipSpec("dycheck", "paper-windmill", "paper-windmill", 40, 168),
    ClipSpec("dycheck", "spin", "spin", 0, 128),
)


def select_clips(datasets: tuple[str, ...], only: tuple[str, ...] = ()) -> list[ClipSpec]:
    unknown = set(datasets) - {"tum", "dycheck"}
    if unknown:
        raise ValueError(f"unknown datasets: {sorted(unknown)}")
    selected = [
        spec for spec in CLIPS
        if spec.dataset in datasets and (not only or spec.label in only)
    ]
    if not selected:
        raise ValueError(f"no clips selected for datasets={datasets}, only={only}")
    return selected


def resolve_window(length: int, start: int, stop: int) -> list[int]:
    begin, end, step = slice(start, stop, 1).indices(length)
    indices = list(range(begin, end, step))
    if len(indices) != 128:
        raise ValueError(
            f"novel-time window must contain 128 frames, got {len(indices)} "
            f"from length={length}, slice={start}:{stop}"
        )
    return indices


def reference_image_shape(native_h: int, native_w: int, nominal_size: int = 504) \
        -> tuple[int, int]:
    """4DGT's 504^2 pixel budget and 56-pixel multiple, at the full field of view."""
    if native_h <= 0 or native_w <= 0 or nominal_size <= 0:
        raise ValueError("image dimensions and nominal_size must be positive")
    scale = math.sqrt(nominal_size ** 2 / (native_h * native_w))
    height = max(56, int((native_h * scale) // 56 * 56 + 0.5))
    width = max(56, int((native_w * scale) // 56 * 56 + 0.5))
    return height, width


def interpolate_basis_parameters(motion_bases, time: float) \
        -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Linearly interpolate raw 6D-rotation and translation basis parameters.

    Shape-of-Motion only stores one basis value per optimized input frame. The
    adapter maps an odd original window position ``p`` to compressed time
    ``p / 2``. The final target therefore lands at 63.5 for 64 inputs and is
    linearly extrapolated from the last two learned basis samples.
    """
    rotations = motion_bases.params["rots"]
    translations = motion_bases.params["transls"]
    if rotations.ndim != 3 or translations.ndim != 3:
        raise ValueError("motion basis tensors must have shape (bases, time, channels)")
    if rotations.shape[:2] != translations.shape[:2]:
        raise ValueError("rotation and translation basis shapes disagree")
    num_frames = rotations.shape[1]
    if num_frames < 2:
        raise ValueError("at least two learned time samples are required")

    value = float(time)
    if value <= 0.0:
        left, right, alpha = 0, 1, value
    elif value >= num_frames - 1:
        left, right = num_frames - 2, num_frames - 1
        alpha = value - left
    else:
        left = int(math.floor(value))
        right = left + 1
        alpha = value - left
    rotation = torch.lerp(rotations[:, left], rotations[:, right], alpha)
    translation = torch.lerp(translations[:, left], translations[:, right], alpha)
    return rotation, translation, {
        "left": left,
        "right": right,
        "alpha": alpha,
        "extrapolated": not 0.0 <= value <= num_frames - 1,
    }


def png8(tensor: torch.Tensor) -> torch.Tensor:
    """Match torchvision's half-up conversion before image metrics."""
    return torch.floor(tensor.clamp(0, 1) * 255.0 + 0.5) / 255.0


def frame_psnr(pred: torch.Tensor, target: torch.Tensor) -> list[float]:
    mse = (pred - target).square().mean(dim=(1, 2, 3))
    return [float(value) for value in -10.0 * torch.log10(mse.clamp_min(1e-12))]


def frame_lpips(pred: torch.Tensor, target: torch.Tensor, network,
                device: torch.device, chunk_size: int) -> list[float]:
    values = []
    for begin in range(0, len(pred), chunk_size):
        end = min(begin + chunk_size, len(pred))
        pred_chunk = pred[begin:end].to(device, non_blocking=True)
        target_chunk = target[begin:end].to(device, non_blocking=True)
        result = network(pred_chunk * 2.0 - 1.0, target_chunk * 2.0 - 1.0)
        values.extend(float(value) for value in result.reshape(-1).cpu())
    return values


def _finite_mean(values: list[float]) -> float | None:
    finite = [value for value in values if math.isfinite(value)]
    return statistics.fmean(finite) if finite else None


def summarize(records: list[dict]) -> dict:
    """Aggregate frame metrics into equal-weight clip and dataset means."""
    by_clip: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in records:
        by_clip[(row["dataset"], row["clip"])].append(row)

    clip_means = {}
    for (dataset, clip), rows in sorted(by_clip.items()):
        lpips = [row["lpips"] for row in rows if row.get("lpips") is not None]
        clip_means[f"{dataset}/{clip}"] = {
            "frames": len(rows),
            "psnr": statistics.fmean(row["psnr"] for row in rows),
            "lpips": statistics.fmean(lpips) if lpips else None,
        }

    dataset_means = {}
    for dataset in ("tum", "dycheck"):
        selected = [
            row for name, row in clip_means.items() if name.startswith(dataset + "/")
        ]
        if selected:
            dataset_means[dataset] = {
                "clips": len(selected),
                "frames": sum(row["frames"] for row in selected),
                "psnr": _finite_mean([row["psnr"] for row in selected]),
                "lpips": _finite_mean([
                    row["lpips"] for row in selected if row["lpips"] is not None
                ]),
            }

    avg2 = None
    if len(dataset_means) == 2:
        avg2 = {
            "psnr": _finite_mean([row["psnr"] for row in dataset_means.values()]),
            "lpips": _finite_mean([
                row["lpips"] for row in dataset_means.values()
                if row["lpips"] is not None
            ]),
        }
    return {"clip_means": clip_means, "dataset_means": dataset_means, "avg2": avg2}
