"""DAVIS 2017 as an in-the-wild 4D-NVS generalization probe.

DAVIS ships JPEG frames and segmentation masks and NOTHING else — no camera
poses, no intrinsics, no timestamps, no depth. The fixed-clip benchmark protocol
(``benchmark_4dgt``) needs all three camera fields, so DAVIS cannot be run
through it unchanged. Two deviations are forced, and BOTH are visible in every
record this module produces so a DAVIS number is never mistaken for a
TUM/DyCheck number:

  1. CAMERAS ARE PREDICTED, not ground truth. ``predict_cameras`` runs the
     frozen VGGT-Omega camera head over the whole window in one forward, so
     inputs and targets share a coordinate frame. On TUM, the predicted
     rotation span and focal length agree with ground truth to within a few
     percent. Translation scale is NOT metric — VGGT pose encodings are scale-free —
     which is harmless here because the evaluator's ``--anchor_scale_fit``
     re-fits a global scale from the anchor block anyway.

  2. THE WINDOW IS SHORTER. The benchmark takes 128 native frames (64 even inputs
     / 64 odd targets). The longest DAVIS sequence is 104 frames (``cows``) and
     the shortest is 25 (``dog-agility``), so no sequence can supply a 128-frame
     window. Default here is 64 (32 inputs / 32 targets), which 59 of the 90
     sequences can serve.

Fairness note for model-vs-model comparison: the predicted cameras come from
the VGGT-Omega backbone this repository builds on. Feeding the identical cameras
to both models is the fair arrangement available, but a pose error that happens
to be self-consistent with this backbone's depth head could favour it relative
to a model that expects clean cameras. Read DAVIS as a generalization probe, not as a head-to-head ranking.
"""

from __future__ import annotations

import glob
import math
import os
from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image

from .benchmark_4dgt import BenchmarkClipBatch, BenchmarkClipSpec

DAVIS_DEFAULT_ROOT = "datasets/DAVIS"
DAVIS_RES = "480p"
# The MODAL 480p shape only. 86 of the 90 sequences are 854x480, but four are
# wider (bike-packing 910, cat-girl 911, disc-jockey 1138, shooting 1152) — two
# of them in the val split. Use ``davis_image_shapes`` so those four render at
# their own aspect instead of being squeezed into the majority's.
DAVIS_IMAGE_SHAPE = (352, 624)
DAVIS_FPS = 24.0


@dataclass(frozen=True)
class DavisClipSpec:
    """One DAVIS window. ``start`` is a native frame index; ``window`` is even."""
    label: str          # the DAVIS sequence name, e.g. "cows"
    sequence: str
    start: int
    window: int


def davis_sequences(root: str = DAVIS_DEFAULT_ROOT, split: str = "val") -> list[str]:
    """Sequence names for a DAVIS 2017 split ('val', 'train', or 'all')."""
    if split == "all":
        return sorted(os.listdir(os.path.join(root, "JPEGImages", DAVIS_RES)))
    listing = os.path.join(root, "ImageSets", "2017", f"{split}.txt")
    if not os.path.exists(listing):
        raise FileNotFoundError(f"unknown DAVIS split {split!r}: {listing} missing")
    with open(listing) as file:
        return [line.strip() for line in file if line.strip()]


def davis_frame_paths(sequence: str, root: str = DAVIS_DEFAULT_ROOT) -> list[str]:
    paths = sorted(glob.glob(
        os.path.join(root, "JPEGImages", DAVIS_RES, sequence, "*.jpg")))
    if not paths:
        raise FileNotFoundError(f"no DAVIS frames for {sequence} under {root}")
    return paths


def davis_native_hw(sequence: str, root: str = DAVIS_DEFAULT_ROOT) -> tuple[int, int]:
    """(H, W) of the sequence's 480p frames, read from the first JPEG."""
    with Image.open(davis_frame_paths(sequence, root)[0]) as image:
        return image.height, image.width


def davis_image_shapes(sequence: str, root: str = DAVIS_DEFAULT_ROOT,
                       nominal_size: int = 504, model_multiple: int = 16
                       ) -> tuple[tuple[int, int], tuple[int, int]]:
    """Per-sequence (model H/W, 4DGT-reference H/W) at the sequence's OWN aspect.

    Same rule as ``benchmark_4dgt.benchmark_image_shapes`` / ``hypernerf_image_shapes``.
    DAVIS is entirely landscape, but four sequences are wider than the modal
    854x480: ``shooting`` is 1152x480 (2.400), which a shared 352x624 (1.773)
    would compress horizontally by 26%.
    """
    if nominal_size <= 0 or model_multiple <= 0:
        raise ValueError("nominal_size and model_multiple must be positive")
    native_h, native_w = davis_native_hw(sequence, root)

    scale = math.sqrt(nominal_size ** 2 / (native_h * native_w))
    reference_h = max(56, int((native_h * scale) // 56 * 56 + 0.5))
    reference_w = max(56, int((native_w * scale) // 56 * 56 + 0.5))

    scale = math.sqrt((reference_h * reference_w) / (native_h * native_w))
    model_h = max(model_multiple, round(native_h * scale / model_multiple) * model_multiple)
    model_w = max(model_multiple, round(native_w * scale / model_multiple) * model_multiple)
    return (model_h, model_w), (reference_h, reference_w)


def select_davis_clips(root: str = DAVIS_DEFAULT_ROOT, split: str = "val",
                       window: int = 64, only: tuple[str, ...] = (),
                       start: int = 0,
                       full_capture_max: int = 0) -> list[DavisClipSpec]:
    """Every split sequence long enough for ``window`` native frames.

    Sequences that are too short are SKIPPED, not truncated or padded — a short
    clip would silently change the temporal extent the metric is averaged over.
    The caller is expected to log how many were dropped.

    ``full_capture_max`` > 0 switches to the whole-capture rule used everywhere
    else: each sequence gets its own length, capped, floored to a multiple of 8
    (4DGT's TLoD-L3 rearranges the frame axis with local_split=4 and both models
    must see identical frames). That keeps ALL 30 val sequences instead of the 16
    that clear a fixed 64-frame window — DAVIS runs 34-104 frames.
    """
    if window % 2:
        raise ValueError(f"window must be even (even inputs / odd targets), got {window}")
    clips = []
    for sequence in davis_sequences(root, split):
        if only and sequence not in only:
            continue
        n = len(davis_frame_paths(sequence, root))
        if full_capture_max:
            span = min(n - start, full_capture_max)
            span -= span % 8
            if span >= 8:
                clips.append(DavisClipSpec(sequence, sequence, start, span))
            continue
        if n < start + window:
            continue
        clips.append(DavisClipSpec(sequence, sequence, start, window))
    if not clips:
        raise ValueError(
            f"no DAVIS sequence in split={split!r} has {start}+{window} frames "
            f"(longest is 104); use a smaller window")
    return clips


def load_davis_images(spec: DavisClipSpec, root: str = DAVIS_DEFAULT_ROOT,
                      image_shape: tuple[int, int] = DAVIS_IMAGE_SHAPE
                      ) -> tuple[torch.Tensor, list[str]]:
    """(N,3,H,W) float RGB in [0,1] plus the native file names, for the window."""
    height, width = image_shape
    paths = davis_frame_paths(spec.sequence, root)[spec.start:spec.start + spec.window]
    if len(paths) != spec.window:
        raise AssertionError(
            f"{spec.sequence}: wanted {spec.window} frames from {spec.start}, got {len(paths)}")
    frames = []
    for path in paths:
        image = Image.open(path).convert("RGB").resize((width, height), Image.BILINEAR)
        array = np.asarray(image, dtype=np.uint8).copy()
        frames.append(torch.from_numpy(array).permute(2, 0, 1).float() / 255.0)
    return torch.stack(frames), [os.path.basename(p) for p in paths]


@torch.no_grad()
def predict_cameras(model, images: torch.Tensor, device: torch.device,
                    chunk: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Frozen-camera-head poses for a whole window: (N,4,4) c2w and (N,3,3) K_px.

    ONE forward over all N frames so inputs and targets land in a single
    coordinate frame — predicting them separately would give two unrelated
    frames and the render would be meaningless. ``encoding_to_camera`` returns
    w2c (3x4, OpenCV) plus pixel-unit intrinsics, so this inverts to the c2w the
    evaluator's batch contract expects.
    """
    from memento.utils.pose_enc import encoding_to_camera

    height, width = images.shape[-2:]
    batch = images[None].to(device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        pose_enc = model(batch)["pose_enc"]
    w2c_34, k_px = encoding_to_camera(pose_enc.float(), (height, width))
    w2c_34, k_px = w2c_34[0], k_px[0]                      # (N,3,4), (N,3,3)

    n = w2c_34.shape[0]
    w2c = torch.eye(4, device=w2c_34.device).repeat(n, 1, 1)
    w2c[:, :3, :4] = w2c_34
    c2w = torch.linalg.inv(w2c)
    if not torch.isfinite(c2w).all():
        raise RuntimeError("predicted cameras contain non-finite values")
    return c2w.cpu(), k_px.cpu()


def camera_cache_key(spec: DavisClipSpec, image_shape: tuple[int, int]) -> str:
    return f"{spec.sequence}|{spec.start}|{spec.window}|{image_shape[0]}x{image_shape[1]}"


def load_or_predict_cameras(cache_path: str | None, spec: DavisClipSpec,
                            model, images: torch.Tensor, device: torch.device,
                            image_shape: tuple[int, int]
                            ) -> tuple[torch.Tensor, torch.Tensor, bool]:
    """Shared frozen cameras: predict once, reuse forever. Returns (c2w, K, was_cached).

    A model-vs-4DGT comparison is only fair if BOTH models render from the
    same cameras. Re-predicting per evaluator would give each a slightly
    different set (bf16 GEMM tiles are not bit-reproducible across processes),
    so the first run freezes them to ``cache_path`` and every later run loads
    that file. A cache miss is announced by the caller, never silently refilled
    mid-comparison.
    """
    key = camera_cache_key(spec, image_shape)
    store: dict = {}
    if cache_path and os.path.exists(cache_path):
        store = torch.load(cache_path, map_location="cpu", weights_only=False)
        if key in store:
            entry = store[key]
            return entry["c2w"], entry["k_px"], True
    c2w, k_px = predict_cameras(model, images, device)
    if cache_path:
        store[key] = {"c2w": c2w, "k_px": k_px}
        tmp = f"{cache_path}.tmp"
        torch.save(store, tmp)
        os.replace(tmp, cache_path)
    return c2w, k_px, False


def davis_clip_batch(spec: DavisClipSpec, images: torch.Tensor, names: list[str],
                     c2w: torch.Tensor, k_px: torch.Tensor,
                     fps: float = DAVIS_FPS) -> BenchmarkClipBatch:
    """Assemble the even-input / odd-target batch the evaluator consumes.

    Same camera-0 novel-time split as the benchmark protocol — inputs are the even
    positions of the window, targets the odd ones — just at half the window
    length and on predicted cameras.
    """
    window = spec.window
    if images.shape[0] != window:
        raise AssertionError(f"{spec.sequence}: {images.shape[0]} images for window {window}")
    timestamps = torch.arange(window, dtype=torch.float32) / float(fps)
    timestamps = timestamps - timestamps[0]
    index = torch.arange(window, dtype=torch.long)

    even, odd = index[::2], index[1::2]

    def pack(sel: torch.Tensor) -> dict[str, torch.Tensor]:
        return {
            "image": images[sel],
            "extrinsics_c2w": c2w[sel].float(),
            "intrinsics_px": k_px[sel].float(),
            "timestamps": timestamps[sel],
            "index": sel.clone(),
        }

    meta = [
        {
            "dataset": "davis",
            "clip": spec.label,
            "sequence": spec.sequence,
            "view": ".",
            "native_index": int(spec.start + i),
            "image_name": names[int(i)],
            "kind": "time",
            "group": "time",
            # every record carries the two protocol deviations
            "cameras": "predicted",
            "window": window,
        }
        for i in odd
    ]
    benchmark_spec = BenchmarkClipSpec("davis", spec.label, spec.sequence,
                               spec.start, spec.start + window, (".",), len(meta))
    return BenchmarkClipBatch(benchmark_spec, pack(even), pack(odd), meta, None, 0)
