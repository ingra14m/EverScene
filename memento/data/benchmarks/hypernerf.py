"""HyperNeRF (v0.1) interp captures — long-sequence novel-time evaluation.

Unlike DAVIS, HyperNeRF ships REAL per-frame cameras, so this is a clean
generalization test: the only protocol change from TUM/DyCheck is the window
length, which is exactly the point — these captures run 330 to 1734 frames and
the model was trained with a 64-frame context.

Format (per sequence directory):
  camera/<id>.json   orientation (3x3), position (3,), focal_length,
                     principal_point, pixel_aspect_ratio, image_size
  rgb/{2x,4x,8x,16x}/<id>.png
  metadata.json      per-id time_id / warp_id / appearance_id / camera_id
  dataset.json       ids / train_ids / val_ids   (val_ids is EMPTY in the
                     released zips, so the held-out split is constructed here
                     the same way the TUM/DyCheck protocol does it: even in,
                     odd out)
  scene.json         scale / center / near / far

Conventions worth stating because getting any of them wrong is silent:

  1. c2w = [R^T | position]. HyperNeRF's ``orientation`` is the WORLD-TO-CAMERA
     rotation and ``position`` is the camera centre in world coordinates
     (verified: R R^T = I to 7e-8, det = +1, smooth trajectory).
  2. fx = focal_length, fy = focal_length * pixel_aspect_ratio, and the
     principal point is NOT the image centre (e.g. 984.3/490.2 on a 1920x1072
     frame). Both are carried through and rescaled to the render shape.
  3. TIMESTAMPS COME FROM ``time_id``, NOT the frame index. cut-lemon1 has 1661
     frames spanning time_id 0..2370 — roughly 30% of the capture is missing,
     so indexing by position would compress those gaps and hand the motion model
     a wrong time axis.
  4. CAMERA POSITIONS ARE SCALED TO METRES by ``scene.json``'s ``scale``
     (0.04 on every released capture). The raw positions span 7-11 world units,
     which is 0.29-0.44 m once scaled — consistent with the handheld sweep the
     captures describe and with ``near``/``far`` (0.003-4.1), which are already
     metric. Feeding the raw units instead makes the camera baseline ~25x too
     large relative to the depth the frozen teacher predicts; the symptom is
     ``anchor_scale_fit`` saturating at its 1.5 ceiling and the exposure fit
     at its 0.5 floor, and the render degrades badly.
  5. UNDISTORTION IS OFF BY DEFAULT (``undistort=False``). The captures carry
     distortion coefficients, but the released ``rgb/`` frames are ALREADY
     rectified: applying cv2.undistort on top re-distorts an already-pinhole
     image and lowers PSNR without sharpening the render. The option is kept
     for captures that ship raw frames; it undistorts both the input and the
     GT it is scored against, so the metric stays self-consistent.
"""

from __future__ import annotations

import glob
import json
import math
import os
from dataclasses import dataclass

import cv2
import numpy as np
import torch
from PIL import Image

from .benchmark_4dgt import BenchmarkClipBatch, BenchmarkClipSpec

HYPERNERF_DEFAULT_ROOT = "datasets/hypernerf-v0.1/ex"
HYPERNERF_RGB = "2x"
# Not a default — kept only so an explicit --image_size-style override still has
# a name. 14 of the 17 released captures are PORTRAIT (1072x1920, and tamping at
# 2160x3840); forcing them into this landscape shape would stretch them ~3.2x
# horizontally. Derive per sequence with ``hypernerf_image_shapes``.
HYPERNERF_LEGACY_IMAGE_SHAPE = (352, 624)
# HyperNeRF handheld captures; time_id is a frame counter on the ORIGINAL
# capture clock, so this converts it to seconds. Exposed as a flag because it
# scales the temporal axis the Gaussian lifespans live on.
HYPERNERF_FPS = 30.0


@dataclass(frozen=True)
class HyperNerfClipSpec:
    label: str
    sequence: str      # directory name under root, e.g. "cut-lemon1"
    start: int         # position in the sorted id list, not a time_id
    window: int


def hypernerf_sequences(root: str = HYPERNERF_DEFAULT_ROOT) -> list[str]:
    if not os.path.isdir(root):
        raise FileNotFoundError(f"HyperNeRF root {root} missing (unzip the captures first)")
    return sorted(d for d in os.listdir(root)
                  if os.path.isdir(os.path.join(root, d, "camera")))


def hypernerf_ids(sequence: str, root: str = HYPERNERF_DEFAULT_ROOT,
                  camera_id: int = 0) -> list[str]:
    """Frame ids for ONE camera, ordered by time_id.

    The vrig/broom captures are two-camera rigs whose ids are ``left1_*`` and
    ``right1_*``; plain lexical sort puts every left frame before every right
    one, so a window near the start happens to land on camera 0 but any later
    ``start`` silently crosses into the second view and breaks the camera-0
    novel-time protocol. Filtering on ``camera_id`` and sorting on ``time_id``
    makes that impossible instead of merely unlikely.
    """
    seq_dir = os.path.join(root, sequence)
    meta = json.load(open(os.path.join(seq_dir, "metadata.json")))
    ids = [os.path.splitext(os.path.basename(p))[0]
           for p in glob.glob(os.path.join(seq_dir, "camera", "*.json"))]
    ids = [i for i in ids if meta[i]["camera_id"] == camera_id]
    return sorted(ids, key=lambda i: (meta[i]["time_id"], i))


def hypernerf_native_hw(sequence: str, root: str = HYPERNERF_DEFAULT_ROOT) -> tuple[int, int]:
    """(H, W) of the capture as the camera files declare it. HyperNeRF stores (W, H)."""
    seq_dir = os.path.join(root, sequence)
    cameras = sorted(glob.glob(os.path.join(seq_dir, "camera", "*.json")))
    if not cameras:
        raise FileNotFoundError(f"no camera json under {seq_dir}")
    width, height = (int(v) for v in json.load(open(cameras[0]))["image_size"])
    return height, width


def hypernerf_image_shapes(sequence: str, root: str = HYPERNERF_DEFAULT_ROOT,
                           nominal_size: int = 504, model_multiple: int = 16
                           ) -> tuple[tuple[int, int], tuple[int, int]]:
    """Per-sequence (model H/W, 4DGT-reference H/W) at the capture's OWN aspect.

    Byte-for-byte the rule ``benchmark_4dgt.benchmark_image_shapes`` applies to
    TUM/DyCheck — a ``nominal_size**2`` budget, floored to 56-multiples for the
    4DGT reference shape, then re-solved at that pixel count on
    ``model_multiple`` for the model. Duplicated here instead of imported because
    that function reads a ``transforms.json`` HyperNeRF does not have.

    THIS MUST BE PER SEQUENCE. 14 of the 17 released captures are portrait
    (1072x1920; tamping is 2160x3840) and 3 are landscape (1920x1072). A single
    shared landscape shape would stretch the portrait ones ~3.2x horizontally,
    which both feeds the backbone out-of-distribution content and makes the
    rendered video look squashed. Portrait resolves to model (640, 352) /
    reference (672, 336); landscape to model (352, 640) / reference (336, 672).
    """
    if nominal_size <= 0 or model_multiple <= 0:
        raise ValueError("nominal_size and model_multiple must be positive")
    native_h, native_w = hypernerf_native_hw(sequence, root)

    scale = math.sqrt(nominal_size ** 2 / (native_h * native_w))
    reference_h = max(56, int((native_h * scale) // 56 * 56 + 0.5))
    reference_w = max(56, int((native_w * scale) // 56 * 56 + 0.5))

    scale = math.sqrt((reference_h * reference_w) / (native_h * native_w))
    model_h = max(model_multiple, round(native_h * scale / model_multiple) * model_multiple)
    model_w = max(model_multiple, round(native_w * scale / model_multiple) * model_multiple)
    return (model_h, model_w), (reference_h, reference_w)


def select_hypernerf_clips(root: str = HYPERNERF_DEFAULT_ROOT, window: int = 64,
                           start: int = 0, only: tuple[str, ...] = ()
                           ) -> list[HyperNerfClipSpec]:
    if window % 2:
        raise ValueError(f"window must be even (even inputs / odd targets), got {window}")
    clips = []
    for sequence in hypernerf_sequences(root):
        if only and sequence not in only:
            continue
        n = len(hypernerf_ids(sequence, root))
        if n < start + window:
            continue
        clips.append(HyperNerfClipSpec(sequence, sequence, start, window))
    if not clips:
        raise ValueError(
            f"no HyperNeRF sequence has {start}+{window} frames under {root}")
    return clips


def _camera(path: str):
    cam = json.load(open(path))
    R = np.asarray(cam["orientation"], dtype=np.float64)      # world -> camera
    p = np.asarray(cam["position"], dtype=np.float64)         # camera centre
    fx = float(cam["focal_length"])
    fy = fx * float(cam.get("pixel_aspect_ratio", 1.0))
    cx, cy = (float(v) for v in cam["principal_point"])
    width, height = (int(v) for v in cam["image_size"])       # HyperNeRF stores (W, H)
    k1, k2, k3 = (list(cam.get("radial_distortion", [0.0, 0.0, 0.0])) + [0.0, 0.0, 0.0])[:3]
    p1, p2 = (list(cam.get("tangential_distortion", [0.0, 0.0])) + [0.0, 0.0])[:2]
    # OpenCV ordering; nerfies applies the identical polynomial.
    dist = np.array([k1, k2, p1, p2, k3], dtype=np.float64)
    return R, p, fx, fy, cx, cy, (height, width), dist


def _undistort(rgb: np.ndarray, fx, fy, cx, cy, dist, src_hw):
    """Warp a raw capture frame onto the pinhole K the renderer assumes."""
    sh, sw = src_hw                                  # size of THIS array
    h1, w1 = rgb.shape[:2]
    s = w1 / sw                                      # e.g. rgb/2x -> 0.5 of the 1x intrinsics
    k = np.array([[fx * s, 0.0, cx * s],
                  [0.0, fy * s, cy * s],
                  [0.0, 0.0, 1.0]], dtype=np.float64)
    return cv2.undistort(rgb, k, dist, None, k)


def load_hypernerf_clip(spec: HyperNerfClipSpec, root: str = HYPERNERF_DEFAULT_ROOT,
                        image_shape: tuple[int, int] | None = None,
                        fps: float = HYPERNERF_FPS, rgb: str = HYPERNERF_RGB,
                        undistort: bool = False) -> BenchmarkClipBatch:
    """Even-input / odd-target novel-time batch on the capture's REAL cameras.

    ``image_shape=None`` (the default) derives the shape from THIS sequence's
    native aspect via ``hypernerf_image_shapes``; pass a tuple only to override.
    """
    if image_shape is None:
        image_shape, _ = hypernerf_image_shapes(spec.sequence, root)
    height, width = image_shape
    seq_dir = os.path.join(root, spec.sequence)
    ids = hypernerf_ids(spec.sequence, root)[spec.start:spec.start + spec.window]
    if len(ids) != spec.window:
        raise AssertionError(
            f"{spec.sequence}: wanted {spec.window} frames from {spec.start}, got {len(ids)}")
    meta_all = json.load(open(os.path.join(seq_dir, "metadata.json")))
    # scene.json's scale converts the capture's world units to metres; see the
    # module docstring (4) for what happens if this is skipped.
    scene_scale = float(json.load(open(os.path.join(seq_dir, "scene.json")))["scale"])

    images, c2ws, ks, times, names = [], [], [], [], []
    for fid in ids:
        image_path = os.path.join(seq_dir, "rgb", rgb, f"{fid}.png")
        if not os.path.exists(image_path):
            raise FileNotFoundError(image_path)
        R, p, fx, fy, cx, cy, (nh, nw), dist = _camera(
            os.path.join(seq_dir, "camera", f"{fid}.json"))
        raw = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.uint8)
        if undistort and np.abs(dist).max() > 0:
            raw = _undistort(raw, fx, fy, cx, cy, dist, (nh, nw))
        image = Image.fromarray(raw).resize((width, height), Image.BILINEAR)
        images.append(torch.from_numpy(
            np.asarray(image, dtype=np.uint8).copy()).permute(2, 0, 1).float() / 255.0)
        c2w = np.eye(4, dtype=np.float64)
        c2w[:3, :3] = R.T                # orientation is world->camera
        c2w[:3, 3] = p * scene_scale     # camera centre, world units -> metres
        c2ws.append(c2w)

        sx, sy = width / nw, height / nh
        ks.append(np.array([[fx * sx, 0.0, cx * sx],
                            [0.0, fy * sy, cy * sy],
                            [0.0, 0.0, 1.0]], dtype=np.float64))
        times.append(float(meta_all[fid]["time_id"]) / float(fps))
        names.append(f"{fid}.png")

    images = torch.stack(images)
    c2w_t = torch.from_numpy(np.stack(c2ws)).float()
    k_t = torch.from_numpy(np.stack(ks)).float()
    t_t = torch.tensor(times, dtype=torch.float32)
    t_t = t_t - t_t[0]
    index = torch.arange(spec.window, dtype=torch.long)
    even, odd = index[::2], index[1::2]

    def pack(sel):
        return {"image": images[sel], "extrinsics_c2w": c2w_t[sel],
                "intrinsics_px": k_t[sel], "timestamps": t_t[sel], "index": sel.clone()}

    target_meta = [
        {"dataset": "hypernerf", "clip": spec.label, "sequence": spec.sequence,
         "view": ".", "native_index": int(spec.start + i), "image_name": names[int(i)],
         "kind": "time", "group": "time", "window": spec.window}
        for i in odd
    ]
    benchmark_spec = BenchmarkClipSpec("hypernerf", spec.label, spec.sequence,
                               spec.start, spec.start + spec.window, (".",), len(target_meta))
    return BenchmarkClipBatch(benchmark_spec, pack(even), pack(odd), target_meta, None, 0)
