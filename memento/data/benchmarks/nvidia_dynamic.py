"""NVIDIA Dynamic Scenes (flow3d/shape-of-motion repackaging) — held-out VIEWS.

The camera files use the same Nerfies schema as HyperNeRF (orientation = w2c
rotation, position = camera centre, focal_length / principal_point /
pixel_aspect_ratio, ``scene.json`` scale), so ``memento/data/benchmarks/hypernerf.py``
is the sibling to read for those conventions. What is genuinely different here
is the PROTOCOL, and it is different in two ways that matter.

1. THE SPLIT IS OVER VIEWS, NOT TIME. ``splits/train.json`` is camera 0 at every
   time step; ``splits/val.json`` is cameras 1/2/3 at those SAME time steps. So
   the dataset's own task is: ingest one monocular video, render three unseen
   viewpoints. Every other probe in this repo (TUM, DyCheck-as-run, DAVIS,
   HyperNeRF) is camera-0 novel-TIME, where the held-out frames sit between
   frames the model saw. This one holds out the viewpoint instead, which is a
   strictly harder and more informative question for a Gaussian NVS head.
   ``task="time"`` reproduces the familiar even-in/odd-out camera-0 split on the
   same captures so the two can be read side by side.

2. EVERY CAMERA IS STATIC. Measured on Balloon1: each of the four cameras has
   exactly zero position span across all 192 frames, and the held-out cameras
   sit 0.064-0.087 world units (~0.10-0.13 m after ``scale``) from camera 0 with
   2.4-3.0 degrees of relative rotation. The model infers geometry from parallax
   across its input window; a static input camera supplies NONE, so depth has to
   come entirely from the monocular prior. That is not a mild domain shift, it
   is a structurally different regime from anything in the training mix, and any
   number from this probe should be read with that stated.

Distortion coefficients are all zero in these captures, so unlike HyperNeRF
there is no undistortion question to answer.
"""

from __future__ import annotations

import glob
import json
import math
import os
from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image

from .benchmark_4dgt import BenchmarkClipBatch, BenchmarkClipSpec

NVIDIA_DEFAULT_ROOT = "datasets/nvidia_dynamic_scenes"
# 1x is 940x496; the 2x downsample (470x248) is BELOW the model's render height, so
# reading it would upsample into the model. Always start from 1x.
NVIDIA_RGB = "1x"
# The captures are 30 fps handheld-rig video. Exposed because it scales the
# temporal axis the Gaussian lifespans live on.
NVIDIA_FPS = 30.0
NVIDIA_TRAIN_CAMERA = 0


@dataclass(frozen=True)
class NvidiaClipSpec:
    label: str
    sequence: str
    start: int         # index into the sorted train time_ids
    window: int
    task: str          # "view" (held-out cameras) or "time" (camera-0 even/odd)


def nvidia_sequences(root: str = NVIDIA_DEFAULT_ROOT) -> list[str]:
    """Scene directories that finished extracting with a usable split."""
    if not os.path.isdir(root):
        raise FileNotFoundError(f"NVIDIA root {root} missing")
    out = []
    for name in sorted(os.listdir(root)):
        directory = os.path.join(root, name)
        if (os.path.isfile(os.path.join(directory, "splits", "train.json"))
                and os.path.isfile(os.path.join(directory, "splits", "val.json"))
                and os.path.isdir(os.path.join(directory, "camera"))):
            out.append(name)
    return out


def _split(sequence: str, root: str, which: str) -> dict:
    with open(os.path.join(root, sequence, "splits", f"{which}.json")) as file:
        return json.load(file)


def nvidia_train_ids(sequence: str, root: str = NVIDIA_DEFAULT_ROOT) -> list[str]:
    """Camera-0 frame ids ordered by time_id."""
    split = _split(sequence, root, "train")
    order = sorted(range(len(split["frame_names"])), key=lambda i: split["time_ids"][i])
    return [split["frame_names"][i] for i in order]


def nvidia_val_cameras(sequence: str, root: str = NVIDIA_DEFAULT_ROOT) -> list[int]:
    return sorted(set(_split(sequence, root, "val")["camera_ids"]))


def nvidia_val_ids_by_time(sequence: str, root: str = NVIDIA_DEFAULT_ROOT
                           ) -> dict[int, list[str]]:
    """time_id -> the held-out frame ids at that instant, ordered by camera."""
    split = _split(sequence, root, "val")
    out: dict[int, list[tuple[int, str]]] = {}
    for name, camera, time in zip(split["frame_names"], split["camera_ids"],
                                  split["time_ids"]):
        out.setdefault(int(time), []).append((int(camera), name))
    return {t: [n for _, n in sorted(v)] for t, v in out.items()}


def nvidia_time_ids(sequence: str, root: str = NVIDIA_DEFAULT_ROOT) -> list[int]:
    return sorted(_split(sequence, root, "train")["time_ids"])


def nvidia_native_hw(sequence: str, root: str = NVIDIA_DEFAULT_ROOT) -> tuple[int, int]:
    """(H, W) as the camera files declare it. Nerfies stores image_size as (W, H)."""
    cameras = sorted(glob.glob(os.path.join(root, sequence, "camera", "*.json")))
    if not cameras:
        raise FileNotFoundError(f"no camera json for {sequence}")
    width, height = (int(v) for v in json.load(open(cameras[0]))["image_size"])
    return height, width


def nvidia_image_shapes(sequence: str, root: str = NVIDIA_DEFAULT_ROOT,
                        nominal_size: int = 504, model_multiple: int = 16
                        ) -> tuple[tuple[int, int], tuple[int, int]]:
    """Per-sequence (model H/W, 4DGT-reference H/W) at the capture's own aspect.

    Identical rule to ``benchmark_4dgt.benchmark_image_shapes`` /
    ``hypernerf_image_shapes``. Derived per sequence on principle even though
    these captures happen to share one resolution — a shared constant would
    silently stretch 14 of the 17 HyperNeRF captures.
    """
    if nominal_size <= 0 or model_multiple <= 0:
        raise ValueError("nominal_size and model_multiple must be positive")
    native_h, native_w = nvidia_native_hw(sequence, root)

    scale = math.sqrt(nominal_size ** 2 / (native_h * native_w))
    reference_h = max(56, int((native_h * scale) // 56 * 56 + 0.5))
    reference_w = max(56, int((native_w * scale) // 56 * 56 + 0.5))

    scale = math.sqrt((reference_h * reference_w) / (native_h * native_w))
    model_h = max(model_multiple, round(native_h * scale / model_multiple) * model_multiple)
    model_w = max(model_multiple, round(native_w * scale / model_multiple) * model_multiple)
    return (model_h, model_w), (reference_h, reference_w)


def select_nvidia_clips(root: str = NVIDIA_DEFAULT_ROOT, window: int = 64,
                        start: int = 0, only: tuple[str, ...] = (),
                        task: str = "view",
                        full_capture_max: int = 0) -> list[NvidiaClipSpec]:
    """Fixed-``window`` clips, or — with ``full_capture_max`` — whole captures.

    ``full_capture_max`` > 0 gives every sequence its own length, capped at that
    many frames: the same rule the TUM/DyCheck benchmark uses. It matters here
    because these captures run 96-204 camera-0 frames (3.2-6.8 s), so a uniform
    window either wastes most of the long ones or DROPS the short ones — the
    fixed-window path below skips any sequence shorter than ``start + window``.
    """
    if task not in ("view", "time"):
        raise ValueError(f"task must be 'view' or 'time', got {task!r}")
    if task == "time" and window % 2:
        raise ValueError(f"time task needs an even window, got {window}")
    clips = []
    for sequence in nvidia_sequences(root):
        if only and sequence not in only:
            continue
        available = len(nvidia_train_ids(sequence, root))
        if full_capture_max:
            span = min(available - start, full_capture_max)
            if task == "time":
                # multiple of 8, so the input half is a multiple of 4: 4DGT's TLoD-L3
                # rearranges the frame axis with local_split=4 and refuses anything
                # else. Both models must see the SAME frames, so the constraint is
                # applied here rather than in the 4DGT evaluator.
                span -= span % 8
            if span < 8:
                continue
            clips.append(NvidiaClipSpec(sequence, sequence, start, span, task))
            continue
        if available < start + window:
            continue
        clips.append(NvidiaClipSpec(sequence, sequence, start, window, task))
    if not clips:
        raise ValueError(f"no NVIDIA sequence has {start}+{window} frames under {root}")
    return clips


def _camera(path: str):
    cam = json.load(open(path))
    rotation = np.asarray(cam["orientation"], dtype=np.float64)   # world -> camera
    position = np.asarray(cam["position"], dtype=np.float64)      # camera centre
    fx = float(cam["focal_length"])
    fy = fx * float(cam.get("pixel_aspect_ratio", 1.0))
    cx, cy = (float(v) for v in cam["principal_point"])
    width, height = (int(v) for v in cam["image_size"])
    return rotation, position, fx, fy, cx, cy, (height, width)


def _load_frames(sequence: str, root: str, ids: list[str], hw: tuple[int, int],
                 rgb: str, scene_scale: float):
    """(images, c2w, K_px, native names) for a list of frame ids."""
    height, width = hw
    seq_dir = os.path.join(root, sequence)
    images, c2ws, ks, names = [], [], [], []
    for fid in ids:
        image_path = os.path.join(seq_dir, "rgb", rgb, f"{fid}.png")
        if not os.path.exists(image_path):
            raise FileNotFoundError(image_path)
        rotation, position, fx, fy, cx, cy, (nh, nw) = _camera(
            os.path.join(seq_dir, "camera", f"{fid}.json"))
        image = Image.open(image_path).convert("RGB").resize((width, height), Image.BILINEAR)
        images.append(torch.from_numpy(
            np.asarray(image, dtype=np.uint8).copy()).permute(2, 0, 1).float() / 255.0)

        c2w = np.eye(4, dtype=np.float64)
        c2w[:3, :3] = rotation.T           # orientation is world->camera
        c2w[:3, 3] = position * scene_scale
        c2ws.append(c2w)

        sx, sy = width / nw, height / nh
        ks.append(np.array([[fx * sx, 0.0, cx * sx],
                            [0.0, fy * sy, cy * sy],
                            [0.0, 0.0, 1.0]], dtype=np.float64))
        names.append(f"{fid}.png")
    return (torch.stack(images),
            torch.from_numpy(np.stack(c2ws)).float(),
            torch.from_numpy(np.stack(ks)).float(),
            names)


def load_nvidia_clip(spec: NvidiaClipSpec, root: str = NVIDIA_DEFAULT_ROOT,
                     image_shape: tuple[int, int] | None = None,
                     fps: float = NVIDIA_FPS, rgb: str = NVIDIA_RGB,
                     scene_scale: float | None = None) -> BenchmarkClipBatch:
    """One clip in either the held-out-VIEW or the camera-0 novel-TIME protocol."""
    if image_shape is None:
        image_shape, _ = nvidia_image_shapes(spec.sequence, root)
    if scene_scale is None:
        scene_scale = float(json.load(
            open(os.path.join(root, spec.sequence, "scene.json")))["scale"])

    train_ids = nvidia_train_ids(spec.sequence, root)[spec.start:spec.start + spec.window]
    if len(train_ids) != spec.window:
        raise AssertionError(
            f"{spec.sequence}: wanted {spec.window} frames from {spec.start}, "
            f"got {len(train_ids)}")
    times = nvidia_time_ids(spec.sequence, root)[spec.start:spec.start + spec.window]
    origin = float(times[0])

    def seconds(values) -> torch.Tensor:
        return torch.tensor([(float(t) - origin) / float(fps) for t in values],
                            dtype=torch.float32)

    if spec.task == "time":
        # The familiar camera-0 split: even positions in, odd positions out.
        images, c2w, k_px, names = _load_frames(
            spec.sequence, root, train_ids, image_shape, rgb, scene_scale)
        index = torch.arange(spec.window, dtype=torch.long)
        even, odd = index[::2], index[1::2]
        stamps = seconds(times)

        def pack(sel):
            return {"image": images[sel], "extrinsics_c2w": c2w[sel],
                    "intrinsics_px": k_px[sel], "timestamps": stamps[sel],
                    "index": sel.clone()}

        target_meta = [
            {"dataset": "nvidia", "clip": spec.label, "sequence": spec.sequence,
             "view": "0", "native_index": int(spec.start + i),
             "image_name": names[int(i)], "kind": "time", "group": "time",
             "task": "time", "window": spec.window}
            for i in odd
        ]
        benchmark_spec = BenchmarkClipSpec("nvidia", spec.label, spec.sequence, spec.start,
                                   spec.start + spec.window, ("0",), len(target_meta))
        return BenchmarkClipBatch(benchmark_spec, pack(even), pack(odd), target_meta, None, 0)

    # task == "view": all window frames of camera 0 in, the held-out cameras out.
    by_time = nvidia_val_ids_by_time(spec.sequence, root)
    target_ids, target_times, target_cams = [], [], []
    for time in times:
        for fid in by_time.get(int(time), []):
            target_ids.append(fid)
            target_times.append(time)
            target_cams.append(fid.split("_")[0])
    if not target_ids:
        raise ValueError(f"{spec.sequence}: no held-out views over times "
                         f"{times[0]}..{times[-1]}")

    in_images, in_c2w, in_k, _ = _load_frames(
        spec.sequence, root, train_ids, image_shape, rgb, scene_scale)
    tg_images, tg_c2w, tg_k, tg_names = _load_frames(
        spec.sequence, root, target_ids, image_shape, rgb, scene_scale)

    input_pack = {"image": in_images, "extrinsics_c2w": in_c2w,
                  "intrinsics_px": in_k, "timestamps": seconds(times),
                  "index": torch.arange(spec.window, dtype=torch.long)}
    target_pack = {"image": tg_images, "extrinsics_c2w": tg_c2w,
                   "intrinsics_px": tg_k, "timestamps": seconds(target_times),
                   "index": torch.arange(len(target_ids), dtype=torch.long)}
    target_meta = [
        {"dataset": "nvidia", "clip": spec.label, "sequence": spec.sequence,
         "view": camera, "native_index": int(time), "image_name": name,
         # 'kind' stays "time" so the shared reporter's grouping keeps working;
         # 'task' is what distinguishes this from every other probe.
         "kind": "time", "group": "view", "task": "view",
         "cameras_static": True, "window": spec.window}
        for camera, time, name in zip(target_cams, target_times, tg_names)
    ]
    benchmark_spec = BenchmarkClipSpec(
        "nvidia", spec.label, spec.sequence, spec.start, spec.start + spec.window,
        tuple(str(c) for c in nvidia_val_cameras(spec.sequence, root)), len(target_meta))
    return BenchmarkClipBatch(benchmark_spec, input_pack, target_pack, target_meta, None, 0)
