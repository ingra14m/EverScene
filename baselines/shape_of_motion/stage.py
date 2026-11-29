#!/usr/bin/env python3
"""Stage even-only TUM/DyCheck clips for Shape-of-Motion optimization.

The output follows Shape-of-Motion's ``data:custom``/``CasualDataset`` layout.
Only window positions 0,2,...,126 are copied into the optimization directory.
Odd RGB frames remain referenced by target metadata and are never passed to the
depth, mask, or TAPIR preprocessing pipeline.

DyCheck uses its public camera-0 LiDAR depth by default. TUM depth can come from
a ``<sequence>/depths_gt/<timestamp>.npz`` tree of metric depth maps that you prepare, or a JSON depth
manifest. The manifest can map each sequence to either a full-sequence list of
paths or a dictionary keyed by source image filename, stem, or native frame
index. Relative paths are resolved relative to the manifest. NPY/NPZ files are
assumed to contain metric depth unless ``--tum_depth_representation disparity``
is selected; PNG depth is divided by ``--tum_png_depth_scale``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from baselines.shape_of_motion.common import (  # noqa: E402
    ClipSpec,
    reference_image_shape,
    resolve_window,
    select_clips,
)


def _atomic_json(payload: dict, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as file:
        json.dump(payload, file, indent=2)
        file.write("\n")
    os.replace(temporary, path)


def _atomic_npz(path: Path, **arrays) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as file:
        np.savez(file, **arrays)
    os.replace(temporary, path)


def _padded_c2w(value) -> np.ndarray:
    matrix = np.asarray(value, dtype=np.float64)
    if matrix.shape == (3, 4):
        matrix = np.concatenate(
            [matrix, np.asarray([[0.0, 0.0, 0.0, 1.0]], dtype=np.float64)], axis=0)
    if matrix.shape != (4, 4):
        raise ValueError(f"camera pose must be 3x4 or 4x4, got {matrix.shape}")
    return matrix


def _frame_c2w(frame: dict, dataset: str) -> np.ndarray:
    if dataset != "dycheck" or "orientation" not in frame or "position" not in frame:
        return _padded_c2w(frame["transform_matrix"])

    orientation = np.asarray(frame["orientation"], dtype=np.float64)
    position = np.asarray(frame["position"], dtype=np.float64)
    w2c = np.eye(4, dtype=np.float64)
    w2c[:3, :3] = orientation
    w2c[:3, 3] = -orientation @ position
    c2w = np.linalg.inv(w2c)
    encoded = _padded_c2w(frame["transform_matrix"])
    if not np.allclose(c2w, encoded, atol=2e-5, rtol=2e-5):
        raise ValueError("DyCheck orientation/position disagrees with transform_matrix")
    return c2w


def _frame_intrinsics(frame: dict, shape: tuple[int, int]) -> np.ndarray:
    native_h = int(frame["h"])
    native_w = int(frame["w"])
    height, width = shape
    fx = float(frame.get("fx", frame.get("fl_x"))) * width / native_w
    fy = float(frame.get("fy", frame.get("fl_y"))) * height / native_h
    cx = float(frame["cx"]) * width / native_w
    cy = float(frame["cy"]) * height / native_h
    return np.asarray([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], np.float32)


def _read_frames(spec: ClipSpec, data_root: Path) -> tuple[list[dict], Path]:
    sequence_root = data_root / spec.dataset / spec.sequence
    transforms_root = sequence_root / "0" if spec.dataset == "dycheck" else sequence_root
    with (transforms_root / "transforms.json").open() as file:
        payload = json.load(file)
    frames = payload["frames"] if isinstance(payload, dict) else payload
    return frames, sequence_root


def _source_image_path(spec: ClipSpec, frame: dict, sequence_root: Path,
                       dycheck_source_root: Path) -> Path:
    if spec.dataset == "tum":
        path = sequence_root / frame["image_path"]
    else:
        path = dycheck_source_root / spec.sequence / "rgb" / "1x" / Path(
            frame["image_path"]).name
    if not path.is_file():
        raise FileNotFoundError(f"missing source RGB: {path}")
    return path.resolve()


def _resize_rgb(path: Path, shape: tuple[int, int]) -> np.ndarray:
    with Image.open(path) as image:
        array = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
    tensor = torch.from_numpy(array).permute(2, 0, 1)[None].float() / 255.0
    resized = F.interpolate(tensor, size=shape, mode="bilinear", align_corners=False)[0]
    return torch.floor(resized.clamp(0, 1) * 255.0 + 0.5).byte().permute(1, 2, 0).numpy()


def _resize_depth(depth: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    depth = np.asarray(depth, dtype=np.float32).squeeze()
    if depth.ndim != 2:
        raise ValueError(f"depth must reduce to HxW, got {depth.shape}")
    valid = np.isfinite(depth) & (depth > 0)
    depth = np.where(valid, depth, 0.0)
    values = torch.from_numpy(depth)[None, None]
    weights = torch.from_numpy(valid.astype(np.float32))[None, None]
    values = F.interpolate(values * weights, size=shape, mode="bilinear", align_corners=False)
    weights = F.interpolate(weights, size=shape, mode="bilinear", align_corners=False)
    output = torch.where(weights > 1e-6, values / weights.clamp_min(1e-6), 0.0)
    return output[0, 0].numpy().astype(np.float32)


def _load_depth_file(path: Path, representation: str, png_scale: float) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(path)
    suffix = path.suffix.lower()
    if suffix == ".npy":
        value = np.load(path)
    elif suffix == ".npz":
        with np.load(path) as archive:
            keys = [key for key in ("dpt", "depth", "depths") if key in archive]
            if len(keys) != 1:
                raise ValueError(
                    f"NPZ depth must contain exactly one recognized array "
                    f"(dpt/depth/depths), got {archive.files}: {path}"
                )
            value = archive[keys[0]].copy()
    else:
        with Image.open(path) as image:
            value = np.asarray(image, dtype=np.float32)
        value /= png_scale
    value = np.asarray(value, dtype=np.float32).squeeze()
    if representation == "disparity":
        value = np.where(value > 1e-8, 1.0 / np.maximum(value, 1e-8), 0.0)
    return value


def _manifest_sequences(payload: dict) -> dict:
    sequences = payload.get("sequences", payload)
    if not isinstance(sequences, dict):
        raise ValueError("depth manifest must contain a sequence dictionary")
    return sequences


def _manifest_depth_path(manifest: dict, manifest_path: Path, spec: ClipSpec,
                         frame: dict, native_index: int, window_position: int) -> Path | None:
    sequence = _manifest_sequences(manifest).get(spec.sequence)
    if sequence is None:
        return None
    if isinstance(sequence, list):
        if len(sequence) == 128:
            value = sequence[window_position]
        elif native_index < len(sequence):
            value = sequence[native_index]
        else:
            return None
    elif isinstance(sequence, dict):
        image_name = Path(frame["image_path"]).name
        candidates = (image_name, Path(image_name).stem, str(native_index))
        value = next((sequence[key] for key in candidates if key in sequence), None)
        if value is None:
            return None
    else:
        raise ValueError(f"invalid depth manifest entry for {spec.sequence}")
    path = Path(value)
    return path if path.is_absolute() else (manifest_path.parent / path).resolve()


def _stage_fingerprint(spec: ClipSpec, native_indices: list[int], shape: tuple[int, int],
                       source_paths: list[Path]) -> str:
    payload = {
        "dataset": spec.dataset,
        "clip": spec.label,
        "sequence": spec.sequence,
        "native_indices": native_indices,
        "shape": shape,
        "sources": [str(path) for path in source_paths],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def stage_clip(spec: ClipSpec, data_root: Path, dycheck_source_root: Path,
               output_root: Path, nominal_size: int, depth_manifest: dict | None,
               depth_manifest_path: Path | None, tum_depth_representation: str,
               tum_png_depth_scale: float, allow_missing_depth: bool,
               overwrite: bool, tum_depth_root: Path | None = None) -> dict:
    frames, sequence_root = _read_frames(spec, data_root)
    window = resolve_window(len(frames), spec.start, spec.stop)
    selected_frames = [frames[index] for index in window]
    native_h = int(selected_frames[0]["h"])
    native_w = int(selected_frames[0]["w"])
    shape = reference_image_shape(native_h, native_w, nominal_size)
    source_paths = [
        _source_image_path(spec, frame, sequence_root, dycheck_source_root)
        for frame in selected_frames
    ]
    fingerprint = _stage_fingerprint(spec, window, shape, source_paths)

    clip_root = output_root / spec.dataset / spec.label
    metadata_path = clip_root / "noveltime_metadata.json"
    if metadata_path.is_file() and not overwrite:
        with metadata_path.open() as file:
            existing = json.load(file)
        if existing.get("stage_fingerprint") != fingerprint:
            raise RuntimeError(
                f"staged inputs changed for {spec.dataset}/{spec.label}; use a new output "
                "root or rerun with --overwrite before generating TAPIR tracks"
            )
        tracks_dir = clip_root / "bootstapir" / "1x"
        track_files = sum(1 for _ in tracks_dir.glob("*.npy"))
        upgrading_tum_depth = (
            spec.dataset == "tum"
            and not existing.get("training_ready")
            and (depth_manifest is not None or tum_depth_root is not None)
        )
        if not upgrading_tum_depth:
            existing["tapir_files_found"] = track_files
            existing["tapir_ready"] = track_files == 64 * 64
            _atomic_json(existing, metadata_path)
            print(f"[shape-stage] reuse {spec.dataset}/{spec.label}")
            return existing

    tracks_dir = clip_root / "bootstapir" / "1x"
    if overwrite and tracks_dir.is_dir() and any(tracks_dir.glob("*.npy")):
        raise RuntimeError(
            f"refusing to overwrite staged RGB with existing TAPIR tracks: {tracks_dir}"
        )
    images_dir = clip_root / "images" / "1x"
    masks_dir = clip_root / "masks" / "1x"
    images_dir.mkdir(parents=True, exist_ok=True)
    masks_dir.mkdir(parents=True, exist_ok=True)
    tracks_dir.mkdir(parents=True, exist_ok=True)

    even_positions = list(range(0, 128, 2))
    odd_positions = list(range(1, 128, 2))
    input_c2ws = []
    input_intrinsics = []
    input_depths = []
    missing_depth = []
    for compressed_index, position in enumerate(even_positions):
        frame = selected_frames[position]
        name = f"{compressed_index:06d}.png"
        Image.fromarray(_resize_rgb(source_paths[position], shape)).save(images_dir / name)
        Image.fromarray(np.full(shape, 255, dtype=np.uint8)).save(masks_dir / name)
        input_c2ws.append(_frame_c2w(frame, spec.dataset))
        input_intrinsics.append(_frame_intrinsics(frame, shape))

        depth_path = None
        representation = "depth"
        if spec.dataset == "dycheck":
            source_name = Path(frame["image_path"]).stem + ".npy"
            depth_path = dycheck_source_root / spec.sequence / "depth" / "1x" / source_name
        elif tum_depth_root is not None:
            depth_path = (
                tum_depth_root / spec.sequence / "depths_gt" /
                (Path(frame["image_path"]).stem + ".npz")
            )
        elif depth_manifest is not None and depth_manifest_path is not None:
            depth_path = _manifest_depth_path(
                depth_manifest, depth_manifest_path, spec, frame,
                window[position], position)
            representation = tum_depth_representation
        if depth_path is None or not depth_path.is_file():
            missing_depth.append({
                "window_position": position,
                "native_index": window[position],
                "image_name": Path(frame["image_path"]).name,
                "expected_depth": str(depth_path) if depth_path is not None else None,
            })
        else:
            depth = _load_depth_file(depth_path, representation, tum_png_depth_scale)
            input_depths.append(_resize_depth(depth, shape))

    input_c2ws_array = np.asarray(input_c2ws, dtype=np.float32)
    input_intrinsics_array = np.asarray(input_intrinsics, dtype=np.float32)
    if not np.allclose(input_intrinsics_array, input_intrinsics_array[:1], atol=1e-5):
        raise ValueError(
            f"{spec.dataset}/{spec.label}: Shape-of-Motion custom loader requires fixed K")

    target_frames = [selected_frames[position] for position in odd_positions]
    target_c2ws = np.asarray([
        _frame_c2w(frame, spec.dataset) for frame in target_frames
    ], dtype=np.float32)
    target_intrinsics = np.asarray([
        _frame_intrinsics(frame, shape) for frame in target_frames
    ], dtype=np.float32)
    origin = float(selected_frames[0]["timestamp"])
    target_timestamps = np.asarray([
        float(frame["timestamp"]) - origin for frame in target_frames
    ], dtype=np.float64)
    target_paths = np.asarray([
        str(source_paths[position]) for position in odd_positions
    ], dtype=np.str_)
    target_names = np.asarray([
        Path(selected_frames[position]["image_path"]).name for position in odd_positions
    ], dtype=np.str_)
    _atomic_npz(
        clip_root / "noveltime_targets.npz",
        c2w=target_c2ws,
        intrinsics=target_intrinsics,
        timestamps=target_timestamps,
        window_positions=np.asarray(odd_positions, dtype=np.int64),
        native_indices=np.asarray([window[position] for position in odd_positions], np.int64),
        image_paths=target_paths,
        image_names=target_names,
    )

    training_ready = len(missing_depth) == 0
    scene_npz = clip_root / f"{spec.label}.npz"
    if training_ready:
        _atomic_npz(
            scene_npz,
            cam_c2w=input_c2ws_array,
            intrinsic=input_intrinsics_array[0],
            depths=np.asarray(input_depths, dtype=np.float32),
        )
    elif not allow_missing_depth:
        raise FileNotFoundError(
            f"{spec.dataset}/{spec.label}: {len(missing_depth)} input depths are missing; "
            "provide --tum_depth_manifest or pass --allow_missing_depth to stage RGB only"
        )

    track_files = sum(1 for _ in tracks_dir.glob("*.npy"))
    metadata = {
        "protocol": "shape-of-motion even-only pure novel-time v1",
        "adaptation": (
            "optimize 64 even camera-0 frames; interpolate learned motion bases at odd times"
        ),
        "dataset": spec.dataset,
        "clip": spec.label,
        "sequence": spec.sequence,
        "source_window_slice": [spec.start, spec.stop],
        "source_window_native_indices": window,
        "input_window_positions": even_positions,
        "input_native_indices": [window[position] for position in even_positions],
        "target_window_positions": odd_positions,
        "target_native_indices": [window[position] for position in odd_positions],
        "image_shape_hw": list(shape),
        "image_policy": "full native FOV; float bilinear resize; half-up PNG8",
        "camera_policy": "provided GT camera-0 K and c2w; fixed K over each clip",
        "mask_policy": "all foreground fallback; no target-derived segmentation",
        "depth_policy": (
            "public DyCheck camera-0 LiDAR, even inputs only"
            if spec.dataset == "dycheck"
            else (
                "4DGT protocol TUM depths_gt, even inputs only"
                if tum_depth_root is not None
                else f"external TUM manifest ({tum_depth_representation}), even inputs only"
            )
        ),
        "tum_depth_root": str(tum_depth_root) if tum_depth_root else None,
        "depth_manifest": str(depth_manifest_path) if depth_manifest_path else None,
        "missing_depth": missing_depth,
        "training_ready": training_ready,
        "scene_npz": str(scene_npz.resolve()) if training_ready else None,
        "target_npz": str((clip_root / "noveltime_targets.npz").resolve()),
        "expected_tapir_files": 64 * 64,
        "tapir_files_found": track_files,
        "tapir_ready": track_files == 64 * 64,
        "stage_fingerprint": fingerprint,
    }
    _atomic_json(metadata, metadata_path)
    state = "ready for TAPIR" if training_ready else "RGB staged; depth required"
    print(f"[shape-stage] {spec.dataset}/{spec.label}: {state} @ {shape[0]}x{shape[1]}")
    return metadata


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_root", default="data/4dgt_eval")
    parser.add_argument("--dycheck_source_root", default=str(REPO_ROOT / "iphone"))
    parser.add_argument("--output", default="outputs/shape_of_motion_stage")
    parser.add_argument("--datasets", nargs="+", choices=("tum", "dycheck"),
                        default=("tum", "dycheck"))
    parser.add_argument("--only", nargs="*", default=())
    parser.add_argument("--nominal_size", type=int, default=504)
    parser.add_argument("--tum_depth_manifest", type=Path)
    parser.add_argument(
        "--tum_depth_root", type=Path,
        help="root containing <sequence>/depths_gt/<RGB timestamp>.npz")
    parser.add_argument("--tum_depth_representation", choices=("depth", "disparity"),
                        default="depth")
    parser.add_argument("--tum_png_depth_scale", type=float, default=5000.0)
    parser.add_argument("--allow_missing_depth", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.nominal_size <= 0 or args.tum_png_depth_scale <= 0:
        raise ValueError("nominal_size and tum_png_depth_scale must be positive")
    if args.tum_depth_manifest is not None and args.tum_depth_root is not None:
        raise ValueError("use either --tum_depth_manifest or --tum_depth_root, not both")
    manifest = None
    manifest_path = None
    if args.tum_depth_manifest is not None:
        manifest_path = args.tum_depth_manifest.resolve()
        with manifest_path.open() as file:
            manifest = json.load(file)

    specs = select_clips(tuple(args.datasets), tuple(args.only))
    output = Path(args.output).resolve()
    results = []
    for spec in specs:
        results.append(stage_clip(
            spec=spec,
            data_root=Path(args.data_root).resolve(),
            dycheck_source_root=Path(args.dycheck_source_root).resolve(),
            output_root=output,
            nominal_size=args.nominal_size,
            depth_manifest=manifest,
            depth_manifest_path=manifest_path,
            tum_depth_representation=args.tum_depth_representation,
            tum_png_depth_scale=args.tum_png_depth_scale,
            allow_missing_depth=args.allow_missing_depth,
            overwrite=args.overwrite,
            tum_depth_root=(
                args.tum_depth_root.resolve() if args.tum_depth_root is not None else None
            ),
        ))
    _atomic_json({
        "clips": [f"{item['dataset']}/{item['clip']}" for item in results],
        "training_ready": all(item["training_ready"] for item in results),
        "tapir_ready": all(item["tapir_ready"] for item in results),
        "clip_metadata": [
            str(output / item["dataset"] / item["clip"] / "noveltime_metadata.json")
            for item in results
        ],
    }, output / "manifest.json")


if __name__ == "__main__":
    main()
