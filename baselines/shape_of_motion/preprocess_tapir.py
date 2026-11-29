#!/usr/bin/env python3
# Portions adapted from TAPNet's PyTorch TAPIR as shipped in Shape of Motion (Apache-2.0,
# Copyright 2024 DeepMind Technologies Limited).

"""Generate even-only TAPIR tracks for staged Shape-of-Motion clips.

The released script recomputes video features for every roughly 128-point
chunk. This external runner preserves the released PyTorch TAPIR model and
coordinate conventions, caches query-independent video features once per
clip, and exposes both the outer point chunk and TAPIR's internal query chunk.
It only reads the 64 even RGB/mask files from the staging directory.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[2]
SHAPE_ROOT = REPO_ROOT / "third_party" / "shape-of-motion"
sys.path.insert(0, str(REPO_ROOT))

from baselines.shape_of_motion.common import select_clips  # noqa: E402


def _atomic_json(payload: dict, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as file:
        json.dump(payload, file, indent=2)
        file.write("\n")
    os.replace(temporary, path)


def _atomic_npy(value: np.ndarray, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as file:
        np.save(file, value)
    os.replace(temporary, path)


def _read_video(paths: list[Path]) -> np.ndarray:
    frames = []
    for path in paths:
        with Image.open(path) as image:
            frames.append(np.asarray(image.convert("RGB"), dtype=np.uint8).copy())
    return np.stack(frames)


def _read_masks(paths: list[Path]) -> np.ndarray:
    masks = []
    for path in paths:
        with Image.open(path) as image:
            masks.append(np.asarray(image.convert("L"), dtype=np.uint8) > 0)
    return np.stack(masks)


def _resize_video(video: np.ndarray, height: int, width: int,
                  device: torch.device) -> torch.Tensor:
    tensor = torch.from_numpy(video).permute(0, 3, 1, 2).float().to(device)
    tensor = F.interpolate(
        tensor, size=(height, width), mode="bilinear", align_corners=False,
        antialias=True)
    return (tensor.permute(0, 2, 3, 1) / 255.0 * 2.0 - 1.0)[None]


def _convert_grid_coordinates(coords: np.ndarray, input_size: tuple[int, int],
                              output_size: tuple[int, int]) -> np.ndarray:
    return coords * np.asarray(output_size) / np.asarray(input_size)


def _track_chunk(model, video: torch.Tensor, feature_grids, points: torch.Tensor,
                 model_query_chunk: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    query_features = model.get_query_features(
        video, False, points, feature_grids, refinement_resolutions=None)
    trajectories = model.estimate_trajectories(
        video.shape[-3:-1], False, feature_grids, query_features, points,
        model_query_chunk)
    stride = model.num_pips_iter
    tracks = torch.mean(torch.stack(trajectories["tracks"][stride::stride]), dim=0)
    occlusion = torch.mean(
        torch.stack(trajectories["occlusion"][stride::stride]), dim=0)
    expected_dist = torch.mean(
        torch.stack(trajectories["expected_dist"][stride::stride]), dim=0)
    return (
        tracks[0].float().cpu().numpy(),
        occlusion[0].float().cpu().numpy(),
        expected_dist[0].float().cpu().numpy(),
    )


def _configuration(args, metadata: dict, checkpoint: Path) -> dict:
    return {
        "protocol": "Shape-of-Motion TAPIR on 64 staged even frames",
        "stage_fingerprint": metadata["stage_fingerprint"],
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_bytes": checkpoint.stat().st_size,
        "grid_size": args.grid_size,
        "resize_height": args.resize_height,
        "resize_width": args.resize_width,
        "outer_query_chunk": args.outer_query_chunk,
        "model_query_chunk": args.model_query_chunk,
        "model_type": args.model_type,
    }


def _validate_stage(stage_dir: Path) -> tuple[dict, list[Path], list[Path]]:
    metadata_path = stage_dir / "noveltime_metadata.json"
    with metadata_path.open() as file:
        metadata = json.load(file)
    if metadata.get("input_window_positions") != list(range(0, 128, 2)):
        raise ValueError(f"stage is not the 64-even-frame protocol: {stage_dir}")
    image_paths = sorted((stage_dir / "images" / "1x").glob("*.png"))
    mask_paths = sorted((stage_dir / "masks" / "1x").glob("*.png"))
    expected_names = [f"{index:06d}.png" for index in range(64)]
    if [path.name for path in image_paths] != expected_names:
        raise ValueError(f"expected exactly 64 compressed even RGB files under {stage_dir}")
    if [path.name for path in mask_paths] != expected_names:
        raise ValueError(f"expected exactly 64 compressed even masks under {stage_dir}")
    return metadata, image_paths, mask_paths


@torch.inference_mode()
def process_clip(stage_dir: Path, checkpoint: Path, args, device: torch.device) -> dict:
    metadata, image_paths, mask_paths = _validate_stage(stage_dir)
    output_dir = stage_dir / "bootstapir" / "1x"
    output_dir.mkdir(parents=True, exist_ok=True)
    run_path = stage_dir / "tapir_run.json"
    config = _configuration(args, metadata, checkpoint)
    existing_outputs = list(output_dir.glob("*.npy"))
    if run_path.is_file():
        with run_path.open() as file:
            previous = json.load(file)
        previous_config = previous.get("configuration")
        if previous_config != config and existing_outputs:
            if not args.overwrite or args.max_queries or args.query_indices:
                raise RuntimeError(
                    "TAPIR configuration changed with existing tracks. Full --overwrite "
                    "without query limits is required to replace every query row."
                )
    elif existing_outputs and not args.overwrite:
        raise RuntimeError(
            f"found tracks without tapir_run.json under {output_dir}; pass --overwrite "
            "to establish one consistent runner configuration")

    sys.path.insert(0, str(SHAPE_ROOT / "preproc"))
    from tapnet_torch import tapir_model

    model = tapir_model.TAPIR(pyramid_level=1)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model = model.to(device).eval()
    torch.cuda.reset_peak_memory_stats(device)

    video_np = _read_video(image_paths)
    masks = _read_masks(mask_paths)
    num_frames, source_height, source_width = video_np.shape[:3]
    video = _resize_video(video_np, args.resize_height, args.resize_width, device)
    torch.cuda.synchronize(device)
    feature_start = time.perf_counter()
    feature_grids = model.get_feature_grids(
        video, False, refinement_resolutions=None)
    torch.cuda.synchronize(device)
    feature_seconds = time.perf_counter() - feature_start

    y, x = np.mgrid[0:source_height:args.grid_size, 0:source_width:args.grid_size]
    y_resized = y / (source_height - 1) * (args.resize_height - 1)
    x_resized = x / (source_width - 1) * (args.resize_width - 1)
    query_indices = list(args.query_indices) if args.query_indices else list(range(64))
    if any(index < 0 or index >= 64 for index in query_indices):
        raise ValueError("query_indices must be in [0, 63]")
    if not args.overwrite:
        query_indices = [
            index for index in query_indices
            if not all(
                (output_dir / f"{image_paths[index].stem}_{target.stem}.npy").is_file()
                for target in image_paths)
        ]
    if args.max_queries:
        query_indices = query_indices[:args.max_queries]

    processed = []
    for query_index in query_indices:
        query_name = image_paths[query_index].stem
        expected = [output_dir / f"{query_name}_{path.stem}.npy" for path in image_paths]
        if not args.overwrite and all(path.is_file() for path in expected):
            print(f"[shape-tapir] skip complete query {query_index:02d}", flush=True)
            continue

        points_all = np.stack(
            (query_index * np.ones_like(y), y_resized, x_resized), axis=-1)
        selected_mask = masks[query_index][y, x]
        query_points = points_all[selected_mask].astype(np.float32)
        chunk_outputs = []
        query_start = time.perf_counter()
        for begin in range(0, len(query_points), args.outer_query_chunk):
            points = torch.from_numpy(
                query_points[begin:begin + args.outer_query_chunk]
            )[None].to(device)
            tracks, occlusion, expected_dist = _track_chunk(
                model, video, feature_grids, points, args.model_query_chunk)
            tracks = _convert_grid_coordinates(
                tracks,
                (args.resize_width - 1, args.resize_height - 1),
                (source_width - 1, source_height - 1),
            )
            chunk_outputs.append(np.concatenate(
                (tracks, occlusion[..., None], expected_dist[..., None]), axis=-1))
        if chunk_outputs:
            output = np.concatenate(chunk_outputs, axis=0)
        else:
            output = np.zeros((0, num_frames, 4), dtype=np.float32)
        output[:, query_index, :2] = np.stack((x[selected_mask], y[selected_mask]), axis=-1)
        for target_index, path in enumerate(expected):
            _atomic_npy(output[:, target_index].astype(np.float32), path)
        seconds = time.perf_counter() - query_start
        processed.append(query_index)
        completed_queries = sum(
            all((output_dir / f"{source.stem}_{target.stem}.npy").is_file()
                for target in image_paths)
            for source in image_paths
        )
        _atomic_json({
            "configuration": config,
            "feature_seconds_last_process": feature_seconds,
            "completed_queries": completed_queries,
            "expected_queries": 64,
            "track_files_found": sum(1 for _ in output_dir.glob("*.npy")),
            "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved(device),
        }, run_path)
        print(
            f"[shape-tapir] {metadata['dataset']}/{metadata['clip']} query "
            f"{query_index:02d}: {len(query_points)} points in {seconds:.1f}s "
            f"({completed_queries}/64 complete)", flush=True)

    result = {
        "dataset": metadata["dataset"],
        "clip": metadata["clip"],
        "processed_queries": processed,
        "track_files_found": sum(1 for _ in output_dir.glob("*.npy")),
        "feature_seconds": feature_seconds,
        "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved(device),
    }
    del model, video, feature_grids
    torch.cuda.empty_cache()
    return result


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage_root", default="outputs/shape_of_motion_stage")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--datasets", nargs="+", choices=("tum", "dycheck"),
                        default=("tum", "dycheck"))
    parser.add_argument("--only", nargs="*", default=())
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--model_type", choices=("bootstapir",), default="bootstapir")
    parser.add_argument("--grid_size", type=int, default=4)
    parser.add_argument("--resize_height", type=int, default=256)
    parser.add_argument("--resize_width", type=int, default=256)
    parser.add_argument("--outer_query_chunk", type=int, default=4096)
    parser.add_argument("--model_query_chunk", type=int, default=64)
    parser.add_argument("--query_indices", type=int, nargs="*", default=())
    parser.add_argument("--max_queries", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    positive = (
        args.grid_size, args.resize_height, args.resize_width,
        args.outer_query_chunk, args.model_query_chunk,
    )
    if any(value <= 0 for value in positive) or args.max_queries < 0:
        raise ValueError("grid, resize, chunk values must be positive; max_queries >= 0")
    checkpoint = Path(args.checkpoint).resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("released PyTorch TAPIR preprocessing requires CUDA")
    torch.cuda.set_device(device)
    specs = select_clips(tuple(args.datasets), tuple(args.only))
    results = []
    for spec in specs:
        stage_dir = Path(args.stage_root).resolve() / spec.dataset / spec.label
        results.append(process_clip(stage_dir, checkpoint, args, device))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
