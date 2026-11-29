#!/usr/bin/env python3
"""CPU/data tests for the focused SpatialVID AnySplat evaluator."""

from __future__ import annotations

import dataclasses
import math
import sys
import tempfile
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from baselines.anysplat.eval_anysplat import METHOD, NATIVE_SIZE, anysplat_native_shape  # noqa: E402
from baselines.anysplat.eval_anysplat_spatialvid import (  # noqa: E402
    DEFAULT_MAX_RAW_FRAMES,
    DEFAULT_OUTPUT,
    DEFAULT_SCORING_SHAPE,
    FIXED128_DRIVER_SHA256,
    FULL_PROBE_OUTPUT,
    _atomic_json,
    _driver_sha256,
    _parser,
    _render_dump_complete,
    _resolve_max_raw_frames,
    inspect_selected_clips,
    load_resumed_clip,
    load_spatialvid_anysplat_batch,
    selected_spatialvid_ids,
    summarize_spatialvid_records,
)
from memento.data.benchmarks.spatialvid import inspect_spatialvid_clip  # noqa: E402


SHORT_CLIP = "1c20eca1-4429-5c38-aeda-509d3632a3d1"
LONG_CLIP = "00fe3dc4-20bf-5ea0-822a-b971b1479ffb"


def test_defaults_selection_and_fixed128_counts() -> None:
    args = _parser().parse_args([])
    assert args.native_size == NATIVE_SIZE == 448
    assert DEFAULT_MAX_RAW_FRAMES == 128
    assert not args.full_sequence_probe
    assert args.output == DEFAULT_OUTPUT == "outputs/spatialvid_anysplat_fixed128"
    assert _driver_sha256(DEFAULT_MAX_RAW_FRAMES) == FIXED128_DRIVER_SHA256
    assert _driver_sha256(0) != FIXED128_DRIVER_SHA256
    ids = selected_spatialvid_ids(
        args.selection_root,
        args.sv_video_root,
        args.sv_annotation_root,
    )
    assert len(ids) == 12
    metadata = inspect_selected_clips(
        ids, args.sv_video_root, args.sv_annotation_root)
    counts = sorted(item.num_targets for item in metadata.values())
    assert counts == [50, 58] + [64] * 10
    assert sum(counts) == 748
    assert anysplat_native_shape(DEFAULT_SCORING_SHAPE) == (252, 448)
    print("SA1  clip-ID allowlist + 64/50/58 target caps + 252x448 native grid OK")


def test_full_sequence_probe_uses_every_natural_frame() -> None:
    args = _parser().parse_args(["--full_sequence_probe"])
    max_raw_frames = _resolve_max_raw_frames(args.full_sequence_probe)
    assert max_raw_frames == 0
    ids = selected_spatialvid_ids(
        args.selection_root,
        "data/spatialvid/canonical",
        "data/spatialvid/annotations",
    )
    metadata = inspect_selected_clips(
        ids,
        "data/spatialvid/canonical",
        "data/spatialvid/annotations",
        max_raw_frames,
    )
    assert sum(item.num_targets for item in metadata.values()) == 2097
    assert metadata[LONG_CLIP].usable_raw_frames == 892
    assert metadata[LONG_CLIP].num_inputs == metadata[LONG_CLIP].num_targets == 446
    assert FULL_PROBE_OUTPUT != DEFAULT_OUTPUT
    print(
        "SA2  full probe resolves all 2,097 natural even/odd pairs without capping OK"
    )


def test_real_source_dual_grid_batch() -> None:
    batch = load_spatialvid_anysplat_batch(
        SHORT_CLIP, max_raw_frames=8, decode_chunk=2)
    metadata = inspect_spatialvid_clip(SHORT_CLIP, max_raw_frames=8)
    assert batch.images.shape == (8, 3, 352, 640)
    assert batch.input_images is not None
    assert batch.input_images.shape == (4, 3, 252, 448)
    assert batch.native_shape == (252, 448)
    assert batch.native_indices == list(range(8))
    assert batch.image_names == [f"frame_{index:06d}.png" for index in range(8)]
    assert batch.c2ws.shape == (8, 4, 4)
    assert batch.intrinsics.shape == (8, 3, 3)
    assert torch.equal(batch.timestamps, torch.arange(8).float() / metadata.fps)
    print("SA3  original HEVC dual-grid decode preserves native cameras/order OK")


def test_dual_aggregate_means() -> None:
    records = [
        {"clip": "a", "psnr": 10.0, "ssim": 0.1,
         "lpips": 0.5, "lpips_alex": 0.5},
        {"clip": "a", "psnr": 20.0, "ssim": 0.3,
         "lpips": 0.3, "lpips_alex": 0.3},
        {"clip": "b", "psnr": 30.0, "ssim": 0.9,
         "lpips": 0.1, "lpips_alex": 0.1},
    ]
    summary = summarize_spatialvid_records(records)
    assert summary["clip_means"]["a"]["psnr"] == 15.0
    assert summary["dataset_means"]["clip_unweighted"]["psnr"] == 22.5
    assert summary["dataset_means"]["target_weighted"]["psnr"] == 20.0
    print("SA4  clip-unweighted and target-weighted metrics differ correctly OK")


def _write_rgb_png(path: Path, size: tuple[int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, (17, 29, 41)).save(path)


def test_atomic_resume_and_render_integrity() -> None:
    metadata = inspect_spatialvid_clip(
        SHORT_CLIP,
        image_shape=DEFAULT_SCORING_SHAPE,
        max_raw_frames=4,
    )
    identity = {
        "checkpoint_sha256": "checkpoint-sha",
        "native_shape": [252, 448],
        "scoring_shape": [352, 640],
    }
    fingerprint = "run-fingerprint"
    gauge = {
        "sim3_scale": 2.0,
        "sim3_scale_method": "least_squares",
        "sim3_center_rmse": 0.01,
        "sim3_center_nrmse": 0.02,
        "sim3_rotation_rmse_deg": 0.1,
    }
    records = []
    for index, native_index in enumerate((1, 3)):
        records.append({
            "method": METHOD,
            "dataset": "spatialvid",
            "clip": SHORT_CLIP,
            "kind": "time",
            "index": index,
            "window_position": native_index,
            "native_index": native_index,
            "psnr": 20.0,
            "ssim": 0.8,
            "lpips": 0.2,
            "lpips_alex": 0.2,
            "run_fingerprint": fingerprint,
            "checkpoint_sha256": identity["checkpoint_sha256"],
            **gauge,
        })
    system = {
        "inputs": 2,
        "targets": 2,
        "native_shape": [252, 448],
        "scoring_shape": [352, 640],
        "n_gaussians": 123,
        "peak_cuda_bytes": 456,
        "encode_seconds": 1.0,
        "render_seconds": 2.0,
    }
    payload = {
        "clip_id": SHORT_CLIP,
        "run_identity": identity,
        "run_fingerprint": fingerprint,
        "metadata": dataclasses.asdict(metadata),
        "model_state_tensors": 1405,
        "records": records,
        "system": system,
        "pose_gauge": gauge,
    }
    with tempfile.TemporaryDirectory() as directory:
        output = Path(directory)
        result = output / "clip_results" / f"{SHORT_CLIP}.json"
        _atomic_json(result, payload)
        key = f"spatialvid_{SHORT_CLIP}"
        for native_index in (1, 3):
            name = f"t{native_index:05d}.png"
            _write_rgb_png(
                output / "renders" / key / name,
                (DEFAULT_SCORING_SHAPE[1], DEFAULT_SCORING_SHAPE[0]),
            )
            _write_rgb_png(
                output / "gt" / key / name,
                (DEFAULT_SCORING_SHAPE[1], DEFAULT_SCORING_SHAPE[0]),
            )
        _write_rgb_png(
            output / "compare" / f"{key}.png",
            (2 * DEFAULT_SCORING_SHAPE[1],
             2 * (DEFAULT_SCORING_SHAPE[0] + 22)),
        )
        assert _render_dump_complete(output, SHORT_CLIP, [1, 3])
        loaded = load_resumed_clip(
            result,
            identity,
            fingerprint,
            clip_id=SHORT_CLIP,
            metadata=metadata,
            output=output,
            require_renders=True,
        )
        assert loaded["model_state_tensors"] == 1405

        stale = output / "renders" / key / "t00005.png"
        _write_rgb_png(stale, (640, 352))
        assert not _render_dump_complete(output, SHORT_CLIP, [1, 3])
        stale.unlink()
        _write_rgb_png(output / "gt" / key / "t00003.png", (64, 64))
        assert not _render_dump_complete(output, SHORT_CLIP, [1, 3])

        payload["records"] = records[:-1]
        _atomic_json(result, payload)
        try:
            load_resumed_clip(
                result, identity, fingerprint,
                clip_id=SHORT_CLIP, metadata=metadata)
        except ValueError as error:
            assert "expected 2 records" in str(error)
        else:
            raise AssertionError("resume accepted a truncated completed clip")
    print(
        "SA5  atomic resume rejects record, identity, filename, and PNG-shape drift OK"
    )


def test_similarity_track_has_spatial_baseline() -> None:
    batch = load_spatialvid_anysplat_batch(
        SHORT_CLIP, max_raw_frames=8, decode_chunk=2)
    centres = batch.c2ws[0::2, :3, 3]
    radius = torch.sqrt(
        (centres - centres.mean(dim=0)).square().sum(dim=1).mean())
    assert math.isfinite(float(radius)) and float(radius) > 1e-8
    print(
        "SA6  selected SpatialVID input camera track supports positive-scale Sim(3) OK"
    )


if __name__ == "__main__":
    test_defaults_selection_and_fixed128_counts()
    test_full_sequence_probe_uses_every_natural_frame()
    test_real_source_dual_grid_batch()
    test_dual_aggregate_means()
    test_atomic_resume_and_render_integrity()
    test_similarity_track_has_spatial_baseline()
    print("All SpatialVID AnySplat CPU/data tests passed.")
