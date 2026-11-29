#!/usr/bin/env python3
"""CPU/config tests for the focused SpatialVID CUT3R evaluator."""

from __future__ import annotations

import dataclasses
import json
import math
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from baselines.cut3r.eval_cut3r_spatialvid import (  # noqa: E402
    DEFAULT_MAX_RAW_FRAMES,
    DEFAULT_OUTPUT,
    DEFAULT_SCORING_SHAPE,
    FULL_PROBE_OUTPUT,
    METHOD_NAME,
    _atomic_json,
    _parser,
    _resolve_max_raw_frames,
    _validate_fixed128_cap,
    cut3r_native_shape,
    inspect_selected_clips,
    load_resumed_clip,
    load_spatialvid_cut3r_batches,
    selected_spatialvid_ids,
    summarize_spatialvid_records,
)


SHORT_CLIP = "1c20eca1-4429-5c38-aeda-509d3632a3d1"
LONG_CLIP = "00fe3dc4-20bf-5ea0-822a-b971b1479ffb"


def test_defaults_selection_counts_and_native_grid() -> None:
    args = _parser().parse_args([])
    assert args.max_raw_frames == DEFAULT_MAX_RAW_FRAMES == 128
    assert not args.full_sequence_probe
    assert args.output == DEFAULT_OUTPUT == "outputs/spatialvid_cut3r_fixed128"
    assert cut3r_native_shape() == (288, 512)
    ids = selected_spatialvid_ids(
        args.selection_root,
        "data/spatialvid/videos",
        "data/spatialvid/annotations",
    )
    metadata = inspect_selected_clips(
        ids,
        "data/spatialvid/videos",
        "data/spatialvid/annotations",
        args.max_raw_frames,
    )
    counts = sorted(item.num_targets for item in metadata.values())
    assert len(ids) == 12
    assert counts == [50, 58] + [64] * 10
    assert sum(counts) == 748
    assert metadata[SHORT_CLIP].num_targets == 50
    print("SC1 clip-ID allowlist + 10x64, 50, 58 + native 288x512 grid OK")


def test_full_sequence_probe_uses_every_natural_frame() -> None:
    args = _parser().parse_args(["--full_sequence_probe"])
    assert _resolve_max_raw_frames(args.max_raw_frames, args.full_sequence_probe) == 0
    ids = selected_spatialvid_ids(
        args.selection_root,
        "data/spatialvid/canonical",
        "data/spatialvid/annotations",
    )
    metadata = inspect_selected_clips(
        ids,
        "data/spatialvid/canonical",
        "data/spatialvid/annotations",
        0,
    )
    assert sum(item.num_targets for item in metadata.values()) == 2097
    assert metadata[LONG_CLIP].usable_raw_frames == 892
    assert metadata[LONG_CLIP].num_inputs == metadata[LONG_CLIP].num_targets == 446
    assert FULL_PROBE_OUTPUT != DEFAULT_OUTPUT
    try:
        _resolve_max_raw_frames(64, True)
    except ValueError as error:
        assert "cannot be combined" in str(error)
    else:
        raise AssertionError("accepted a capped full-sequence probe")
    print("SC2 full probe resolves all 2,097 natural even/odd pairs without capping OK")


def test_original_hevc_dual_grid_loader() -> None:
    native, scoring = load_spatialvid_cut3r_batches(
        SHORT_CLIP,
        "data/spatialvid/videos",
        "data/spatialvid/annotations",
        max_raw_frames=8,
        decode_chunk=2,
    )
    assert native.input["image"].shape == (4, 3, 288, 512)
    assert scoring.target["image"].shape == (4, 3, *DEFAULT_SCORING_SHAPE)
    assert native.input["index"].tolist() == [0, 2, 4, 6]
    assert native.target["index"].tolist() == [1, 3, 5, 7]
    assert [meta["native_index"] for meta in native.target_meta] == [1, 3, 5, 7]
    print("SC3 original HEVC supplies native CUT3R inputs and common-grid odd GT OK")


def test_dual_aggregation() -> None:
    records = [
        {"clip": "a", "psnr": 10.0, "ssim": 0.1, "lpips": 0.5, "lpips_alex": 0.5},
        {"clip": "a", "psnr": 20.0, "ssim": 0.3, "lpips": 0.3, "lpips_alex": 0.3},
        {"clip": "b", "psnr": 30.0, "ssim": 0.9, "lpips": 0.1, "lpips_alex": 0.1},
    ]
    summary = summarize_spatialvid_records(records)
    assert summary["clip_means"]["a"]["psnr"] == 15.0
    assert summary["dataset_means"]["clip_unweighted"]["psnr"] == 22.5
    assert summary["dataset_means"]["target_weighted"]["psnr"] == 20.0
    print("SC4 clip-unweighted and target-weighted means differ correctly OK")


def test_fixed_cap_and_strict_resume_integrity() -> None:
    _validate_fixed128_cap(2)
    _validate_fixed128_cap(128)
    for invalid in (0, 127, 130):
        try:
            _validate_fixed128_cap(invalid)
        except ValueError as error:
            assert "even value" in str(error)
        else:
            raise AssertionError(f"accepted unsafe fixed-prefix cap {invalid}")

    metadata = inspect_selected_clips(
        [SHORT_CLIP],
        "data/spatialvid/videos",
        "data/spatialvid/annotations",
        128,
    )[SHORT_CLIP]
    identity = {
        "driver": "test",
        "native_shape": [288, 512],
        "scoring_shape": [352, 640],
    }
    records = [
        {
            "dataset": "spatialvid",
            "clip": SHORT_CLIP,
            "method": METHOD_NAME,
            "kind": "time",
            "index": index,
            "native_index": native_index,
            "psnr": 20.0,
            "ssim": 0.8,
            "lpips": 0.2,
            "lpips_alex": 0.2,
        }
        for index, native_index in enumerate(range(1, metadata.usable_raw_frames, 2))
    ]
    system = {
        "inputs": 50,
        "targets": 50,
        "native_shape": [288, 512],
        "scoring_shape": [352, 640],
        "encode_seconds": 5.0,
        "peak_cuda_bytes": 6_523_066_368,
        "self_query_psnr": 15.0,
        "sim3_scale": 1.0,
        "sim3_center_nrmse": 0.1,
        "n_gaussians": None,
    }
    payload = {
        "clip_id": SHORT_CLIP,
        "run_identity": identity,
        "metadata": dataclasses.asdict(metadata),
        "model_info": {
            "tensor_count": 100,
            "parameter_count": 1000,
            "rgb_head_tensors": 10,
            "ray_map_tensors": 10,
        },
        "records": records,
        "system": system,
    }
    with tempfile.TemporaryDirectory() as directory:
        output = Path(directory)
        path = output / "clip.json"
        key = f"spatialvid_{SHORT_CLIP}"
        render_dir = output / "renders" / key
        gt_dir = output / "gt" / key
        compare = output / "compare" / f"{key}.png"
        render_dir.mkdir(parents=True)
        gt_dir.mkdir(parents=True)
        compare.parent.mkdir(parents=True)
        for native_index in range(1, metadata.usable_raw_frames, 2):
            name = f"t{native_index:05d}.png"
            (render_dir / name).touch()
            (gt_dir / name).touch()
        compare.touch()
        _atomic_json(path, payload)
        loaded = load_resumed_clip(
            path,
            identity,
            clip_id=SHORT_CLIP,
            metadata=metadata,
            output=output,
            require_renders=True,
        )
        assert len(loaded["records"]) == 50

        changed = json.loads(path.read_text(encoding="utf-8"))
        changed["records"] = records[:-1]
        _atomic_json(path, changed)
        try:
            load_resumed_clip(path, identity, clip_id=SHORT_CLIP, metadata=metadata)
        except ValueError as error:
            assert "expected 50 records" in str(error)
        else:
            raise AssertionError("resume accepted a truncated completed clip")

        _atomic_json(path, payload)
        (render_dir / "stale.png").touch()
        try:
            load_resumed_clip(
                path,
                identity,
                clip_id=SHORT_CLIP,
                metadata=metadata,
                output=output,
                require_renders=True,
            )
        except ValueError as error:
            assert "render dump" in str(error)
        else:
            raise AssertionError("resume accepted a stale PNG set")

        system["sim3_center_nrmse"] = math.inf
        payload["system"] = system
        # Write raw JSON here because the production atomic writer correctly refuses Inf.
        path.write_text(json.dumps(payload) + "\n", encoding="utf-8")
        try:
            load_resumed_clip(path, identity, clip_id=SHORT_CLIP, metadata=metadata)
        except ValueError as error:
            assert "sim3_center_nrmse" in str(error)
        else:
            raise AssertionError("resume accepted a non-finite Sim(3) diagnostic")
    print("SC5 cap + checkpoint/protocol/records/system/render resume guards OK")


if __name__ == "__main__":
    test_defaults_selection_counts_and_native_grid()
    test_full_sequence_probe_uses_every_natural_frame()
    test_original_hevc_dual_grid_loader()
    test_dual_aggregation()
    test_fixed_cap_and_strict_resume_integrity()
    print("All SpatialVID CUT3R CPU/config tests passed.")
