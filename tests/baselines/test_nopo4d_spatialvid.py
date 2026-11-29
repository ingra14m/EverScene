#!/usr/bin/env python3
"""CPU/config tests for the focused SpatialVID NoPo4D evaluator."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from baselines.nopo4d.eval_nopo4d import encoder_shape, normalized_times  # noqa: E402
from baselines.nopo4d.eval_nopo4d_spatialvid import (  # noqa: E402
    DEFAULT_MAX_RAW_FRAMES,
    DEFAULT_OUTPUT,
    DEFAULT_SCORING_SHAPE,
    FULL_PROBE_OUTPUT,
    _atomic_json,
    _parser,
    _resolved_max_raw_frames,
    _run_identity,
    _validate_fixed128_cap,
    inspect_selected_clips,
    load_resumed_clip,
    selected_spatialvid_ids,
    summarize_spatialvid_records,
)


CANONICAL_VIDEO_ROOT = "data/spatialvid/canonical"
ANNOTATION_ROOT = "data/spatialvid/annotations"


def test_defaults_selection_and_real_frame_caps() -> None:
    args = _parser().parse_args([])
    assert args.max_raw_frames == DEFAULT_MAX_RAW_FRAMES == 128
    assert not args.full_sequence_probe
    assert args.output == DEFAULT_OUTPUT == "outputs/spatialvid_nopo4d_fixed128"
    assert FULL_PROBE_OUTPUT != DEFAULT_OUTPUT
    ids = selected_spatialvid_ids(
        args.selection_root,
        "data/spatialvid/videos",
        "data/spatialvid/annotations",
    )
    assert len(ids) == 12
    metadata = inspect_selected_clips(
        ids,
        "data/spatialvid/videos",
        "data/spatialvid/annotations",
        args.max_raw_frames,
    )
    assert sum(item.num_targets for item in metadata.values()) == 748
    assert metadata["00fe3dc4-20bf-5ea0-822a-b971b1479ffb"].num_targets == 64
    assert metadata["1c20eca1-4429-5c38-aeda-509d3632a3d1"].num_targets == 50
    assert metadata["3f9d77dc-18c4-5786-b043-17446cb74601"].num_targets == 58
    assert encoder_shape(*DEFAULT_SCORING_SHAPE) == (364, 644)
    print("SN1 defaults + clip-ID allowlist + 64/50/58 caps + encoder grid OK")


def test_explicit_full_sequence_plan_and_identity() -> None:
    args = _parser().parse_args(
        [
            "--full_sequence_probe",
            "--sv_video_root",
            CANONICAL_VIDEO_ROOT,
        ]
    )
    assert _resolved_max_raw_frames(args) == 0
    ids = selected_spatialvid_ids(
        args.selection_root, CANONICAL_VIDEO_ROOT, ANNOTATION_ROOT
    )
    metadata = inspect_selected_clips(
        ids, CANONICAL_VIDEO_ROOT, ANNOTATION_ROOT, max_raw_frames=0
    )
    assert sum(item.num_inputs for item in metadata.values()) == 2097
    assert sum(item.num_targets for item in metadata.values()) == 2097
    longest = metadata["00fe3dc4-20bf-5ea0-822a-b971b1479ffb"]
    assert longest.num_inputs == longest.num_targets == 446

    with tempfile.TemporaryDirectory() as directory:
        ckpt_dir = Path(directory)
        (ckpt_dir / "config.json").write_text("{}\n", encoding="utf-8")
        (ckpt_dir / "model.safetensors").write_bytes(b"test")
        full_identity = _run_identity(args, ckpt_dir)
        fixed_identity = _run_identity(_parser().parse_args([]), ckpt_dir)
        result = ckpt_dir / "fixed-result.json"
        _atomic_json(
            result,
            {
                "run_identity": fixed_identity,
                "records": [{"clip": "x", "psnr": 1.0}],
                "system": {"inputs": 1, "targets": 1},
            },
        )
        try:
            load_resumed_clip(result, full_identity)
        except RuntimeError as error:
            assert "different checkpoint or protocol" in str(error)
        else:
            raise AssertionError("full probe resumed a fixed-prefix result")
    assert full_identity["driver"] == "spatialvid_nopo4d_full_probe_v1"
    assert full_identity["max_raw_frames"] == 0
    assert fixed_identity["driver"] == "spatialvid_nopo4d_fixed128_v1"
    assert fixed_identity["max_raw_frames"] == 128
    assert full_identity != fixed_identity
    print("SN2 explicit natural 446/446 + 2097/2097 full probe and identity split OK")


def test_joint_time_normalization_and_dual_aggregation() -> None:
    inputs = torch.tensor([0.0, 2.0, 4.0])
    targets = torch.tensor([1.0, 3.0, 5.0])
    t_in, t_target = normalized_times(inputs, targets)
    assert torch.allclose(t_in, torch.tensor([0.0, 0.4, 0.8]))
    assert torch.allclose(t_target, torch.tensor([0.2, 0.6, 1.0]))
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
    print("SN3 joint [0,1] clock + clip/target-weighted means OK")


def test_resume_identity_and_system_guard() -> None:
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "clip.json"
        identity = {"checkpoint": "nopo4d", "max_raw_frames": 128}
        _atomic_json(path, {
            "clip_id": "x",
            "run_identity": identity,
            "records": [{"clip": "x", "psnr": 1.0}],
            "system": {"n_gaussians": 123},
        })
        assert load_resumed_clip(path, identity)["system"]["n_gaussians"] == 123
        payload = json.loads(path.read_text(encoding="utf-8"))
        assert payload["run_identity"] == identity
        try:
            load_resumed_clip(path, {**identity, "max_raw_frames": 64})
        except RuntimeError as error:
            assert "different checkpoint or protocol" in str(error)
        else:
            raise AssertionError("resume accepted a mismatched protocol")
    print("SN4 per-clip resume identity + system diagnostics guard OK")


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

    args = _parser().parse_args([])
    clip_id = "1c20eca1-4429-5c38-aeda-509d3632a3d1"
    metadata = inspect_selected_clips(
        [clip_id],
        "data/spatialvid/videos",
        "data/spatialvid/annotations",
        args.max_raw_frames,
    )[clip_id]
    identity = {"driver": "test", "max_raw_frames": 128}
    records = [
        {
            "clip": clip_id, "method": "NoPo4D released", "kind": "time",
            "index": index, "native_index": native_index,
            "psnr": 20.0, "ssim": 0.8, "lpips": 0.2, "lpips_alex": 0.2,
        }
        for index, native_index in enumerate(range(1, metadata.usable_raw_frames, 2))
    ]
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "clip.json"
        payload = {
            "clip_id": clip_id,
            "run_identity": identity,
            "metadata": metadata.__dict__,
            "model_info": {"tensor_count": 808, "da3_preset": "da3-large"},
            "records": records,
            "system": {"inputs": 50, "targets": 50},
        }
        _atomic_json(path, payload)
        loaded = load_resumed_clip(
            path, identity, clip_id=clip_id, metadata=metadata)
        assert len(loaded["records"]) == 50
        payload["records"] = records[:-1]
        _atomic_json(path, payload)
        try:
            load_resumed_clip(path, identity, clip_id=clip_id, metadata=metadata)
        except ValueError as error:
            assert "expected 50 records" in str(error)
        else:
            raise AssertionError("resume accepted a truncated completed clip")
    print("SN5 fixed-128 OOM guard + exact resumed record integrity OK")


if __name__ == "__main__":
    test_defaults_selection_and_real_frame_caps()
    test_explicit_full_sequence_plan_and_identity()
    test_joint_time_normalization_and_dual_aggregation()
    test_resume_identity_and_system_guard()
    test_fixed_cap_and_strict_resume_integrity()
    print("All SpatialVID NoPo4D CPU/config tests passed.")
