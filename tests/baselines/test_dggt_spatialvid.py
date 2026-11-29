#!/usr/bin/env python3
"""CPU/config tests for the focused SpatialVID DGGT evaluator."""

from __future__ import annotations

import tempfile
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from baselines.dggt.eval_dggt import dggt_time_axis, native_shape
from baselines.dggt.eval_dggt_spatialvid import (
    DEFAULT_MAX_RAW_FRAMES,
    DEFAULT_OUTPUT,
    DEFAULT_SCORING_SHAPE,
    FULL_PROBE_OUTPUT,
    METHOD_NAME,
    _atomic_json,
    _parser,
    _resolve_max_raw_frames,
    _validate_fixed128_cap,
    _validate_full_sequence_chunking,
    inspect_selected_clips,
    load_resumed_clip,
    selected_spatialvid_ids,
    summarize_spatialvid_records,
)


LONG_CLIP = "00fe3dc4-20bf-5ea0-822a-b971b1479ffb"


def test_defaults_selection_and_real_frame_caps() -> None:
    args = _parser().parse_args([])
    assert args.max_raw_frames == DEFAULT_MAX_RAW_FRAMES == 128
    assert not args.full_sequence_probe
    assert args.output == DEFAULT_OUTPUT == "outputs/spatialvid_dggt_fixed128"
    assert args.selection_root == "data/spatialvid/selected"
    assert args.chunk_frames == 32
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
    assert native_shape(*DEFAULT_SCORING_SHAPE) == (280, 518)
    print("SD1 defaults + clip-ID allowlist + 64/50/58 caps + DGGT grid OK")


def test_full_sequence_probe_requires_one_network_context() -> None:
    args = _parser().parse_args(["--full_sequence_probe"])
    assert _resolve_max_raw_frames(args.max_raw_frames, args.full_sequence_probe) == 0
    metadata = inspect_selected_clips(
        [LONG_CLIP],
        "data/spatialvid/canonical",
        "data/spatialvid/annotations",
        0,
    )
    item = metadata[LONG_CLIP]
    assert item.usable_raw_frames == 892
    assert item.num_inputs == item.num_targets == 446
    _validate_full_sequence_chunking(metadata, 446, True)
    try:
        _validate_full_sequence_chunking(metadata, 445, True)
    except ValueError as error:
        assert "at least 446" in str(error)
    else:
        raise AssertionError("accepted a windowed DGGT full-sequence probe")
    assert FULL_PROBE_OUTPUT != DEFAULT_OUTPUT
    print(
        "SD2 full probe uses all 446 inputs in one DGGT context or rejects the run OK"
    )


def test_dggt_clock_and_dual_aggregation() -> None:
    seconds = torch.tensor([0.0, 2.0, 4.0, 6.0])
    clock = dggt_time_axis(seconds, 0.0, 6.0, n_inputs=4)
    assert torch.allclose(clock, torch.tensor([0.0, 1 / 3, 2 / 3, 1.0]).double())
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
    print("SD3 released DGGT clock + clip/target-weighted means OK")


def test_fixed_cap_and_selection_guard() -> None:
    _validate_fixed128_cap(2)
    _validate_fixed128_cap(128)
    for invalid in (0, 127, 130):
        try:
            _validate_fixed128_cap(invalid)
        except ValueError as error:
            assert "even value" in str(error)
        else:
            raise AssertionError(f"accepted unsafe fixed-prefix cap {invalid}")
    try:
        selected_spatialvid_ids(
            "data/spatialvid/selected",
            "data/spatialvid/videos",
            "data/spatialvid/annotations",
            ("not-a-selected-uuid",),
        )
    except ValueError as error:
        assert "absent from selection_root" in str(error)
    else:
        raise AssertionError("accepted a clip outside the selected-clip allowlist")
    print("SD4 fixed-128 cap + selected-clip allowlist guard OK")


def test_strict_resume_integrity_and_render_manifest() -> None:
    args = _parser().parse_args([])
    clip_id = "1c20eca1-4429-5c38-aeda-509d3632a3d1"
    metadata = inspect_selected_clips(
        [clip_id],
        "data/spatialvid/videos",
        "data/spatialvid/annotations",
        args.max_raw_frames,
    )[clip_id]
    identity = {"driver": "test", "max_raw_frames": 128}
    native_indices = list(range(1, metadata.usable_raw_frames, 2))
    records = [
        {
            "clip": clip_id, "method": METHOD_NAME, "kind": "time",
            "index": index, "native_index": native_index,
            "psnr": 20.0, "ssim": 0.8, "lpips": 0.2, "lpips_alex": 0.2,
        }
        for index, native_index in enumerate(native_indices)
    ]
    system = {
        "inputs": metadata.num_inputs,
        "targets": metadata.num_targets,
        "native_shape": list(native_shape(*DEFAULT_SCORING_SHAPE)),
        "scoring_shape": list(DEFAULT_SCORING_SHAPE),
        "n_gaussians": 123,
        "chunks": 2,
    }
    with tempfile.TemporaryDirectory() as directory:
        output = Path(directory)
        path = output / "clip.json"
        key = f"spatialvid_{clip_id}"
        render_dir = output / "renders" / key
        gt_dir = output / "gt" / key
        render_dir.mkdir(parents=True)
        gt_dir.mkdir(parents=True)
        for native_index in native_indices:
            name = f"t{native_index:05d}.png"
            (render_dir / name).touch()
            (gt_dir / name).touch()
        (output / "compare").mkdir()
        (output / "compare" / f"{key}.png").touch()
        payload = {
            "clip_id": clip_id,
            "run_identity": identity,
            "metadata": metadata.__dict__,
            "records": records,
            "system": system,
        }
        _atomic_json(path, payload)
        loaded = load_resumed_clip(
            path,
            identity,
            clip_id=clip_id,
            metadata=metadata,
            output=output,
            require_renders=True,
        )
        assert len(loaded["records"]) == 50
        payload["records"] = records[:-1]
        _atomic_json(path, payload)
        try:
            load_resumed_clip(path, identity, clip_id=clip_id, metadata=metadata)
        except ValueError as error:
            assert "expected 50 records" in str(error)
        else:
            raise AssertionError("resume accepted a truncated completed clip")
    print("SD5 resume identity + records + system + render manifest guards OK")


if __name__ == "__main__":
    test_defaults_selection_and_real_frame_caps()
    test_full_sequence_probe_requires_one_network_context()
    test_dggt_clock_and_dual_aggregation()
    test_fixed_cap_and_selection_guard()
    test_strict_resume_integrity_and_render_manifest()
    print("All SpatialVID DGGT CPU/config tests passed.")
