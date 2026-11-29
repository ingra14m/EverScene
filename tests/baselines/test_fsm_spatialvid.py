#!/usr/bin/env python3
"""CPU/config tests for the focused SpatialVID FSM evaluator."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from baselines.fsm.eval_fsm import evaluate_clip, fsm_native_shape
from baselines.fsm.eval_fsm_spatialvid import (
    DEFAULT_FSM_MAX_FRAMES,
    DEFAULT_MAX_RAW_FRAMES,
    DEFAULT_OUTPUT,
    DEFAULT_SCORING_SHAPE,
    FULL_PROBE_OUTPUT,
    _atomic_json,
    _parser,
    inspect_selected_clips,
    load_resumed_clip,
    selected_spatialvid_ids,
    summarize_spatialvid_records,
    validate_fsm_frame_budget,
)
from memento.data.benchmarks.benchmark_4dgt import BenchmarkClipBatch, BenchmarkClipSpec


def test_defaults_selection_and_real_frame_caps() -> None:
    args = _parser().parse_args([])
    assert args.max_raw_frames == DEFAULT_MAX_RAW_FRAMES == 128
    assert args.output == DEFAULT_OUTPUT == "outputs/spatialvid_fsm_fixed128"
    assert FULL_PROBE_OUTPUT != DEFAULT_OUTPUT
    assert args.selection_root == "data/spatialvid/selected"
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
    assert metadata["00fe3dc4-20bf-5ea0-822a-b971b1479ffb"].usable_raw_frames == 128
    assert metadata["1c20eca1-4429-5c38-aeda-509d3632a3d1"].usable_raw_frames == 100
    assert metadata["3f9d77dc-18c4-5786-b043-17446cb74601"].usable_raw_frames == 116
    assert fsm_native_shape(DEFAULT_SCORING_SHAPE, 256, 8) == (192, 344)
    print("SF1 defaults + clip-ID allowlist + 128/100/116 real frame caps OK")


def test_frame_budget_and_dual_aggregation() -> None:
    config = Path(
        "third_party/fast-spatial-mem/fsm/configs/inference/fsm_lvsm_inference.yaml"
    ).read_text(encoding="utf-8")
    assert DEFAULT_FSM_MAX_FRAMES == 256
    assert "\n  max_frames: 256\n" in config
    validate_fsm_frame_budget(128, DEFAULT_FSM_MAX_FRAMES)
    validate_fsm_frame_budget(256, DEFAULT_FSM_MAX_FRAMES)
    try:
        validate_fsm_frame_budget(258, DEFAULT_FSM_MAX_FRAMES)
    except ValueError as error:
        assert "max_frames=256" in str(error)
    else:
        raise AssertionError("FSM accepted a target timestamp beyond max_frames")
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
    print("SF2 max_frames guard + clip-unweighted/target-weighted means OK")


def test_natural_longest_clip_reports_released_horizon_failure() -> None:
    clip_id = "00fe3dc4-20bf-5ea0-822a-b971b1479ffb"
    args = _parser().parse_args(["--max_raw_frames", "0"])
    assert args.max_raw_frames == 0
    try:
        inspect_selected_clips(
            [clip_id],
            "data/spatialvid/canonical",
            "data/spatialvid/annotations",
            args.max_raw_frames,
        )
    except ValueError as error:
        message = str(error)
        assert clip_id in message
        assert "full-sequence probe requires 892 raw frames" in message
        assert "native times 0..891" in message
        assert "max_frames=256" in message
        assert "not CUDA OOM" in message
        assert "refusing to truncate or subsample" in message
    else:
        raise AssertionError("FSM accepted the 892-frame natural clip")
    print("SF3 natural longest clip reports the released 256-frame horizon OK")


def test_resume_identity_guard() -> None:
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "clip.json"
        identity = {"checkpoint": "fsm", "max_raw_frames": 128}
        _atomic_json(path, {
            "clip_id": "x",
            "run_identity": identity,
            "records": [{"clip": "x", "psnr": 1.0}],
        })
        assert load_resumed_clip(path, identity)["clip_id"] == "x"
        payload = json.loads(path.read_text(encoding="utf-8"))
        assert payload["run_identity"] == identity
        try:
            load_resumed_clip(path, {**identity, "max_raw_frames": 64})
        except RuntimeError as error:
            assert "different checkpoint or protocol" in str(error)
        else:
            raise AssertionError("resume accepted a mismatched protocol")
    print("SF4 per-clip resume identity guard OK")


class _FakeFSM:
    max_frames = 256
    patch_size = 8

    def __call__(self, _input, target, info=None, skip_loss=True):
        assert info is None and skip_loss
        return torch.full_like(target["image"], 0.25), None


def _tiny_batch() -> BenchmarkClipBatch:
    raw_frames = 4
    images = torch.linspace(0.0, 1.0, raw_frames * 3 * 16 * 16).reshape(
        raw_frames, 3, 16, 16)
    c2w = torch.eye(4).repeat(raw_frames, 1, 1)
    c2w[:, 0, 3] = torch.arange(raw_frames).float()
    intrinsics = torch.tensor(
        [[8.0, 0.0, 8.0], [0.0, 8.0, 8.0], [0.0, 0.0, 1.0]],
    ).repeat(raw_frames, 1, 1)
    index = torch.arange(raw_frames)
    timestamps = index.float() / 30.0

    def pack(parity: int) -> dict[str, torch.Tensor]:
        return {
            "image": images[parity::2],
            "extrinsics_c2w": c2w[parity::2],
            "intrinsics_px": intrinsics[parity::2],
            "timestamps": timestamps[parity::2],
            "index": index[parity::2],
        }

    meta = [{"kind": "time", "native_index": value}
            for value in (1, 3)]
    spec = BenchmarkClipSpec("spatialvid", "tiny", "tiny", 0, 4, (".",), 2)
    return BenchmarkClipBatch(spec, pack(0), pack(1), meta, None, 0)


def test_cpu_fake_model_target_only_path() -> None:
    records = evaluate_clip(
        _tiny_batch(),
        _FakeFSM(),
        torch.device("cpu"),
        {},
        "spatialvid",
        "tiny",
        metric_chunk=2,
        dump_dir=None,
        native_shape=(16, 16),
        patch_size=8,
        max_inputs=0,
    )
    assert len(records) == 2
    assert all(row["clip"] == "tiny" for row in records)
    assert all("psnr" in row and "ssim" in row for row in records)
    print("SF5 CPU fake FSM calls the shared evaluator and emits target-only rows OK")


if __name__ == "__main__":
    test_defaults_selection_and_real_frame_caps()
    test_frame_budget_and_dual_aggregation()
    test_natural_longest_clip_reports_released_horizon_failure()
    test_resume_identity_guard()
    test_cpu_fake_model_target_only_path()
    print("All SpatialVID FSM CPU/config tests passed.")
