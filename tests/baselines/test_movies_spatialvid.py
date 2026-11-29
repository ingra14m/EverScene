#!/usr/bin/env python3
"""CPU tests for the SpatialVID fixed-128 MoVieS adapter."""

from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from baselines.movies.eval_movies import native_input_shape  # noqa: E402
from baselines.movies.eval_movies_spatialvid import (  # noqa: E402
    DEFAULT_OUTPUT,
    FIXED_RAW_FRAMES,
    FULL_PROBE_OUTPUT,
    SCORING_SHAPE,
    SpatialVidMoviesPlan,
    _parser,
    _result_is_complete,
    _validate_raw_frame_cap,
    aggregate_spatialvid_movies,
    load_spatialvid_movies_batch,
    plan_spatialvid_movies_clips,
)


def test_real_fixed128_plan() -> None:
    args = _parser().parse_args([])
    assert args.max_raw_frames == FIXED_RAW_FRAMES == 128
    assert args.output == DEFAULT_OUTPUT == "outputs/spatialvid_movies_selected"
    assert FULL_PROBE_OUTPUT != DEFAULT_OUTPUT
    plans = plan_spatialvid_movies_clips()
    assert len(plans) == 12
    counts = sorted(plan.targets for plan in plans)
    assert counts == [50, 58] + [64] * 10, counts
    assert sum(counts) == 748
    by_id = {plan.clip_id: plan for plan in plans}
    assert by_id["1c20eca1-4429-5c38-aeda-509d3632a3d1"].raw_frames == 100
    assert by_id["3f9d77dc-18c4-5786-b043-17446cb74601"].raw_frames == 116
    assert native_input_shape(SCORING_SHAPE, 224, 14) == (126, 224)
    print("SM1 selected plan is 10x64/64 + 50/50 + 58/58 at shared 352x640 OK")


def test_natural_longest_plan_has_no_hidden_frame_reduction() -> None:
    clip_id = "00fe3dc4-20bf-5ea0-822a-b971b1479ffb"
    args = _parser().parse_args(["--max_raw_frames", "0"])
    assert args.max_raw_frames == 0
    plans = plan_spatialvid_movies_clips(
        video_root="data/spatialvid/canonical",
        only=(clip_id,),
        max_raw_frames=args.max_raw_frames,
    )
    assert len(plans) == 1
    plan = plans[0]
    assert plan.clip_id == clip_id
    assert plan.source_usable_raw_frames == plan.raw_frames == 892
    assert plan.inputs == plan.targets == 446
    assert plan.fps > 0
    for invalid in (-1, 1, 127):
        try:
            _validate_raw_frame_cap(invalid)
        except ValueError:
            pass
        else:
            raise AssertionError(f"accepted invalid max_raw_frames={invalid}")
    print("SM2 natural longest plan is one exact 446-input/446-target context OK")


def test_real_hevc_small_batch() -> None:
    plan = SpatialVidMoviesPlan(
        clip_id="1c20eca1-4429-5c38-aeda-509d3632a3d1",
        source_usable_raw_frames=100,
        raw_frames=8,
        inputs=4,
        targets=4,
        fps=30.0,
    )
    batch = load_spatialvid_movies_batch(plan, decode_chunk=2)
    assert batch.input["image"].shape == (4, 3, 352, 640)
    assert batch.target["image"].shape == (4, 3, 352, 640)
    assert batch.input["index"].tolist() == [0, 2, 4, 6]
    assert batch.target["index"].tolist() == [1, 3, 5, 7]
    assert [meta["native_index"] for meta in batch.target_meta] == [1, 3, 5, 7]
    print("SM3 original HEVC loader preserves native even/odd target-only batch OK")


def test_dual_aggregate_means() -> None:
    rows = [
        {"clip": "a", "psnr": 0.0, "ssim": 0.0, "lpips": 0.9},
        {"clip": "a", "psnr": 2.0, "ssim": 0.2, "lpips": 0.7},
        {"clip": "b", "psnr": 10.0, "ssim": 1.0, "lpips": 0.1},
    ]
    summary = aggregate_spatialvid_movies(rows)["dataset_means"]
    assert math.isclose(summary["clip_unweighted"]["psnr"], 5.5)
    assert math.isclose(summary["target_weighted"]["psnr"], 4.0)
    assert summary["clip_unweighted"]["clips"] == 2
    assert summary["target_weighted"]["targets"] == 3
    print("SM4 clip-unweighted and target-weighted aggregation differ correctly OK")


def test_resume_requires_exact_records_system_and_renders() -> None:
    plan = SpatialVidMoviesPlan("clip", 128, 4, 2, 2, 30.0)
    signature = {"native_shape": [126, 224], "scoring_shape": [352, 640]}
    records = [
        {
            "clip": "clip", "method": "MoVieS released", "index": index,
            "native_index": native_index, "psnr": 20.0, "ssim": 0.8,
            "lpips": 0.2, "lpips_alex": 0.2,
        }
        for index, native_index in enumerate((1, 3))
    ]
    result = {
        "clip_id": "clip",
        "signature": signature,
        "plan": {
            "clip_id": "clip", "source_usable_raw_frames": 128,
            "raw_frames": 4, "inputs": 2, "targets": 2, "fps": 30.0,
        },
        "records": records,
        "system": {
            "inputs": 2, "targets": 2, "native_shape": [126, 224],
            "scoring_shape": [352, 640], "xyz_norm_converged": True,
        },
    }
    with tempfile.TemporaryDirectory() as directory:
        output = Path(directory)
        key = output / "renders" / "spatialvid_clip"
        gt = output / "gt" / "spatialvid_clip"
        compare = output / "compare" / "spatialvid_clip.png"
        key.mkdir(parents=True)
        gt.mkdir(parents=True)
        compare.parent.mkdir(parents=True)
        for name in ("t00001.png", "t00003.png"):
            (key / name).touch()
            (gt / name).touch()
        compare.touch()
        assert _result_is_complete(result, plan, signature, output, True)
        result["records"] = records[:1]
        assert not _result_is_complete(result, plan, signature, output, True)
        result["records"] = records
        (key / "stale.png").touch()
        assert not _result_is_complete(result, plan, signature, output, True)
    print("SM5 resume requires exact records, converged system state, and PNG names OK")


if __name__ == "__main__":
    test_real_fixed128_plan()
    test_natural_longest_plan_has_no_hidden_frame_reduction()
    test_real_hevc_small_batch()
    test_dual_aggregate_means()
    test_resume_requires_exact_records_system_and_renders()
    print("All SpatialVID MoVieS CPU tests passed.")
