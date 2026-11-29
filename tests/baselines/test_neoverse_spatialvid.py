#!/usr/bin/env python3
"""CPU contract tests for both stages of the SpatialVID NeoVerse driver."""

from __future__ import annotations

import dataclasses
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch
from PIL import Image

sys_path_root = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, sys_path_root)

from baselines.neoverse.eval_neoverse import (  # noqa: E402
    DIFFUSION_LORA_RELPATH,
    METHOD_NAME_DIFFUSION,
    diffusion_pad_count,
    encoder_shape,
    pad_tail,
)
from baselines.neoverse.eval_neoverse_spatialvid import (  # noqa: E402
    DEFAULT_DIFFUSION_OUTPUT,
    DEFAULT_MAX_RAW_FRAMES,
    DEFAULT_OUTPUT,
    DEFAULT_SCORING_SHAPE,
    DIFFUSION_MODEL_FILES,
    FULL_PROBE_OUTPUT,
    _atomic_json,
    _parser,
    _resolve_output,
    _run_identity,
    _run_fingerprint,
    diffusion_model_manifest,
    inspect_selected_clips,
    load_resumed_clip,
    render_manifest,
    selected_spatialvid_ids,
    summarize_pose_gauges,
    summarize_spatialvid_records,
    validate_diffusion_system,
    validate_pose_gauge,
)
from memento.data.benchmarks.spatialvid import load_spatialvid_clip  # noqa: E402


VIDEO_ROOT = "data/spatialvid/videos"
CANONICAL_VIDEO_ROOT = "data/spatialvid/canonical"
ANNOTATION_ROOT = "data/spatialvid/annotations"
SELECTION_ROOT = "data/spatialvid/selected"


def test_selection_and_fixed128_plan() -> None:
    clip_ids = selected_spatialvid_ids(
        SELECTION_ROOT, VIDEO_ROOT, ANNOTATION_ROOT)
    assert len(clip_ids) == 12
    metadata = inspect_selected_clips(
        clip_ids, VIDEO_ROOT, ANNOTATION_ROOT)
    assert all(item.usable_raw_frames <= DEFAULT_MAX_RAW_FRAMES
               and item.usable_raw_frames % 2 == 0
               for item in metadata.values())
    assert metadata["1c20eca1-4429-5c38-aeda-509d3632a3d1"].usable_raw_frames == 100
    assert metadata["3f9d77dc-18c4-5786-b043-17446cb74601"].usable_raw_frames == 116
    assert metadata["00fe3dc4-20bf-5ea0-822a-b971b1479ffb"].usable_raw_frames == 128
    print("SNV1 selected clips resolve to original fixed-128 clips with natural shorts OK")


def test_explicit_full_sequence_plan() -> None:
    args = _parser().parse_args(
        [
            "--full_sequence_probe",
            "--sv_video_root",
            CANONICAL_VIDEO_ROOT,
        ]
    )
    assert args.full_sequence_probe
    clip_ids = selected_spatialvid_ids(
        SELECTION_ROOT, CANONICAL_VIDEO_ROOT, ANNOTATION_ROOT
    )
    metadata = inspect_selected_clips(
        clip_ids, CANONICAL_VIDEO_ROOT, ANNOTATION_ROOT, max_raw_frames=0
    )
    assert sum(item.num_inputs for item in metadata.values()) == 2097
    assert sum(item.num_targets for item in metadata.values()) == 2097
    longest = metadata["00fe3dc4-20bf-5ea0-822a-b971b1479ffb"]
    assert longest.num_inputs == longest.num_targets == 446
    print("SNV2 explicit natural 446/446 + 2097/2097 full probe plan OK")


def test_real_loader_and_encoder_grid() -> None:
    assert encoder_shape(*DEFAULT_SCORING_SHAPE) == (322, 588)
    clip_id = "1c20eca1-4429-5c38-aeda-509d3632a3d1"
    batch = load_spatialvid_clip(
        clip_id,
        VIDEO_ROOT,
        ANNOTATION_ROOT,
        image_shape=DEFAULT_SCORING_SHAPE,
        max_raw_frames=8,
        decode_chunk_size=2,
    )
    assert batch.input["image"].shape == (4, 3, 352, 640)
    assert batch.target["image"].shape == (4, 3, 352, 640)
    assert batch.input["index"].tolist() == [0, 2, 4, 6]
    assert [row["native_index"] for row in batch.target_meta] == [1, 3, 5, 7]
    assert all(row["kind"] == "time" for row in batch.target_meta)
    print("SNV3 real HEVC loader and 322x588 NeoVerse encoder grid OK")


def test_dual_means() -> None:
    records = [
        {"clip": "a", "psnr": 10.0, "ssim": 0.5,
         "lpips": 0.4, "lpips_alex": 0.4},
        {"clip": "b", "psnr": 20.0, "ssim": 0.7,
         "lpips": 0.2, "lpips_alex": 0.2},
        {"clip": "b", "psnr": 20.0, "ssim": 0.7,
         "lpips": 0.2, "lpips_alex": 0.2},
        {"clip": "b", "psnr": 20.0, "ssim": 0.7,
         "lpips": 0.2, "lpips_alex": 0.2},
    ]
    summary = summarize_spatialvid_records(records)
    assert summary["dataset_means"]["clip_unweighted"]["psnr"] == 15.0
    assert summary["dataset_means"]["target_weighted"]["psnr"] == 17.5
    assert summary["clip_means"]["a"]["targets"] == 1
    assert summary["clip_means"]["b"]["targets"] == 3
    print("SNV4 clip-unweighted and target-weighted aggregation stay distinct OK")


def test_pose_gauge_diagnostics() -> None:
    system = {
        "inputs": 50,
        "targets": 50,
        "self_query_psnr": 28.0,
        "sim3_scale": 1.25,
        "sim3_scale_method": "median_pairwise",
        "sim3_center_nrmse": 0.03,
        "sim3_rotation_rmse_deg": 1.5,
        "clamped_render_times": 1,
        "black_renders": 0,
    }
    gauge = validate_pose_gauge("x", system, 50, 50)
    aggregate = summarize_pose_gauges({"x": gauge, "y": dict(gauge)})
    assert aggregate["clips"] == 2
    assert aggregate["sim3_center_nrmse_max"] == 0.03
    assert aggregate["clamped_render_times"] == 2
    broken = dict(system, clamped_render_times=0)
    try:
        validate_pose_gauge("x", broken, 50, 50)
    except ValueError as error:
        assert "exactly one clamped final target" in str(error)
    else:
        raise AssertionError("pose-gauge sentinel accepted a missing final clamp")
    broken = dict(system, black_renders=1)
    try:
        validate_pose_gauge("x", broken, 50, 50)
    except ValueError as error:
        assert "timestamp/bracketing failure" in str(error)
    else:
        raise AssertionError("pose-gauge sentinel accepted a pure-black render")
    print("SNV5 pose-gauge fields, extrema, and final-target clamp sentinel OK")


def test_resume_identity_and_cli() -> None:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        checkpoint = root / "model.ckpt"
        checkpoint.write_bytes(b"test")
        args = SimpleNamespace(
            sv_video_root=VIDEO_ROOT,
            sv_annotation_root=ANNOTATION_ROOT,
            decode_chunk=32,
            metric_chunk=8,
            dump_renders=True,
            autocast=True,
            full_sequence_probe=False,
        )
        identity = _run_identity(args, checkpoint)
        full_identity = _run_identity(
            SimpleNamespace(**{**vars(args), "full_sequence_probe": True}), checkpoint
        )
        assert identity["driver"] == "spatialvid_neoverse_fixed128_v1"
        assert identity["max_raw_frames"] == 128
        assert full_identity["driver"] == "spatialvid_neoverse_full_probe_v1"
        assert full_identity["max_raw_frames"] == 0
        assert full_identity != identity
        result = root / "clip.json"
        payload = {
            "run_identity": identity,
            "records": [{"clip": "x", "psnr": 1.0}],
            "pose_gauge": {"sim3_scale": 1.0},
        }
        _atomic_json(result, payload)
        assert load_resumed_clip(result, identity)["records"] == payload["records"]
        try:
            load_resumed_clip(result, full_identity)
        except RuntimeError as error:
            assert "different checkpoint or protocol" in str(error)
        else:
            raise AssertionError("full probe resumed a fixed-prefix result")
        changed = dict(identity, metric_chunk=4)
        try:
            load_resumed_clip(result, changed)
        except RuntimeError as error:
            assert "different checkpoint or protocol" in str(error)
        else:
            raise AssertionError("resume accepted protocol drift")

    parsed = _parser().parse_args([])
    assert parsed.output == DEFAULT_OUTPUT == "outputs/spatialvid_neoverse_fixed128"
    assert FULL_PROBE_OUTPUT != DEFAULT_OUTPUT
    assert parsed.autocast and parsed.dump_renders
    assert not parsed.full_sequence_probe
    assert not parsed.diffusion
    assert _resolve_output(parsed) == DEFAULT_OUTPUT
    diffusion = _parser().parse_args(["--diffusion", "--low_vram"])
    assert diffusion.diffusion and diffusion.low_vram
    assert _resolve_output(diffusion) == DEFAULT_DIFFUSION_OUTPUT
    full = _parser().parse_args(["--full_sequence_probe"])
    assert _resolve_output(full) == FULL_PROBE_OUTPUT
    print("SNV6 fixed/full/two-stage CLI defaults remain isolated OK")


def test_strict_resume_record_and_system_integrity() -> None:
    clip_id = "1c20eca1-4429-5c38-aeda-509d3632a3d1"
    metadata = inspect_selected_clips(
        [clip_id], VIDEO_ROOT, ANNOTATION_ROOT)[clip_id]
    identity = {
        "driver": "test",
        "encoder_shape": list(encoder_shape(*DEFAULT_SCORING_SHAPE)),
    }
    system = {
        "inputs": 50,
        "targets": 50,
        "n_gaussians": 123,
        "gs_keep": 1.0,
        "self_query_psnr": 28.0,
        "sim3_scale": 1.25,
        "sim3_scale_method": "least_squares",
        "sim3_center_nrmse": 0.03,
        "sim3_rotation_rmse_deg": 1.5,
        "clamped_render_times": 1,
        "black_renders": 0,
    }
    pose_gauge = validate_pose_gauge(clip_id, system, 50, 50)
    records = [
        {
            "clip": clip_id, "method": "NeoVerse reconstructor", "kind": "time",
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
            "metadata": dataclasses.asdict(metadata),
            "encoder_shape": identity["encoder_shape"],
            "records": records,
            "system": system,
            "pose_gauge": pose_gauge,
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
            raise AssertionError("resume accepted a truncated NeoVerse result")
    print(
        "SNV7 resume requires exact odd targets, metrics, density, and gauge state OK"
    )


def _write_fake_diffusion_assets(root: Path) -> None:
    for index, relative in enumerate(DIFFUSION_MODEL_FILES, 1):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f"asset-{index}".encode())


def test_diffusion_asset_and_run_identity() -> None:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        checkpoint = root / "reconstructor.ckpt"
        checkpoint.write_bytes(b"reconstructor")
        models = root / "models"
        _write_fake_diffusion_assets(models)
        manifest = diffusion_model_manifest(models)
        assert [row["path"] for row in manifest] == list(DIFFUSION_MODEL_FILES)
        assert all(row["bytes"] > 0 and row["mtime_ns"] > 0 for row in manifest)
        assert manifest[-1]["path"] == DIFFUSION_LORA_RELPATH

        args = SimpleNamespace(
            sv_video_root=VIDEO_ROOT,
            sv_annotation_root=ANNOTATION_ROOT,
            selection_root=SELECTION_ROOT,
            decode_chunk=32,
            metric_chunk=8,
            dump_renders=True,
            autocast=True,
            full_sequence_probe=False,
            diffusion=True,
            model_path=str(models),
            low_vram=True,
            alpha_threshold=1.0,
        )
        identity = _run_identity(args, checkpoint)
        assert identity["driver"] == "spatialvid_neoverse_fixed128_full_system_v1"
        assert identity["method"] == METHOD_NAME_DIFFUSION
        assert identity["diffusion_repaint"]
        assert identity["diffusion"]["num_inference_steps"] == 4
        assert identity["diffusion"]["cfg_scale"] == 1.0
        assert identity["diffusion"]["low_vram"]
        assert len(_run_fingerprint(identity)) == 64

        missing = models / DIFFUSION_MODEL_FILES[0]
        missing.unlink()
        try:
            diffusion_model_manifest(models)
        except FileNotFoundError as error:
            assert "required NeoVerse diffusion asset missing" in str(error)
        else:
            raise AssertionError("accepted an incomplete Wan2.1 model tree")
    print("SNV8 Wan asset manifest and full-system run identity are strict OK")


def test_diffusion_padding_contract() -> None:
    pipe = SimpleNamespace(time_division_factor=4, time_division_remainder=1)
    assert diffusion_pad_count(64, pipe) == 1
    assert diffusion_pad_count(50, pipe) == 3
    assert diffusion_pad_count(58, pipe) == 3
    original = torch.tensor([[1], [2]])
    padded = pad_tail(original, 3)
    assert padded[:, 0].tolist() == [1, 2, 2, 2, 2]
    assert torch.equal(pad_tail(original, 0), original)
    print("SNV9 fixed-128 and natural-short Wan 4k+1 tail padding is exact OK")


def _write_rgb_png(path: Path, size: tuple[int, int], color=(17, 29, 41)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path)


def test_diffusion_resume_and_exact_render_manifest() -> None:
    clip_id = "1c20eca1-4429-5c38-aeda-509d3632a3d1"
    metadata = inspect_selected_clips(
        [clip_id], VIDEO_ROOT, ANNOTATION_ROOT, max_raw_frames=4
    )[clip_id]
    identity = {
        "driver": "test-full-system",
        "encoder_shape": list(encoder_shape(*DEFAULT_SCORING_SHAPE)),
        "diffusion_repaint": True,
        "method": METHOD_NAME_DIFFUSION,
    }
    fingerprint = _run_fingerprint(identity)
    system = {
        "inputs": 2,
        "targets": 2,
        "n_gaussians": 123,
        "gs_keep": 1.0,
        "self_query_psnr": 28.0,
        "sim3_scale": 1.25,
        "sim3_scale_method": "least_squares",
        "sim3_center_nrmse": 0.03,
        "sim3_rotation_rmse_deg": 1.5,
        "clamped_render_times": 1,
        "black_renders": 0,
        "target_mask_coverage": 0.0,
        "diffusion_frames": 5,
        "diffusion_padded_frames": 3,
        "diffusion_seconds": 1.0,
        "diffusion_peak_cuda_bytes": 456,
        "raster_psnr": 12.0,
    }
    validate_diffusion_system(system, targets=2)
    native_indices = [1, 3]
    records = [
        {
            "dataset": "spatialvid", "clip": clip_id,
            "method": METHOD_NAME_DIFFUSION, "kind": "time",
            "index": index, "native_index": native_index,
            "psnr": 20.0, "ssim": 0.8, "lpips": 0.2, "lpips_alex": 0.2,
        }
        for index, native_index in enumerate(native_indices)
    ]
    pose_gauge = validate_pose_gauge(clip_id, system, 2, 2)

    with tempfile.TemporaryDirectory() as directory:
        output = Path(directory)
        key = f"spatialvid_{clip_id}"
        image_size = (DEFAULT_SCORING_SHAPE[1], DEFAULT_SCORING_SHAPE[0])
        for native_index in native_indices:
            name = f"t{native_index:05d}.png"
            _write_rgb_png(output / "renders" / key / name, image_size)
            _write_rgb_png(output / "gt" / key / name, image_size)
        _write_rgb_png(
            output / "compare" / f"{key}.png",
            (2 * DEFAULT_SCORING_SHAPE[1],
             2 * (DEFAULT_SCORING_SHAPE[0] + 22)),
        )
        manifest = render_manifest(output, clip_id, native_indices)
        payload = {
            "clip_id": clip_id,
            "run_identity": identity,
            "run_fingerprint": fingerprint,
            "metadata": dataclasses.asdict(metadata),
            "encoder_shape": identity["encoder_shape"],
            "records": records,
            "system": system,
            "pose_gauge": pose_gauge,
            "render_manifest": manifest,
        }
        result = output / "clip_results" / f"{clip_id}.json"
        _atomic_json(result, payload)
        loaded = load_resumed_clip(
            result, identity, clip_id=clip_id, metadata=metadata,
            output=output, require_renders=True,
        )
        assert loaded["render_manifest"] == manifest

        changed = output / "renders" / key / "t00001.png"
        old_mtime = changed.stat().st_mtime_ns
        _write_rgb_png(changed, image_size, color=(18, 29, 41))
        os.utime(changed, ns=(old_mtime, old_mtime))
        try:
            load_resumed_clip(
                result, identity, clip_id=clip_id, metadata=metadata,
                output=output, require_renders=True,
            )
        except ValueError as error:
            assert "render bytes changed" in str(error)
        else:
            raise AssertionError("resume accepted a byte-changed repaint PNG")
    print("SNV10 full-system resume checks diagnostics and exact scored PNG bytes OK")


if __name__ == "__main__":
    test_selection_and_fixed128_plan()
    test_explicit_full_sequence_plan()
    test_real_loader_and_encoder_grid()
    test_dual_means()
    test_pose_gauge_diagnostics()
    test_resume_identity_and_cli()
    test_strict_resume_record_and_system_integrity()
    test_diffusion_asset_and_run_identity()
    test_diffusion_padding_contract()
    test_diffusion_resume_and_exact_render_manifest()
    print("All SpatialVID NeoVerse CPU tests passed.")
