#!/usr/bin/env python3
"""CPU contract tests for SpatialVID NeoVerse self-camera evaluation."""

from __future__ import annotations

import dataclasses
import inspect
import math
import sys
import tempfile
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from baselines.neoverse.eval_neoverse_spatialvid import (
    DEFAULT_SCORING_SHAPE,
    DIFFUSION_MODEL_FILES,
    _atomic_json,
    _run_fingerprint,
    inspect_selected_clips,
    render_manifest,
)
from baselines.neoverse.eval_neoverse_spatialvid_selfcam import (
    CAMERA_QUERY_MODE,
    DEFAULT_DIFFUSION_OUTPUT,
    DEFAULT_OUTPUT,
    METHOD_NAME,
    METHOD_NAME_DIFFUSION,
    _parser,
    _run_identity,
    interpolate_predicted_camera_path,
    load_resumed_clip,
    validate_self_camera_system,
)
from baselines.neoverse.eval_neoverse import scale_intrinsics
from memento.utils.rotation import quat_to_mat


VIDEO_ROOT = "data/spatialvid/videos"
ANNOTATION_ROOT = "data/spatialvid/annotations"
SHORT_CLIP = "1c20eca1-4429-5c38-aeda-509d3632a3d1"


def _z_rotation(degrees: float) -> torch.Tensor:
    radians = math.radians(degrees)
    quaternion = torch.tensor(
        [0.0, 0.0, math.sin(radians / 2), math.cos(radians / 2)],
        dtype=torch.float64,
    )
    return quat_to_mat(quaternion)


def test_predicted_camera_midpoint_and_final_clamp() -> None:
    c2w = torch.eye(4, dtype=torch.float64).repeat(3, 1, 1)
    c2w[:, 0, 3] = torch.tensor([0.0, 2.0, 4.0], dtype=torch.float64)
    c2w[0, :3, :3] = _z_rotation(0)
    c2w[1, :3, :3] = _z_rotation(90)
    c2w[2, :3, :3] = _z_rotation(180)
    intrinsics = torch.eye(3, dtype=torch.float64).repeat(3, 1, 1)
    intrinsics[:, 0, 0] = torch.tensor([100.0, 200.0, 300.0])
    intrinsics[:, 1, 1] = torch.tensor([110.0, 210.0, 310.0])
    input_times = torch.tensor([0, 2, 4])
    query_times = torch.tensor([1, 3, 5])

    query_c2w, query_k, info = interpolate_predicted_camera_path(
        c2w, intrinsics, input_times, query_times
    )
    assert torch.allclose(
        query_c2w[:, 0, 3], torch.tensor([1.0, 3.0, 4.0], dtype=torch.float64)
    )
    assert torch.allclose(query_c2w[0, :3, :3], _z_rotation(45), atol=1e-7)
    assert torch.allclose(query_c2w[1, :3, :3], _z_rotation(135), atol=1e-7)
    assert torch.equal(query_c2w[2], c2w[2])
    assert query_k[:, 0, 0].tolist() == [150.0, 250.0, 300.0]
    assert query_k[:, 1, 1].tolist() == [160.0, 260.0, 310.0]
    assert info == {
        "camera_query_mode": CAMERA_QUERY_MODE,
        "predicted_input_cameras": 3,
        "interpolated_query_cameras": 2,
        "clamped_query_cameras": 1,
    }
    print("SNS1 predicted C2W/K midpoint interpolation and final clamp OK")


def test_shortest_arc_k_scaling_and_full_fixed128_plan() -> None:
    c2w = torch.eye(4, dtype=torch.float64).repeat(2, 1, 1)
    c2w[0, :3, :3] = _z_rotation(170)
    c2w[1, :3, :3] = _z_rotation(-170)
    k_encoder = torch.eye(3, dtype=torch.float64).repeat(2, 1, 1)
    k_encoder[:, 0, 0] = 294.0
    k_encoder[:, 1, 1] = 161.0
    k_encoder[:, 0, 2] = 294.0
    k_encoder[:, 1, 2] = 161.0
    k_score = scale_intrinsics(k_encoder, 322, 588, 352, 640)
    assert torch.allclose(k_score[:, 0, 2], torch.full((2,), 320.0,
                                                       dtype=torch.float64))
    assert torch.allclose(k_score[:, 1, 2], torch.full((2,), 176.0,
                                                       dtype=torch.float64))
    query_c2w, _, _ = interpolate_predicted_camera_path(
        c2w, k_score, torch.tensor([0, 2]), torch.tensor([1, 3])
    )
    assert torch.allclose(query_c2w[0, :3, :3], _z_rotation(180), atol=1e-7)
    rotation = query_c2w[0, :3, :3]
    assert torch.allclose(rotation.T @ rotation, torch.eye(3, dtype=torch.float64),
                          atol=1e-7)
    assert torch.allclose(torch.linalg.det(rotation), torch.tensor(1.0,
                                                               dtype=torch.float64),
                          atol=1e-7)

    count = 64
    c2w_full = torch.eye(4).repeat(count, 1, 1)
    k_full = torch.eye(3).repeat(count, 1, 1)
    k_full[:, 0, 0] = 500
    k_full[:, 1, 1] = 500
    _, _, info = interpolate_predicted_camera_path(
        c2w_full,
        k_full,
        torch.arange(0, 2 * count, 2),
        torch.arange(1, 2 * count + 1, 2),
    )
    assert info["interpolated_query_cameras"] == 63
    assert info["clamped_query_cameras"] == 1

    try:
        interpolate_predicted_camera_path(
            c2w, k_score, torch.tensor([0, 2]), torch.tensor([0, 3])
        )
    except ValueError as error:
        assert "interior between adjacent inputs" in str(error)
    else:
        raise AssertionError("accepted a non-interior self-camera query")
    print("SNS2 shortest-arc SLERP, K scaling, and fixed128 path contract OK")


def test_self_camera_code_has_no_dataset_camera_access() -> None:
    from baselines.neoverse.eval_neoverse_spatialvid_selfcam import evaluate_clip_self_camera

    source = inspect.getsource(evaluate_clip_self_camera)
    assert 'inp["extrinsics_c2w"]' not in source
    assert 'inp["intrinsics_px"]' not in source
    assert 'tgt["extrinsics_c2w"]' not in source
    assert 'tgt["intrinsics_px"]' not in source
    assert "fit_camera_similarity" not in source
    assert 'preds["rendered_extrinsics"]' in source
    assert 'preds["rendered_intrinsics"]' in source
    print("SNS3 self-camera evaluator has no GT camera tensor path OK")


def test_cli_and_method_names_are_isolated() -> None:
    recon = _parser().parse_args([])
    full = _parser().parse_args(["--diffusion"])
    assert recon.output is None and full.output is None
    assert DEFAULT_OUTPUT != DEFAULT_DIFFUSION_OUTPUT
    assert METHOD_NAME != METHOD_NAME_DIFFUSION
    assert "self-camera" in METHOD_NAME and "self-camera" in METHOD_NAME_DIFFUSION
    print("SNS4 recon/full self-camera outputs and method names are distinct OK")


def test_self_camera_run_identities_are_distinct() -> None:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        checkpoint = root / "reconstructor.ckpt"
        checkpoint.write_bytes(b"reconstructor")
        recon_args = _parser().parse_args([])
        recon_identity = _run_identity(recon_args, checkpoint)
        assert recon_identity["driver"] == \
            "spatialvid_neoverse_selfcam_reconstructor_v1"
        assert recon_identity["method"] == METHOD_NAME
        assert recon_identity["camera_query"]["gt_camera_usage"] == \
            "none in geometry or rendering"
        assert not recon_identity["diffusion_repaint"]

        models = root / "models"
        for index, relative in enumerate(DIFFUSION_MODEL_FILES, 1):
            path = models / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(f"asset-{index}".encode())
        full_args = _parser().parse_args(
            ["--diffusion", "--low_vram", "--model_path", str(models)]
        )
        full_identity = _run_identity(full_args, checkpoint)
        assert full_identity["driver"] == \
            "spatialvid_neoverse_selfcam_full_system_v1"
        assert full_identity["method"] == METHOD_NAME_DIFFUSION
        assert full_identity["diffusion_repaint"]
        assert full_identity["diffusion"]["num_inference_steps"] == 4
        assert full_identity["diffusion"]["low_vram"]
        assert _run_fingerprint(full_identity) != _run_fingerprint(recon_identity)
    print("SNS5 recon/full self-camera run identities are incompatible by design OK")


def _write_rgb_png(path: Path, size: tuple[int, int], color=(17, 29, 41)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path)


def test_strict_self_camera_resume() -> None:
    metadata = inspect_selected_clips(
        [SHORT_CLIP], VIDEO_ROOT, ANNOTATION_ROOT, max_raw_frames=4
    )[SHORT_CLIP]
    identity = {
        "driver": "selfcam-test",
        "method": METHOD_NAME,
        "diffusion_repaint": False,
        "encoder_shape": [322, 588],
    }
    fingerprint = _run_fingerprint(identity)
    system = {
        "inputs": 2,
        "targets": 2,
        "n_gaussians": 123,
        "gs_keep": 1.0,
        "self_query_psnr": 28.0,
        "clamped_render_times": 1,
        "black_renders": 0,
        "camera_query_mode": CAMERA_QUERY_MODE,
        "gt_camera_usage": "none in geometry or rendering",
        "predicted_input_cameras": 2,
        "interpolated_query_cameras": 1,
        "clamped_query_cameras": 1,
        "predicted_fx_min": 500.0,
        "predicted_fx_max": 501.0,
        "predicted_fy_min": 499.0,
        "predicted_fy_max": 502.0,
        "predicted_translation_step_mean": 0.1,
        "predicted_translation_step_max": 0.1,
    }
    camera_path = validate_self_camera_system(SHORT_CLIP, system, 2, 2)
    native_indices = [1, 3]
    records = [
        {
            "dataset": "spatialvid",
            "clip": SHORT_CLIP,
            "method": METHOD_NAME,
            "kind": "time",
            "camera_query_mode": CAMERA_QUERY_MODE,
            "index": index,
            "native_index": native_index,
            "psnr": 20.0,
            "ssim": 0.8,
            "lpips": 0.2,
            "lpips_alex": 0.2,
        }
        for index, native_index in enumerate(native_indices)
    ]

    with tempfile.TemporaryDirectory() as directory:
        output = Path(directory)
        key = f"spatialvid_{SHORT_CLIP}"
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
        manifest = render_manifest(output, SHORT_CLIP, native_indices)
        payload = {
            "clip_id": SHORT_CLIP,
            "run_identity": identity,
            "run_fingerprint": fingerprint,
            "metadata": dataclasses.asdict(metadata),
            "encoder_shape": identity["encoder_shape"],
            "records": records,
            "system": system,
            "camera_path": camera_path,
            "render_manifest": manifest,
        }
        result = output / "clip_results" / f"{SHORT_CLIP}.json"
        _atomic_json(result, payload)
        loaded = load_resumed_clip(
            result,
            identity,
            clip_id=SHORT_CLIP,
            metadata=metadata,
            output=output,
            require_renders=True,
        )
        assert loaded["camera_path"]["gt_camera_usage"].startswith("none")

        payload["records"][0]["method"] = "NeoVerse reconstructor"
        _atomic_json(result, payload)
        try:
            load_resumed_clip(
                result,
                identity,
                clip_id=SHORT_CLIP,
                metadata=metadata,
                output=output,
                require_renders=True,
            )
        except ValueError as error:
            assert "not the requested self-camera method" in str(error)
        else:
            raise AssertionError("resume accepted the GT-camera method label")
    print("SNS6 self-camera resume rejects method and artifact drift OK")


if __name__ == "__main__":
    test_predicted_camera_midpoint_and_final_clamp()
    test_shortest_arc_k_scaling_and_full_fixed128_plan()
    test_self_camera_code_has_no_dataset_camera_access()
    test_cli_and_method_names_are_isolated()
    test_self_camera_run_identities_are_distinct()
    test_strict_self_camera_resume()
    print("All SpatialVID NeoVerse self-camera CPU tests passed.")
