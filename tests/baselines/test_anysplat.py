#!/usr/bin/env python3
"""Unit tests for the AnySplat pure novel-time evaluator."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from baselines.anysplat.eval_anysplat import (
    CLIPS,
    ClipBatch,
    ClipSpec,
    apply_camera_similarity,
    evaluate_clip,
    fit_camera_similarity,
    normalize_intrinsics,
    png8,
    reference_image_shape,
    resolve_window,
    _set_head_chunk,
    summarize,
)


# Released lhjiang/anysplat snapshot, as fetched by baselines/setup/download_anysplat.sh.
SNAPSHOT = Path(__file__).resolve().parents[2] / "checkpoints/anysplat_snapshot"


def _rotation_z(angle: float) -> torch.Tensor:
    cosine, sine = math.cos(angle), math.sin(angle)
    return torch.tensor([
        [cosine, -sine, 0.0],
        [sine, cosine, 0.0],
        [0.0, 0.0, 1.0],
    ])


def test_protocol_shapes_and_windows() -> None:
    assert len(CLIPS) == 10
    assert sum(spec.dataset == "tum" for spec in CLIPS) == 3
    assert sum(spec.dataset == "dycheck" for spec in CLIPS) == 7
    assert resolve_window(1000, -256, -128) == list(range(744, 872))
    assert resolve_window(1000, 450, 578) == list(range(450, 578))
    assert reference_image_shape(480, 640) == (400, 544)
    assert reference_image_shape(960, 720) == (544, 400)
    print("A1  fixed clips, windows, and full-FOV shapes OK")


def test_camera_similarity() -> None:
    source = torch.eye(4).repeat(16, 1, 1)
    for index in range(len(source)):
        source[index, :3, :3] = _rotation_z(index * 0.03)
        source[index, :3, 3] = torch.tensor([
            index * 0.1,
            math.sin(index * 0.2) * 0.05,
            index * index * 0.002,
        ])

    expected_rotation = _rotation_z(0.4)
    expected_scale = 2.3
    expected_translation = torch.tensor([0.7, -0.2, 1.1])
    destination = torch.eye(4).repeat(len(source), 1, 1)
    destination[:, :3, :3] = expected_rotation @ source[:, :3, :3]
    destination[:, :3, 3] = (
        expected_scale * torch.einsum(
            "ij,nj->ni", expected_rotation, source[:, :3, 3]) +
        expected_translation
    )

    fit = fit_camera_similarity(source, destination)
    transformed = apply_camera_similarity(source, fit)
    assert fit.scale_method == "least_squares"
    assert abs(fit.scale - expected_scale) < 1e-5
    assert torch.allclose(transformed, destination, atol=2e-5)
    assert fit.center_rmse < 1e-5
    print("A2  pose-aware Sim(3) fit and camera transform OK")


def test_intrinsics_metrics_and_macro() -> None:
    intrinsics = torch.tensor([[
        [100.0, 0.0, 50.0],
        [0.0, 200.0, 40.0],
        [0.0, 0.0, 1.0],
    ]])
    expected = torch.tensor([[
        [1.0, 0.0, 0.5],
        [0.0, 2.5, 0.5],
        [0.0, 0.0, 1.0],
    ]])
    assert torch.equal(normalize_intrinsics(intrinsics, 80, 100), expected)
    values = torch.tensor([0.5 / 255.0, 1.5 / 255.0, 2.5 / 255.0])
    assert torch.equal(png8(values) * 255.0, torch.tensor([1.0, 2.0, 3.0]))

    records = []
    for dataset in ("tum", "dycheck"):
        for clip, scores in (("short", [10.0]), ("long", [30.0, 30.0, 30.0])):
            records.extend({
                "dataset": dataset,
                "clip": clip,
                "psnr": score,
                "lpips": None,
                "sim3_scale": 1.0,
                "sim3_scale_method": "least_squares",
                "sim3_center_rmse": 0.0,
                "sim3_center_nrmse": 0.0,
                "sim3_rotation_rmse_deg": 0.0,
            } for score in scores)
    summary = summarize(records)
    assert summary["dataset_means"]["tum"]["psnr"] == 20.0
    assert summary["dataset_means"]["dycheck"]["psnr"] == 20.0
    assert summary["avg2"]["psnr"] == 20.0
    print("A3  normalized K, PNG8, and equal-clip macro metrics OK")


class _FakeDecoder:
    def __init__(self) -> None:
        self.rendered_views = 0

    def forward(self, gaussians, cameras, intrinsics, near, far, image_shape):
        del gaussians, near, far
        assert cameras.shape[0] == 1
        assert intrinsics.shape == cameras.shape[:-2] + (3, 3)
        self.rendered_views += cameras.shape[1]
        return SimpleNamespace(color=torch.zeros(
            1, cameras.shape[1], 3, *image_shape, device=cameras.device))


class _FakeModel:
    def __init__(self, predicted_c2w: torch.Tensor) -> None:
        self.predicted_c2w = predicted_c2w
        self.input_views = None
        self.decoder = _FakeDecoder()

    def inference(self, images: torch.Tensor):
        self.input_views = images.shape[1]
        assert self.input_views == 64
        return None, {"extrinsic": self.predicted_c2w[None].to(images.device)}


def test_even_only_flow() -> None:
    if not torch.cuda.is_available():
        print("A4  SKIP even-only GPU flow: CUDA unavailable")
        return
    poses = torch.eye(4).repeat(128, 1, 1)
    poses[:, 0, 3] = torch.arange(128) * 0.01
    batch = ClipBatch(
        spec=ClipSpec("tum", "synthetic", "synthetic", 0, 128),
        images=torch.rand(128, 3, 14, 14),
        intrinsics=torch.eye(3).repeat(128, 1, 1),
        c2ws=poses,
        timestamps=torch.arange(128) / 30.0,
        native_indices=list(range(128)),
        image_names=[f"{index}.png" for index in range(128)],
        image_shape=(14, 14),
    )
    model = _FakeModel(poses[::2])
    rows = evaluate_clip(
        batch, model, None, {}, torch.device("cuda:0"), 7, 8, None,
        "test-fingerprint", "test-checkpoint")
    assert model.input_views == 64
    assert model.decoder.rendered_views == 64
    assert [row["window_position"] for row in rows] == list(range(1, 128, 2))
    print("A4  evaluator sends exactly 64 even images and renders 64 odd cameras OK")


def test_released_artifact_metadata() -> None:
    checkpoint = SNAPSHOT / "model.safetensors"
    config = SNAPSHOT / "config.json"
    if not checkpoint.is_file() or not config.is_file():
        print("A5  SKIP released artifact metadata: snapshot not downloaded")
        return
    from safetensors import safe_open

    assert checkpoint.stat().st_size == 2_944_896_024
    with safe_open(checkpoint, framework="pt", device="cpu") as handle:
        keys = handle.keys()
    assert len(keys) == 1405
    assert any(key.startswith("encoder.aggregator.") for key in keys)
    assert any(key.startswith("encoder.gaussian_param_head.") for key in keys)
    print("A5  released checkpoint size and 1,405-tensor coverage OK")


def test_head_chunk_override() -> None:
    class Head:
        def forward(self, **kwargs):
            return kwargs["frames_chunk_size"]

    model = SimpleNamespace(encoder=SimpleNamespace(
        depth_head=Head(), gaussian_param_head=Head()))
    _set_head_chunk(model, 1)
    assert model.encoder.depth_head.forward() == 1
    assert model.encoder.gaussian_param_head.forward(frames_chunk_size=8) == 1
    print("A6  independent DPT/GS head chunk override OK")


def main() -> None:
    test_protocol_shapes_and_windows()
    test_camera_similarity()
    test_intrinsics_metrics_and_macro()
    test_even_only_flow()
    test_released_artifact_metadata()
    test_head_chunk_override()
    print("ALL AnySplat novel-time tests PASSED")


if __name__ == "__main__":
    main()
