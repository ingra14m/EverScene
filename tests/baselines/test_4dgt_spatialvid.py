#!/usr/bin/env python3
"""CPU smoke tests for the released-4DGT SpatialVID adapter.

Run in the ``4dgt`` environment because importing the released model registry
requires mmengine, flash-attn, and apex even though these tests do no GPU work.
"""

from __future__ import annotations

import inspect
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from baselines.fourdgt.eval_4dgt import (  # noqa: E402
    _fast_rgb_only_render_state,
    evaluate_clip,
    fourdgt_native_shape,
)
from baselines.fourdgt.eval_4dgt_spatialvid import (  # noqa: E402
    _parser,
    iter_spatialvid_4dgt_batches,
    plan_spatialvid_4dgt_windows,
    selected_spatialvid_ids,
)
from memento.data.benchmarks.spatialvid import (  # noqa: E402
    inspect_spatialvid_clip,
    spatialvid_image_shape,
)


def test_window_plans() -> None:
    full = plan_spatialvid_4dgt_windows("x", 892, 0)
    assert [(window.start, window.stop) for window in full] == [(0, 888)]
    assert full[0].inputs == full[0].targets == 444
    assert full[0].dropped_tail_raw_frames == 4
    chunked = plan_spatialvid_4dgt_windows("x", 892, 128)
    assert [(window.start, window.stop) for window in chunked] == [
        (0, 128), (128, 256), (256, 384), (384, 512),
        (512, 640), (640, 768), (768, 888),
    ]
    assert sum(window.targets for window in chunked) == 444
    assert plan_spatialvid_4dgt_windows("x", 100, 0)[0].stop == 96
    print("S4D1 full and 128-raw fallback window plans preserve the /8 frame set OK")


def test_selection_is_allowlist() -> None:
    ids = selected_spatialvid_ids(
        "data/spatialvid/selected",
        "data/spatialvid/videos",
        "data/spatialvid/annotations",
    )
    assert len(ids) == 12
    for clip_id in ids:
        assert (Path("data/spatialvid/videos") / f"{clip_id}.mp4").is_file()
    print("S4D2 selected-clip allowlist resolves to 12 original videos OK")


def test_real_hevc_batch_contract() -> None:
    clip_id = "1c20eca1-4429-5c38-aeda-509d3632a3d1"
    metadata = inspect_spatialvid_clip(
        clip_id, "data/spatialvid/videos", "data/spatialvid/annotations")
    # Eight raw frames are enough to exercise the released TLoD /4 input contract
    # without materializing the whole clip.
    windows = plan_spatialvid_4dgt_windows(clip_id, 8, 0)
    native_shape = fourdgt_native_shape(
        metadata.native_height, metadata.native_width, 504, rounding="nearest")
    scoring_shape = spatialvid_image_shape(metadata.native_hw)
    assert native_shape == (392, 672)
    assert scoring_shape == (352, 640)
    iterator = iter_spatialvid_4dgt_batches(
        metadata, windows, native_shape, scoring_shape, decode_chunk=2)
    window, batch = next(iterator)
    iterator.close()
    assert window.inputs == window.targets == 4
    assert batch.input_images.shape == (4, 3, 392, 672)
    assert batch.target_images.shape == (4, 3, 352, 640)
    assert batch.native_indices == list(range(8))
    assert batch.intrinsics_native.shape == batch.intrinsics_scoring.shape == (8, 3, 3)
    assert batch.c2ws.shape == (8, 4, 4)
    assert batch.input_images.min() >= -1 and batch.input_images.max() <= 1
    assert batch.target_images.min() >= -1 and batch.target_images.max() <= 1
    print("S4D3 real HEVC direct dual-grid decode + camera batch contract OK")


def test_fast_rgb_only_render_state() -> None:
    class Renderer:
        use_grad_checkpoint = True
        vis_motion = False
        vis_flow = False

    class Model:
        renderer = Renderer()

    model = Model()
    with torch.inference_mode():
        xyz_a = torch.zeros(1, 2, 3)
        xyz_b = torch.ones(1, 1, 3)
        assert xyz_a.is_inference() and xyz_b.is_inference()
        gaussians = {"xyz": xyz_a, "nested": [{"xyz": xyz_b}]}
        with _fast_rgb_only_render_state(model, gaussians, enabled=True):
            fast_a = gaussians["xyz"]
            fast_b = gaussians["nested"][0]["xyz"]
            assert fast_a is not xyz_a and fast_b is not xyz_b
            assert torch.equal(fast_a, xyz_a) and torch.equal(fast_b, xyz_b)
            assert fast_a.requires_grad and fast_b.requires_grad
            assert not fast_a.is_inference() and not fast_b.is_inference()
            assert not model.renderer.use_grad_checkpoint
            assert fast_a.reshape(1, -1, 3)[:, :1].requires_grad
            # These are the exact released-renderer diagnostic predicates.
            assert not (model.renderer.vis_motion or not fast_a.requires_grad)
            assert not (model.renderer.vis_flow or not fast_a.requires_grad)
        assert gaussians["xyz"] is xyz_a
        assert gaussians["nested"][0]["xyz"] is xyz_b
        assert not xyz_a.requires_grad and not xyz_b.requires_grad
        assert model.renderer.use_grad_checkpoint

        try:
            with _fast_rgb_only_render_state(model, gaussians, enabled=True):
                raise RuntimeError("injected render failure")
        except RuntimeError as error:
            assert str(error) == "injected render failure"
        assert gaussians["xyz"] is xyz_a
        assert gaussians["nested"][0]["xyz"] is xyz_b
        assert not xyz_a.requires_grad and not xyz_b.requires_grad
        assert model.renderer.use_grad_checkpoint

    with _fast_rgb_only_render_state(model, {"xyz": torch.zeros(1)}, enabled=False):
        assert model.renderer.use_grad_checkpoint
    print("S4D4 fast RGB-only state selects configured branches and restores state OK")


def test_fast_rgb_only_cli_default() -> None:
    parser = _parser()
    assert inspect.signature(evaluate_clip).parameters["fast_rgb_only"].default is False
    assert parser.parse_args([]).fast_rgb_only is True
    assert parser.parse_args(["--no-fast_rgb_only"]).fast_rgb_only is False
    print("S4D5 baseline default stays released; SpatialVID explicitly opts in/has opt-out OK")


if __name__ == "__main__":
    test_window_plans()
    test_selection_is_allowlist()
    test_real_hevc_batch_contract()
    test_fast_rgb_only_render_state()
    test_fast_rgb_only_cli_default()
    print("All SpatialVID released-4DGT CPU tests passed.")
