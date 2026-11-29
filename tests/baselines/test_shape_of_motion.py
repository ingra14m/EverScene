#!/usr/bin/env python3
"""CPU tests for the external Shape-of-Motion novel-time adapter."""

from __future__ import annotations

import copy
import importlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from baselines.shape_of_motion.common import (
    ClipSpec,
    EXPECTED_RELEASED_RECIPE,
    EXPECTED_TRAIN_STEPS,
    interpolate_basis_parameters,
    resolve_window,
    select_clips,
)
from baselines.shape_of_motion.evaluate import (
    _normalize_target_w2cs,
    _validate_checkpoint_cameras,
    _validate_training_recipe,
)
from baselines.shape_of_motion.preprocess_tapir import (
    _convert_grid_coordinates,
    _validate_stage,
)
from baselines.shape_of_motion.compat import install_shape_of_motion_compat
from baselines.shape_of_motion.stage import (
    _frame_c2w,
    _load_depth_file,
    stage_clip,
)
from baselines.shape_of_motion.train import (
    _guard_work_dir,
    _inject_adapter_defaults,
    _resume_epoch,
    _scalar_control_radii,
    _validate_resolved_recipe,
)


def test_clip_contract():
    assert len(select_clips(("tum",))) == 3
    assert len(select_clips(("dycheck",))) == 6
    assert resolve_window(1000, -256, -128) == list(range(744, 872))
    print("S1  fixed nine-clip contract OK")


def test_basis_interpolation_and_terminal_extrapolation():
    class Bases:
        params = {
            "rots": torch.arange(4, dtype=torch.float32).reshape(1, 4, 1).repeat(1, 1, 6),
            "transls": torch.arange(4, dtype=torch.float32).reshape(1, 4, 1).repeat(1, 1, 3),
        }

    rotation, translation, info = interpolate_basis_parameters(Bases(), 1.5)
    assert torch.allclose(rotation, torch.full_like(rotation, 1.5))
    assert torch.allclose(translation, torch.full_like(translation, 1.5))
    assert info == {"left": 1, "right": 2, "alpha": 0.5, "extrapolated": False}

    rotation, translation, info = interpolate_basis_parameters(Bases(), 3.5)
    assert torch.allclose(rotation, torch.full_like(rotation, 3.5))
    assert torch.allclose(translation, torch.full_like(translation, 3.5))
    assert info == {"left": 2, "right": 3, "alpha": 1.5, "extrapolated": True}
    print("S2  float-time basis interpolation + terminal extrapolation OK")


def test_dycheck_pose_conversion():
    angle = 0.2
    c, s = np.cos(angle), np.sin(angle)
    orientation = np.asarray([[c, -s, 0], [s, c, 0], [0, 0, 1]], np.float64)
    position = np.asarray([1.0, 2.0, 3.0])
    w2c = np.eye(4)
    w2c[:3, :3] = orientation
    w2c[:3, 3] = -orientation @ position
    c2w = np.linalg.inv(w2c)
    frame = {
        "orientation": orientation.tolist(),
        "position": position.tolist(),
        "transform_matrix": c2w[:3].tolist(),
    }
    assert np.allclose(_frame_c2w(frame, "dycheck"), c2w)
    print("S3  DyCheck orientation/position -> c2w conversion OK")


def _synthetic_frame(index: int) -> dict:
    return {
        "h": 4,
        "w": 8,
        "fx": 4.0,
        "fy": 4.0,
        "cx": 3.5,
        "cy": 1.5,
        "timestamp": index / 30.0,
        "image_path": "images/source.png",
        "transform_matrix": np.eye(4).tolist(),
    }


def test_even_only_staging():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        spec = ClipSpec("tum", "tiny", "tiny_sequence", 0, 128)
        sequence = root / "data" / "tum" / spec.sequence
        (sequence / "images").mkdir(parents=True)
        image = np.zeros((4, 8, 3), dtype=np.uint8)
        image[:, :4] = (20, 40, 60)
        Image.fromarray(image).save(sequence / "images" / "source.png")
        (sequence / "transforms.json").write_text(json.dumps([
            _synthetic_frame(index) for index in range(128)
        ]))
        depth_path = root / "depth.npy"
        np.save(depth_path, np.full((4, 8), 2.0, dtype=np.float32))
        manifest_path = root / "depth_manifest.json"
        manifest = {spec.sequence: [str(depth_path)] * 128}
        manifest_path.write_text(json.dumps(manifest))

        metadata = stage_clip(
            spec=spec,
            data_root=root / "data",
            dycheck_source_root=root / "unused",
            output_root=root / "stage",
            nominal_size=56,
            depth_manifest=manifest,
            depth_manifest_path=manifest_path,
            tum_depth_representation="depth",
            tum_png_depth_scale=5000.0,
            allow_missing_depth=False,
            overwrite=False,
        )
        clip_root = root / "stage" / "tum" / "tiny"
        assert metadata["training_ready"]
        assert len(list((clip_root / "images" / "1x").glob("*.png"))) == 64
        assert len(list((clip_root / "masks" / "1x").glob("*.png"))) == 64
        scene = np.load(clip_root / "tiny.npz")
        assert scene["cam_c2w"].shape == (64, 4, 4)
        assert scene["depths"].shape == (64, 56, 56)
        assert np.allclose(scene["depths"], 2.0)
        targets = np.load(clip_root / "noveltime_targets.npz")
        assert targets["window_positions"].tolist() == list(range(1, 128, 2))
        assert targets["c2w"].shape == (64, 4, 4)
        checked, images, masks = _validate_stage(clip_root)
        assert checked["stage_fingerprint"] == metadata["stage_fingerprint"]
        assert len(images) == len(masks) == 64
    print("S4  staging writes only 64 even optimization frames + 64 odd metadata rows OK")


def test_4dgt_tum_npz_depth():
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "frame.npz"
        expected = np.arange(12, dtype=np.float64).reshape(3, 4)
        np.savez(path, dpt=expected)
        actual = _load_depth_file(path, "depth", 5000.0)
        assert actual.dtype == np.float32
        assert np.array_equal(actual, expected.astype(np.float32))
    print("S5  4DGT-protocol TUM depths_gt NPZ decode OK")


def test_training_wrapper_defaults():
    argv = ["--work-dir", "work", "data:custom", "--data.data-dir", "stage"]
    adapted = _inject_adapter_defaults(argv)
    split = adapted.index("data:custom")
    assert adapted[adapted.index("--num-fg") + 1] == "140000"
    assert adapted[adapted.index("--num-bg") + 1] == "0"
    assert adapted[adapted.index("--num-motion-bases") + 1] == "10"
    assert adapted[adapted.index("--num-epochs") + 1] == "500"
    assert adapted[adapted.index("--batch-size") + 1] == "8"
    assert adapted.index("--num-bg") < split
    assert adapted[adapted.index("--data.res") + 1] == "1x"
    assert adapted.index("--data.res") > split
    assert EXPECTED_TRAIN_STEPS == 4000
    print("S6  wrapper injects all-foreground custom-loader defaults OK")


def test_dependency_fallback_and_track_coordinates():
    previous = {name: sys.modules.get(name) for name in ("cupy", "cuml")}
    try:
        report = install_shape_of_motion_compat(
            force_sklearn=True, force_numpy_cupy=True)
        cupy = importlib.import_module("cupy")
        cuml = importlib.import_module("cuml")
        values = cupy.asarray(torch.tensor([[0.0], [0.1], [9.9], [10.0]]))
        model = cuml.KMeans(n_clusters=2, random_state=0).fit(values)
        assert sorted(np.bincount(model.labels_).tolist()) == [2, 2]
        assert report["cupy_backend"] == "numpy"
        assert report["cluster_backend"] == "sklearn"
    finally:
        for name, module in previous.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module

    points = np.asarray([[[127.5, 255.0]]], dtype=np.float32)
    converted = _convert_grid_coordinates(points, (255, 255), (391, 559))
    assert np.allclose(converted, [[[195.5, 559.0]]])
    print("S7  NumPy/CuPy + sklearn/cuML fallback and TAPIR coordinates OK")


def test_gsplat_15_control_radii_compatibility():
    means2d = torch.zeros(2, 3, 2)
    radii15 = torch.tensor([
        [[1.0, 2.0], [0.0, 0.0], [3.0, 1.0]],
        [[2.0, 4.0], [5.0, 2.0], [0.0, 0.0]],
    ])
    scalar = _scalar_control_radii(radii15, means2d)
    assert scalar.shape == (2, 3)
    assert torch.equal(scalar, torch.tensor([[2.0, 0.0, 3.0], [4.0, 5.0, 0.0]]))
    radii14 = torch.ones(2, 3)
    assert _scalar_control_radii(radii14, means2d) is radii14
    print("S8  gsplat 1.5 per-axis radii -> released scalar control contract OK")


def test_work_dir_recipe_and_camera_guards():
    import yaml

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        stage = root / "stage"
        work = root / "work"
        stage.mkdir()
        metadata = {
            "protocol": "shape-of-motion even-only pure novel-time v1",
            "dataset": "tum",
            "clip": "tiny",
            "stage_fingerprint": "fingerprint-a",
        }
        (stage / "noveltime_metadata.json").write_text(json.dumps(metadata))
        argv = _inject_adapter_defaults([
            "--work-dir", str(work), "data:custom", "--data.data-dir", str(stage),
        ])
        signature = _guard_work_dir(argv, metadata)
        assert signature["num_epochs"] == 500
        try:
            _guard_work_dir(argv, dict(metadata, stage_fingerprint="fingerprint-b"))
        except RuntimeError:
            pass
        else:
            raise AssertionError("work-dir guard accepted a different stage fingerprint")

        config = copy.deepcopy(EXPECTED_RELEASED_RECIPE)
        config["data"] = {
            "data_dir": str(stage),
            "res": "1x",
            "camera_type": "megasam",
            "track_2d_type": "bootstapir",
            "num_targets_per_frame": 4,
            "mask_erosion_radius": 7,
        }
        (work / "cfg.yaml").write_text(yaml.safe_dump(config))
        checkpoint = work / "checkpoints" / "last.ckpt"
        _, mismatches = _validate_training_recipe(stage, checkpoint, False)
        assert not mismatches
        config["num_epochs"] = 1
        (work / "cfg.yaml").write_text(yaml.safe_dump(config))
        try:
            _validate_training_recipe(stage, checkpoint, False)
        except RuntimeError:
            pass
        else:
            raise AssertionError("recipe guard accepted a one-epoch config")

        count = 64
        c2ws = torch.eye(4).repeat(count, 1, 1)
        c2ws[:, 0, 3] = torch.linspace(0, 1, count)
        intrinsic = torch.tensor([[4.0, 0, 2.0], [0, 4.0, 2.0], [0, 0, 1.0]])
        np.savez(
            stage / "tiny.npz",
            cam_c2w=c2ws.numpy(),
            intrinsic=intrinsic.numpy(),
            depths=np.ones((count, 2, 2), dtype=np.float32),
        )
        scene_norm = {"scale": 2.0, "transfm": torch.eye(4)}

        class Model:
            w2cs = _normalize_target_w2cs(c2ws, scene_norm)
            Ks = intrinsic[None].repeat(count, 1, 1)

        errors = _validate_checkpoint_cameras(Model(), stage, metadata, scene_norm)
        assert errors == {"input_pose_max_error": 0.0, "input_K_max_error": 0.0}
    print("S9  work-dir, full-recipe, and normalized-camera guards OK")


def test_checkpoint_resume_epoch_boundaries():
    assert _resume_epoch(0, 0, 8) == 0
    assert _resume_epoch(24, 200, 8) == 25
    assert _resume_epoch(499, 4000, 8) == 500
    for epoch, step in ((24, 199), (24, 201), (1, 0)):
        try:
            _resume_epoch(epoch, step, 8)
        except RuntimeError:
            pass
        else:
            raise AssertionError(
                f"resume guard accepted non-boundary epoch={epoch}, step={step}")
    print("S10 released checkpoint resume advances exact epoch boundaries OK")


def test_resolved_recipe_guard():
    config = copy.deepcopy(EXPECTED_RELEASED_RECIPE)
    config["data"] = {
        "res": "1x",
        "camera_type": "megasam",
        "track_2d_type": "bootstapir",
        "num_targets_per_frame": 4,
        "mask_erosion_radius": 7,
    }
    _validate_resolved_recipe(config)
    config["loss"]["w_rgb"] = 0.5
    try:
        _validate_resolved_recipe(config)
    except RuntimeError:
        pass
    else:
        raise AssertionError("resolved-recipe guard accepted a changed RGB weight")
    print("S11 full resolved training recipe guard OK")


def main():
    test_clip_contract()
    test_basis_interpolation_and_terminal_extrapolation()
    test_dycheck_pose_conversion()
    test_even_only_staging()
    test_4dgt_tum_npz_depth()
    test_training_wrapper_defaults()
    test_dependency_fallback_and_track_coordinates()
    test_gsplat_15_control_radii_compatibility()
    test_work_dir_recipe_and_camera_guards()
    test_checkpoint_resume_epoch_boundaries()
    test_resolved_recipe_guard()
    print("ALL Shape-of-Motion adapter tests PASSED")


if __name__ == "__main__":
    main()
