#!/usr/bin/env python3
"""Evaluate adapted Shape-of-Motion fits on the pure novel-time protocol.

Shape-of-Motion natively stores a discrete motion basis at every optimized
frame and has no unseen-time renderer. This adapter trains only on the 64 even
camera-0 frames, linearly interpolates the learned raw 6D rotation and
translation bases for odd times, and linearly extrapolates the final target at
compressed time 63.5. Results must be labeled as an adapted baseline rather
than native Shape-of-Motion evaluation.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import statistics
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw


REPO_ROOT = Path(__file__).resolve().parents[2]
SHAPE_ROOT = REPO_ROOT / "third_party" / "shape-of-motion"
sys.path.insert(0, str(REPO_ROOT))

from baselines.shape_of_motion.common import (  # noqa: E402
    EXPECTED_FINAL_EPOCH,
    EXPECTED_RELEASED_RECIPE,
    EXPECTED_TRAIN_STEPS,
    frame_lpips,
    frame_psnr,
    interpolate_basis_parameters,
    png8,
    select_clips,
    summarize,
)


def _atomic_jsonl(records: list[dict], path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as file:
        for row in records:
            file.write(json.dumps(row) + "\n")
    os.replace(temporary, path)


def _atomic_json(payload: dict, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as file:
        json.dump(payload, file, indent=2)
        file.write("\n")
    os.replace(temporary, path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_rgb(path: str, shape: tuple[int, int]) -> torch.Tensor:
    with Image.open(path) as image:
        array = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
    tensor = torch.from_numpy(array).permute(2, 0, 1)[None].float() / 255.0
    return F.interpolate(
        tensor, size=shape, mode="bilinear", align_corners=False
    )[0]


def _normalize_target_w2cs(c2ws: torch.Tensor, scene_norm: dict) -> torch.Tensor:
    transform = torch.as_tensor(scene_norm["transfm"], dtype=c2ws.dtype)
    scale = float(scene_norm["scale"])
    if scale <= 0:
        raise ValueError(f"invalid scene normalization scale: {scale}")
    w2cs = torch.linalg.inv(c2ws) @ torch.linalg.inv(transform)
    w2cs[:, :3, 3] /= scale
    return w2cs


def _validate_training_recipe(stage_dir: Path, checkpoint: Path, use_2dgs: bool) -> tuple[dict, list[str]]:
    import yaml

    work_dir = checkpoint.parent.parent
    config_path = work_dir / "cfg.yaml"
    adapter_path = work_dir / "shape_adapter.json"
    mismatches = []
    if not config_path.is_file():
        mismatches.append(f"missing {config_path}")
        config = {}
    else:
        with config_path.open() as file:
            config = yaml.safe_load(file)
    with (stage_dir / "noveltime_metadata.json").open() as file:
        stage_metadata = json.load(file)
    if not adapter_path.is_file():
        mismatches.append(f"missing {adapter_path}")
    else:
        with adapter_path.open() as file:
            adapter = json.load(file)
        if adapter.get("stage_fingerprint") != stage_metadata.get("stage_fingerprint"):
            mismatches.append("checkpoint work directory has a different stage fingerprint")
        if Path(adapter.get("data_dir", "")).resolve() != stage_dir.resolve():
            mismatches.append("checkpoint work directory points to a different data directory")

    for key in (
        "num_fg", "num_bg", "num_motion_bases", "num_epochs", "batch_size",
    ):
        expected = EXPECTED_RELEASED_RECIPE[key]
        if config.get(key) != expected:
            mismatches.append(f"cfg.{key}={config.get(key)!r}, expected {expected!r}")
    if config.get("use_2dgs") != use_2dgs:
        mismatches.append(
            f"cfg.use_2dgs={config.get('use_2dgs')!r}, evaluator requested {use_2dgs!r}")
    for key in ("lr", "loss", "optim"):
        if config.get(key) != EXPECTED_RELEASED_RECIPE[key]:
            mismatches.append(f"cfg.{key} differs from the released recipe")
    data_config = config.get("data", {})
    expected_data = {
        "res": "1x",
        "camera_type": "megasam",
        "track_2d_type": "bootstapir",
        "num_targets_per_frame": 4,
        "mask_erosion_radius": 7,
    }
    for key, expected in expected_data.items():
        if data_config.get(key) != expected:
            mismatches.append(
                f"cfg.data.{key}={data_config.get(key)!r}, expected {expected!r}")
    if Path(data_config.get("data_dir", "")).resolve() != stage_dir.resolve():
        mismatches.append("cfg.data.data_dir does not match the evaluated stage")
    if mismatches:
        raise RuntimeError("training recipe validation failed:\n- " + "\n- ".join(mismatches))
    return config, mismatches


def _cont_6d_to_rmat(value: torch.Tensor) -> torch.Tensor:
    x_raw, y_raw = value[..., :3], value[..., 3:]
    x = F.normalize(x_raw, dim=-1)
    y = F.normalize(y_raw - (y_raw * x).sum(dim=-1, keepdim=True) * x, dim=-1)
    z = torch.linalg.cross(x, y, dim=-1)
    return torch.stack((x, y, z), dim=-1)


def compute_poses_at_time(model, time: float) \
        -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Evaluate the released motion representation at an adapted float time."""
    import roma

    basis_rotations, basis_translations, interpolation = interpolate_basis_parameters(
        model.motion_bases, time)
    coefficients = model.fg.get_coefs()
    rotations_6d = torch.einsum("pk,ki->pi", coefficients, basis_rotations)
    translations = torch.einsum("pk,ki->pi", coefficients, basis_translations)
    rotation_matrices = _cont_6d_to_rmat(rotations_6d)
    transforms = torch.cat((rotation_matrices, translations[..., None]), dim=-1)

    canonical_means = model.fg.params["means"]
    means = torch.einsum(
        "pij,pj->pi", transforms, F.pad(canonical_means, (0, 1), value=1.0))
    canonical_quats = model.fg.get_quats()
    quats = roma.quat_xyzw_to_wxyz(roma.quat_product(
        roma.rotmat_to_unitquat(rotation_matrices),
        roma.quat_wxyz_to_xyzw(canonical_quats),
    ))
    quats = F.normalize(quats, p=2, dim=-1)

    if model.bg is not None:
        bg_means, bg_quats = model.compute_poses_bg()
        means = torch.cat((means, bg_means), dim=0).contiguous()
        quats = torch.cat((quats, bg_quats), dim=0).contiguous()
    return means, quats, interpolation


def _load_model(checkpoint: Path, device: torch.device, use_2dgs: bool):
    if not SHAPE_ROOT.is_dir():
        raise FileNotFoundError(f"Shape-of-Motion checkout not found: {SHAPE_ROOT}")
    sys.path.insert(0, str(SHAPE_ROOT))
    from flow3d.scene_model import SceneModel

    checkpoint_data = torch.load(
        checkpoint, map_location="cpu", weights_only=False, mmap=True)
    state_dict = checkpoint_data["model"]
    epoch = int(checkpoint_data.get("epoch", 0))
    step = int(checkpoint_data.get("global_step", 0))
    model = SceneModel.init_from_state_dict(state_dict)
    model.use_2dgs = use_2dgs
    model = model.to(device).eval()
    del checkpoint_data, state_dict
    gc.collect()
    if model.num_frames != 64:
        raise ValueError(
            f"expected an even-only 64-frame fit, checkpoint has {model.num_frames} frames")
    if model.bg is not None:
        raise ValueError("all-foreground protocol checkpoint unexpectedly contains background GS")
    activated = {
        "colors": model.get_colors_all(),
        "scales": model.get_scales_all(),
        "opacities": model.get_opacities_all(),
        "quaternions": model.fg.get_quats(),
    }
    for name, value in activated.items():
        if not torch.isfinite(value).all():
            raise RuntimeError(f"checkpoint has non-finite activated Gaussian {name}")
    if epoch != EXPECTED_FINAL_EPOCH or step != EXPECTED_TRAIN_STEPS:
        raise RuntimeError(
            f"checkpoint is not the complete 500-epoch recipe: epoch={epoch}, step={step}; "
            f"expected epoch={EXPECTED_FINAL_EPOCH}, step={EXPECTED_TRAIN_STEPS}")
    return model, epoch, step


def _validate_checkpoint_cameras(model, stage_dir: Path, metadata: dict,
                                 scene_norm: dict) -> dict:
    scene_path = stage_dir / f"{metadata['clip']}.npz"
    scene = np.load(scene_path)
    input_c2ws = torch.from_numpy(scene["cam_c2w"]).float()
    expected_w2cs = _normalize_target_w2cs(input_c2ws, scene_norm)
    actual_w2cs = model.w2cs.detach().cpu().float()
    intrinsic = torch.from_numpy(scene["intrinsic"]).float()
    expected_intrinsics = intrinsic[None].expand(len(input_c2ws), -1, -1)
    actual_intrinsics = model.Ks.detach().cpu().float()
    if expected_w2cs.shape != actual_w2cs.shape:
        raise RuntimeError(
            f"checkpoint camera count mismatch: {actual_w2cs.shape} vs {expected_w2cs.shape}")
    if expected_intrinsics.shape != actual_intrinsics.shape:
        raise RuntimeError("checkpoint intrinsic count mismatch")
    pose_error = float((expected_w2cs - actual_w2cs).abs().max())
    intrinsic_error = float((expected_intrinsics - actual_intrinsics).abs().max())
    if pose_error > 2e-5 or intrinsic_error > 2e-5:
        raise RuntimeError(
            "checkpoint/stage camera mismatch after scene normalization: "
            f"pose_max={pose_error:.3g}, K_max={intrinsic_error:.3g}")
    return {"input_pose_max_error": pose_error, "input_K_max_error": intrinsic_error}


def _contact_sheet(target: torch.Tensor, pred: torch.Tensor, path: Path) -> None:
    count = min(12, len(target))
    indices = np.linspace(0, len(target) - 1, count).round().astype(int)
    thumb_w, thumb_h = 240, 180
    canvas = Image.new("RGB", (thumb_w * 2, thumb_h * count + 28), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 7), "Target", fill="black")
    draw.text((thumb_w + 8, 7), "Shape-of-Motion adapted", fill="black")
    for row, index in enumerate(indices):
        for column, tensor in enumerate((target[index], pred[index])):
            array = (tensor.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
            image = Image.fromarray(array).resize((thumb_w, thumb_h), Image.Resampling.BILINEAR)
            canvas.paste(image, (column * thumb_w, 28 + row * thumb_h))
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


@torch.inference_mode()
def evaluate_clip(stage_dir: Path, checkpoint: Path, device: torch.device,
                  lpips_net, metric_chunk: int, use_2dgs: bool,
                  viz_path: Path | None,
                  checkpoint_sha256: str | None = None) -> tuple[list[dict], dict]:
    with (stage_dir / "noveltime_metadata.json").open() as file:
        metadata = json.load(file)
    if not metadata.get("training_ready"):
        raise RuntimeError(f"stage is not training-ready: {stage_dir}")
    target_data = np.load(stage_dir / "noveltime_targets.npz")
    shape = tuple(int(value) for value in metadata["image_shape_hw"])
    target_paths = target_data["image_paths"].tolist()
    target = torch.stack([_read_rgb(path, shape) for path in target_paths])
    target_c2ws = torch.from_numpy(target_data["c2w"]).float()
    target_intrinsics = torch.from_numpy(target_data["intrinsics"]).float()
    window_positions = target_data["window_positions"].astype(np.int64)
    native_indices = target_data["native_indices"].astype(np.int64)
    image_names = target_data["image_names"].tolist()
    timestamps = target_data["timestamps"].astype(np.float64)
    expected_positions = np.arange(1, 128, 2, dtype=np.int64)
    if not np.array_equal(window_positions, expected_positions):
        raise ValueError("target archive is not the 64 odd-window-position protocol")
    if len(target_paths) != 64 or target_c2ws.shape != (64, 4, 4):
        raise ValueError("target archive must contain exactly 64 camera-0 targets")
    if checkpoint_sha256 is None:
        checkpoint_sha256 = _sha256(checkpoint)

    _, recipe_mismatches = _validate_training_recipe(
        stage_dir, checkpoint, use_2dgs)

    norm_path = stage_dir / "flow3d_preprocessed" / "1x" / "scene_norm_dict.pth"
    if not norm_path.is_file():
        raise FileNotFoundError(
            f"missing scene normalization generated by the training loader: {norm_path}")
    scene_norm = torch.load(norm_path, map_location="cpu", weights_only=False)
    target_w2cs = _normalize_target_w2cs(target_c2ws, scene_norm)
    model, epoch, step = _load_model(
        checkpoint, device, use_2dgs)
    camera_validation = _validate_checkpoint_cameras(
        model, stage_dir, metadata, scene_norm)
    model_counts = {
        "num_gaussians": model.num_gaussians,
        "num_fg_gaussians": model.num_fg_gaussians,
        "num_bg_gaussians": model.num_bg_gaussians,
        "num_motion_bases": model.num_motion_bases,
    }

    predictions = []
    interpolation_rows = []
    width, height = shape[1], shape[0]
    for local_index, window_position in enumerate(window_positions.tolist()):
        compressed_time = window_position / 2.0
        means, quats, interpolation = compute_poses_at_time(model, compressed_time)
        rendered = model.render(
            None,
            target_w2cs[local_index:local_index + 1].to(device),
            target_intrinsics[local_index:local_index + 1].to(device),
            (width, height),
            means=means,
            quats=quats,
        )
        prediction = rendered["img"][0].permute(2, 0, 1).float().cpu()
        if not torch.isfinite(prediction).all():
            raise RuntimeError(
                f"non-finite render at target window position {window_position}")
        predictions.append(prediction)
        interpolation_rows.append(interpolation)
        del rendered, means, quats

    pred = png8(torch.stack(predictions))
    target = png8(target)
    psnr_values = frame_psnr(pred, target)
    lpips_values = (
        [None] * len(pred) if lpips_net is None
        else frame_lpips(pred, target, lpips_net, device, metric_chunk)
    )
    if viz_path is not None:
        _contact_sheet(target, pred, viz_path)

    rows = []
    for index, window_position in enumerate(window_positions.tolist()):
        interpolation = interpolation_rows[index]
        rows.append({
            "method": "Shape-of-Motion even-only interpolated (all foreground)",
            "dataset": metadata["dataset"],
            "clip": metadata["clip"],
            "sequence": metadata["sequence"],
            "kind": "time",
            "view": "0",
            "window_position": int(window_position),
            "compressed_time": window_position / 2.0,
            "native_index": int(native_indices[index]),
            "image_name": image_names[index],
            "timestamp": float(timestamps[index]),
            "basis_left": interpolation["left"],
            "basis_right": interpolation["right"],
            "basis_alpha": interpolation["alpha"],
            "extrapolated": interpolation["extrapolated"],
            "psnr": psnr_values[index],
            "lpips": lpips_values[index],
            "checkpoint_epoch": epoch,
            "checkpoint_step": step,
            "checkpoint": str(checkpoint.resolve()),
            "checkpoint_sha256": checkpoint_sha256,
            "stage_fingerprint": metadata["stage_fingerprint"],
            **model_counts,
        })
    clip_info = {
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_epoch": epoch,
        "checkpoint_step": step,
        "checkpoint_sha256": checkpoint_sha256,
        "image_shape_hw": list(shape),
        "stage_fingerprint": metadata["stage_fingerprint"],
        "recipe_mismatches": recipe_mismatches,
        **camera_validation,
        **model_counts,
    }
    lpips_text = (
        f"{statistics.fmean(value for value in lpips_values if value is not None):.5f}"
        if lpips_net is not None else "disabled"
    )
    print(
        f"[shape-eval] {metadata['dataset']}/{metadata['clip']}: 64 targets, "
        f"PSNR={statistics.fmean(psnr_values):.4f}, LPIPS={lpips_text}",
        flush=True,
    )
    del model, pred, target, predictions
    gc.collect()
    torch.cuda.empty_cache()
    return rows, clip_info


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage_root", default="outputs/shape_of_motion_stage")
    parser.add_argument("--work_root", default="outputs/shape_of_motion_work")
    parser.add_argument("--output", default="outputs/shape_of_motion_noveltime")
    parser.add_argument("--datasets", nargs="+", choices=("tum", "dycheck"),
                        default=("tum", "dycheck"))
    parser.add_argument("--only", nargs="*", default=())
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--metric_chunk", type=int, default=8)
    parser.add_argument("--lpips", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--lpips_net", choices=("alex", "vgg"), default="alex")
    parser.add_argument("--use_2dgs", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--save_viz", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.metric_chunk <= 0:
        raise ValueError("metric_chunk must be positive")
    specs = select_clips(tuple(args.datasets), tuple(args.only))
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    records_path = output / "records.jsonl"
    summary_path = output / "summary.json"
    if args.overwrite:
        records_path.unlink(missing_ok=True)
        summary_path.unlink(missing_ok=True)

    records = []
    if records_path.is_file():
        with records_path.open() as file:
            records = [json.loads(line) for line in file if line.strip()]
    requested = {(spec.dataset, spec.label) for spec in specs}
    records = [
        row for row in records if (row["dataset"], row["clip"]) in requested
    ]
    completed = {
        key: sum((row["dataset"], row["clip"]) == key for row in records)
        for key in requested
    }
    partial = {key: count for key, count in completed.items() if count not in (0, 64)}
    if partial:
        raise RuntimeError(f"partial existing results require --overwrite: {partial}")

    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Shape-of-Motion rendering requires CUDA")
    torch.cuda.set_device(device)
    lpips_net = None
    if args.lpips:
        import lpips
        lpips_net = lpips.LPIPS(net=args.lpips_net, verbose=False).to(device).eval()

    clip_protocol = {}
    for spec in specs:
        key = (spec.dataset, spec.label)
        if completed[key] == 64:
            stage_dir = Path(args.stage_root) / spec.dataset / spec.label
            checkpoint = (
                Path(args.work_root) / spec.dataset / spec.label / "checkpoints" / "last.ckpt"
            ).resolve()
            if not checkpoint.is_file():
                raise FileNotFoundError(f"missing per-scene checkpoint: {checkpoint}")
            checkpoint_sha256 = _sha256(checkpoint)
            with (stage_dir / "noveltime_metadata.json").open() as file:
                stage_metadata = json.load(file)
            existing = [
                row for row in records
                if (row["dataset"], row["clip"]) == key
            ]
            if any(
                row.get("checkpoint") != str(checkpoint)
                or row.get("checkpoint_sha256") != checkpoint_sha256
                or row.get("stage_fingerprint") != stage_metadata.get("stage_fingerprint")
                for row in existing
            ):
                raise RuntimeError(
                    f"existing {spec.dataset}/{spec.label} records do not match this run; "
                    "rerun with --overwrite")
            first = existing[0]
            clip_protocol[f"{spec.dataset}/{spec.label}"] = {
                name: first[name] for name in (
                    "checkpoint", "checkpoint_epoch", "checkpoint_step",
                    "checkpoint_sha256",
                    "stage_fingerprint", "num_gaussians", "num_fg_gaussians",
                    "num_bg_gaussians", "num_motion_bases",
                )
            }
            print(f"[shape-eval] resume {spec.dataset}/{spec.label}", flush=True)
            continue
        stage_dir = Path(args.stage_root) / spec.dataset / spec.label
        checkpoint = (
            Path(args.work_root) / spec.dataset / spec.label / "checkpoints" / "last.ckpt"
        )
        if not checkpoint.is_file():
            raise FileNotFoundError(f"missing per-scene checkpoint: {checkpoint}")
        checkpoint_sha256 = _sha256(checkpoint)
        viz_path = (
            output / "viz" / f"{spec.dataset}_{spec.label}.png"
            if args.save_viz else None
        )
        rows, info = evaluate_clip(
            stage_dir, checkpoint, device, lpips_net, args.metric_chunk,
            args.use_2dgs, viz_path, checkpoint_sha256)
        records = [
            row for row in records if (row["dataset"], row["clip"]) != key
        ] + rows
        records.sort(key=lambda row: (
            row["dataset"], row["clip"], row["window_position"]))
        _atomic_jsonl(records, records_path)
        clip_protocol[f"{spec.dataset}/{spec.label}"] = info

    if len(records) != 64 * len(specs):
        raise AssertionError(f"expected {64 * len(specs)} records, got {len(records)}")
    summary = summarize(records)
    summary["protocol"] = {
        "protocol": "pure novel-time camera-0",
        "method": "Shape-of-Motion released optimization with explicit time adapter",
        "native_novel_time_support": False,
        "input_window_positions": list(range(0, 128, 2)),
        "target_window_positions": list(range(1, 128, 2)),
        "targets_per_clip": 64,
        "camera_scope": "camera 0 only; provided GT cameras",
        "mask_policy": "all foreground fallback",
        "capacity": "requested initial 140k foreground samples, 0 background samples",
        "time_adapter": "linear raw 6D-basis/translation interpolation",
        "terminal_target": "linear extrapolation at compressed time 63.5",
        "metric_pipeline": "half-up PNG8; per-frame then equal-clip macro",
        "lpips_net": args.lpips_net if args.lpips else None,
        "use_2dgs": args.use_2dgs,
        "strict_complete_checkpoint": True,
        "strict_released_recipe": True,
        "clips": clip_protocol,
    }
    _atomic_json(summary, summary_path)
    print("\n=== Shape-of-Motion adapted pure novel-time ===")
    for dataset, row in summary["dataset_means"].items():
        lpips_text = f"{row['lpips']:.5f}" if row["lpips"] is not None else "disabled"
        print(f"{dataset:8s} clips={row['clips']} frames={row['frames']} "
              f"PSNR={row['psnr']:.4f} LPIPS={lpips_text}")
    if summary["avg2"] is not None:
        lpips_value = summary["avg2"]["lpips"]
        lpips_text = f"{lpips_value:.5f}" if lpips_value is not None else "disabled"
        print(f"Avg-2                    PSNR={summary['avg2']['psnr']:.4f} "
              f"LPIPS={lpips_text}")
    print(f"[shape-eval] records: {records_path}")
    print(f"[shape-eval] summary: {summary_path}")


if __name__ == "__main__":
    main()
