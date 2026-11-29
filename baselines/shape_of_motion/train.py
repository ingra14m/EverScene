#!/usr/bin/env python3
# Portions adapted from Shape of Motion (MIT, Copyright (c) 2024 Vickie Ye).

"""Run Shape-of-Motion on one staged even-only novel-time clip.

This wrapper preserves the released training loop and only adds the compatibility
needed by the explicitly labeled all-foreground fallback: ``num_bg=0`` and an
opacity-reset guard for the absent background module. It also validates the
staging contract before starting the per-scene optimization.

Example:

  PYTHONPATH=third_party/shape-of-motion \
    python baselines/shape_of_motion/train.py \
      --work-dir outputs/shape_of_motion_work/tum/desk \
      data:custom \
      --data.data-dir outputs/shape_of_motion_stage/tum/desk
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
SHAPE_ROOT = REPO_ROOT / "third_party" / "shape-of-motion"


def _option_value(argv: list[str], name: str) -> str | None:
    for index, value in enumerate(argv):
        if value == name and index + 1 < len(argv):
            return argv[index + 1]
        if value.startswith(name + "="):
            return value.split("=", 1)[1]
    return None


def _has_option(argv: list[str], name: str) -> bool:
    return any(value == name or value.startswith(name + "=") for value in argv)


def _inject_adapter_defaults(argv: list[str]) -> list[str]:
    try:
        subcommand_index = argv.index("data:custom")
    except ValueError as error:
        raise ValueError("the novel-time wrapper requires the data:custom subcommand") from error

    global_defaults = []
    for option, value in (
        ("--num-fg", "140000"),
        ("--num-bg", "0"),
        ("--num-motion-bases", "10"),
        ("--num-epochs", "500"),
        ("--batch-size", "8"),
    ):
        if not _has_option(argv, option):
            global_defaults.extend([option, value])
    argv = argv[:subcommand_index] + global_defaults + argv[subcommand_index:]
    subcommand_index = argv.index("data:custom")

    data_defaults = []
    for option, value in (
        ("--data.res", "1x"),
        ("--data.camera-type", "megasam"),
        ("--data.track-2d-type", "bootstapir"),
    ):
        if not _has_option(argv, option):
            data_defaults.extend([option, value])
    return argv[:subcommand_index + 1] + data_defaults + argv[subcommand_index + 1:]


def _validate_inputs(argv: list[str]) -> dict:
    data_dir_value = _option_value(argv, "--data.data-dir")
    if not data_dir_value:
        raise ValueError("--data.data-dir must point to one staged clip")
    data_dir = Path(data_dir_value).resolve()
    metadata_path = data_dir / "noveltime_metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"missing staging metadata: {metadata_path}")
    with metadata_path.open() as file:
        metadata = json.load(file)
    if metadata.get("protocol") != "shape-of-motion even-only pure novel-time v1":
        raise ValueError(f"unexpected staging protocol in {metadata_path}")
    if not metadata.get("training_ready"):
        missing = metadata.get("missing_depth", [])
        raise RuntimeError(
            f"{metadata['dataset']}/{metadata['clip']} is missing {len(missing)} input depths"
        )

    num_bg = int(_option_value(argv, "--num-bg") or 0)
    if num_bg != 0:
        raise ValueError("all-foreground staging requires --num-bg 0")
    expected = int(metadata["expected_tapir_files"])
    tracks_dir = data_dir / "bootstapir" / "1x"
    actual = sum(1 for _ in tracks_dir.glob("*.npy"))
    if actual != expected:
        raise RuntimeError(
            f"TAPIR preprocessing is incomplete: expected {expected} files, found {actual} "
            f"under {tracks_dir}"
        )
    for directory in (data_dir / "images" / "1x", data_dir / "masks" / "1x"):
        count = sum(1 for _ in directory.glob("*.png"))
        if count != 64:
            raise RuntimeError(f"expected 64 staged PNGs under {directory}, found {count}")
    scene_path = data_dir / f"{metadata['clip']}.npz"
    if not scene_path.is_file():
        raise FileNotFoundError(f"missing Shape-of-Motion scene archive: {scene_path}")
    return metadata


def _adapter_signature(argv: list[str], metadata: dict,
                       resolved_config: dict | None = None) -> dict:
    data_dir = Path(_option_value(argv, "--data.data-dir") or "").resolve()
    signature = {
        "wrapper_version": 2,
        "protocol": metadata["protocol"],
        "dataset": metadata["dataset"],
        "clip": metadata["clip"],
        "stage_fingerprint": metadata["stage_fingerprint"],
        "data_dir": str(data_dir),
        "num_fg_requested": int(_option_value(argv, "--num-fg") or 140000),
        "num_bg_requested": int(_option_value(argv, "--num-bg") or 0),
        "num_motion_bases_requested": int(
            _option_value(argv, "--num-motion-bases") or 10),
        "num_epochs": int(_option_value(argv, "--num-epochs") or 500),
        "batch_size": int(_option_value(argv, "--batch-size") or 8),
        "use_2dgs": _has_option(argv, "--use-2dgs"),
        "wrapper_arguments": list(argv),
    }
    if resolved_config is not None:
        signature["resolved_config"] = resolved_config
    return signature


def _guard_work_dir(argv: list[str], metadata: dict,
                    resolved_config: dict | None = None) -> dict:
    work_dir_value = _option_value(argv, "--work-dir")
    if not work_dir_value:
        raise ValueError("--work-dir is required")
    work_dir = Path(work_dir_value).resolve()
    adapter_path = work_dir / "shape_adapter.json"
    checkpoint = work_dir / "checkpoints" / "last.ckpt"
    signature = _adapter_signature(argv, metadata, resolved_config)
    if adapter_path.is_file():
        with adapter_path.open() as file:
            previous = json.load(file)
        if previous != signature:
            raise RuntimeError(
                f"work directory belongs to a different stage or recipe: {adapter_path}")
    elif checkpoint.is_file():
        raise RuntimeError(
            f"refusing to reuse an untracked Shape-of-Motion checkpoint: {checkpoint}")
    work_dir.mkdir(parents=True, exist_ok=True)
    temporary = adapter_path.with_suffix(adapter_path.suffix + ".tmp")
    with temporary.open("w") as file:
        json.dump(signature, file, indent=2)
        file.write("\n")
    os.replace(temporary, adapter_path)
    return signature


def _validate_resolved_recipe(config: dict) -> None:
    from baselines.shape_of_motion.common import EXPECTED_RELEASED_RECIPE

    mismatches = []
    for key, expected in EXPECTED_RELEASED_RECIPE.items():
        if config.get(key) != expected:
            mismatches.append(f"{key} differs from the released recipe")
    expected_data = {
        "res": "1x",
        "camera_type": "megasam",
        "track_2d_type": "bootstapir",
        "num_targets_per_frame": 4,
        "mask_erosion_radius": 7,
    }
    data = config.get("data", {})
    for key, expected in expected_data.items():
        if data.get(key) != expected:
            mismatches.append(
                f"data.{key}={data.get(key)!r}, expected {expected!r}")
    if mismatches:
        raise RuntimeError(
            "novel-time baseline requires the exact released recipe:\n- "
            + "\n- ".join(mismatches)
        )


def _scalar_control_radii(radii, means2d):
    """Convert gsplat 1.5's per-axis radii to the scalar 1.4 contract."""
    if (
        radii is not None
        and means2d is not None
        and radii.ndim == means2d.ndim
        and radii.shape == means2d.shape
        and radii.shape[-1] == 2
    ):
        return radii.amax(dim=-1)
    return radii


def _resume_epoch(checkpoint_epoch: int, global_step: int,
                  steps_per_epoch: int) -> int:
    """Return the next epoch for the released epoch-boundary checkpoints."""
    if checkpoint_epoch < 0 or global_step < 0 or steps_per_epoch <= 0:
        raise RuntimeError(
            "invalid Shape-of-Motion checkpoint counters: "
            f"epoch={checkpoint_epoch}, step={global_step}, "
            f"steps_per_epoch={steps_per_epoch}"
        )
    if global_step == 0:
        if checkpoint_epoch != 0:
            raise RuntimeError(
                "zero-step Shape-of-Motion checkpoint must have epoch 0, got "
                f"epoch={checkpoint_epoch}"
            )
        return 0
    expected_step = (checkpoint_epoch + 1) * steps_per_epoch
    if global_step != expected_step:
        raise RuntimeError(
            "Shape-of-Motion checkpoint is not at an epoch boundary: "
            f"epoch={checkpoint_epoch}, step={global_step}, "
            f"expected_step={expected_step}"
        )
    return checkpoint_epoch + 1


def _patch_released_trainer(steps_per_epoch: int) -> None:
    import torch
    import run_training
    from flow3d.scene_model import SceneModel
    from flow3d.trainer import Trainer, reset_in_optim

    released_initialize = run_training.initialize_and_checkpoint_model

    def initialize_atomically(cfg, train_dataset, device, checkpoint_path,
                              vis=False, port=None):
        if os.path.exists(checkpoint_path):
            return released_initialize(
                cfg, train_dataset, device, checkpoint_path, vis=vis, port=port)
        temporary = checkpoint_path + ".init.tmp"
        if os.path.exists(temporary):
            os.unlink(temporary)
        released_initialize(
            cfg, train_dataset, device, temporary, vis=vis, port=port)
        if not os.path.isfile(temporary):
            raise RuntimeError(
                f"initialization did not create temporary checkpoint: {temporary}")
        os.replace(temporary, checkpoint_path)

    run_training.initialize_and_checkpoint_model = initialize_atomically

    released_save_checkpoint = Trainer.save_checkpoint

    def save_checkpoint_atomically(self, path: str):
        temporary = path + ".tmp"
        released_save_checkpoint(self, temporary)
        os.replace(temporary, path)

    Trainer.save_checkpoint = save_checkpoint_atomically

    @torch.no_grad()
    def reset_opacity(self):
        new_value = torch.logit(
            torch.tensor(0.8 * self.optim_cfg.cull_opacity_threshold)
        )
        for part in ("fg", "bg"):
            module = getattr(self.model, part)
            if module is None:
                continue
            part_params = module.reset_opacities(new_value)
            for parameter_name, new_parameter in part_params.items():
                full_name = f"{part}.params.{parameter_name}"
                reset_in_optim(self.optimizers[full_name], [new_parameter])

    Trainer._reset_opacity_control_step = reset_opacity

    released_render = SceneModel.render

    def render_with_scalar_control_radii(self, *args, **kwargs):
        result = released_render(self, *args, **kwargs)
        self._current_radii = _scalar_control_radii(
            self._current_radii, self._current_xys)
        return result

    SceneModel.render = render_with_scalar_control_radii

    released_init_from_checkpoint = Trainer.init_from_checkpoint

    def init_from_checkpoint_at_next_epoch(*args, **kwargs):
        trainer, checkpoint_epoch = released_init_from_checkpoint(*args, **kwargs)
        start_epoch = _resume_epoch(
            int(checkpoint_epoch), int(trainer.global_step), steps_per_epoch)
        if start_epoch != checkpoint_epoch:
            print(
                f"[shape-train] resume checkpoint epoch={checkpoint_epoch}, "
                f"step={trainer.global_step}; continuing at epoch={start_epoch}",
                flush=True,
            )
        return trainer, start_epoch

    Trainer.init_from_checkpoint = staticmethod(init_from_checkpoint_at_next_epoch)


def _validate_final_checkpoint(work_dir: Path, expected_epoch: int,
                               expected_steps: int) -> None:
    import torch

    checkpoint = work_dir / "checkpoints" / "last.ckpt"
    if not checkpoint.is_file():
        raise RuntimeError(f"training finished without checkpoint: {checkpoint}")
    state = torch.load(
        checkpoint, map_location="cpu", weights_only=False, mmap=True)
    actual = (int(state.get("epoch", -1)), int(state.get("global_step", -1)))
    expected = (expected_epoch, expected_steps)
    if actual != expected:
        raise RuntimeError(
            f"training finished with checkpoint epoch/step={actual}, expected {expected}"
        )
    missing = {"model", "optimizers", "schedulers"} - set(state)
    if missing:
        raise RuntimeError(f"final checkpoint is missing keys: {sorted(missing)}")


def main() -> None:
    if not SHAPE_ROOT.is_dir():
        raise FileNotFoundError(f"Shape-of-Motion checkout not found: {SHAPE_ROOT}")
    sys.path.insert(0, str(SHAPE_ROOT))
    sys.path.insert(0, str(REPO_ROOT))
    from baselines.shape_of_motion.compat import install_shape_of_motion_compat

    argv = _inject_adapter_defaults(sys.argv[1:])
    metadata = _validate_inputs(argv)
    compat = install_shape_of_motion_compat()

    import tyro
    from run_training import TrainConfig, main as released_main

    config = tyro.cli(TrainConfig, args=argv)
    resolved_config = asdict(config)
    _validate_resolved_recipe(resolved_config)
    signature = _guard_work_dir(argv, metadata, resolved_config)
    steps_per_epoch = (64 + signature["batch_size"] - 1) // signature["batch_size"]
    _patch_released_trainer(steps_per_epoch)
    expected_steps = signature["num_epochs"] * steps_per_epoch
    print(
        f"[shape-train] {metadata['dataset']}/{metadata['clip']}: "
        f"64 even inputs, all-foreground fallback, requested fg={signature['num_fg_requested']}, "
        f"epochs={signature['num_epochs']}, expected steps={expected_steps}",
        flush=True,
    )
    print(f"[shape-train] dependency backends: {json.dumps(compat)}", flush=True)
    released_main(config)
    _validate_final_checkpoint(
        Path(_option_value(argv, "--work-dir") or "").resolve(),
        signature["num_epochs"] - 1,
        expected_steps,
    )


if __name__ == "__main__":
    main()
