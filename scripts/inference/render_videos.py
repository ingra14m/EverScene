#!/usr/bin/env python3
"""Render web-ready causal replay and frozen-time spiral demos for causal checkpoints.

Each scene is encoded once with the same streaming/decode contract as the streaming
evaluator (``scripts/evaluation/run_streaming.py``).  The final frame-major Gaussian set is then
prefix-sliced per query time, so rendering a completed scene never leaks future inputs
into an earlier replay frame.

Two videos are emitted per scene:

* ``replay.mp4`` places multiple novel target views uniformly between adjacent inputs;
* ``freeze_spiral.mp4`` inserts a small closed camera orbit at a fixed scene time.

Sources: ``benchmark`` (the fixed TUM/DyCheck benchmark clips; default scenes TUM ``talk`` and DyCheck
``spin``, ``wheel``, and ``space-out``), ``spatialvid``, and ``aria``.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import fcntl
import gc
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from memento.evaluation.harness import (  # noqa
    _load_model,
    apply_exposure,
    check_anchor_scale_flags,
    fit_anchor_scale,
    fit_exposure_probe,
)
from scripts.evaluation.run_streaming import build_parser as build_stream_parser  # noqa: E402
from memento.data.benchmarks.benchmark_4dgt import (  # noqa: E402
    BenchmarkClipBatch,
    BenchmarkClipSpec,
    load_benchmark_clip,
    benchmark_image_shapes,
    select_benchmark_clips,
)
from memento.data.datasets.aria4dgt import Aria4DGTSequence  # noqa: E402
from memento.data.benchmarks.spatialvid import (  # noqa: E402
    SPATIALVID_DEFAULT_ANNOTATION_ROOT,
    SPATIALVID_DEFAULT_VIDEO_ROOT,
    inspect_spatialvid_clip,
    load_spatialvid_clip,
    spatialvid_ids,
)
from memento.inference.camera_paths import (  # noqa: E402
    DemoPath,
    build_freeze_spiral_path,
    build_multi_freeze_spiral_path,
    build_replay_path,
)
from memento.models.streaming import (  # noqa: E402
    _G_FIELDS,
    StreamingEncoder,
    fields_to_gaussians,
)
from memento.inference.stream import run_heads  # noqa: E402
from memento.training.train_4d import (  # noqa: E402
    canonical_from_anchor,
    compute_anchor_scale,
    normalize_intrinsics,
)


DEFAULT_BENCHMARK_SCENES = ("talk", "spin", "wheel", "space-out")


@dataclasses.dataclass(frozen=True)
class AriaDemoSpec:
    label: str
    view_dir: Path
    start_frame: int


def _parse_aria_clip(value: str) -> AriaDemoSpec:
    """Parse ``LABEL=VIEW_DIR@NATIVE_START_FRAME``."""

    try:
        label, path_and_start = value.split("=", 1)
        view_dir, start = path_and_start.rsplit("@", 1)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "Aria clips must use LABEL=VIEW_DIR@NATIVE_START_FRAME") from error
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", label):
        raise argparse.ArgumentTypeError(
            f"Aria label must be one safe path component, got {label!r}")
    try:
        start_frame = int(start)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"invalid Aria start frame: {start!r}") from error
    path = Path(view_dir).resolve()
    if start_frame < 0:
        raise argparse.ArgumentTypeError("Aria start frame must be non-negative")
    return AriaDemoSpec(label, path, start_frame)


def _ffmpeg_executable() -> str:
    executable = shutil.which("ffmpeg")
    if executable is not None:
        return executable
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


class RawVideoWriter:
    """Atomic RGB24-to-H.264 writer backed by ffmpeg stdin."""

    def __init__(self, path: Path, width: int, height: int, fps: float,
                 *, crf: int, preset: str) -> None:
        self.path = path
        self.temporary = path.with_name(path.stem + ".tmp.mp4")
        self.width = width
        self.height = height
        self.frames = 0
        path.parent.mkdir(parents=True, exist_ok=True)
        self.temporary.unlink(missing_ok=True)
        self.process = subprocess.Popen(
            [
                _ffmpeg_executable(), "-nostdin", "-y", "-loglevel", "error",
                "-f", "rawvideo", "-pix_fmt", "rgb24", "-s:v", f"{width}x{height}",
                "-r", f"{fps:.12g}", "-i", "pipe:0", "-an", "-c:v", "libx264",
                "-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", str(self.temporary),
            ],
            stdin=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

    def write(self, image: torch.Tensor) -> None:
        if self.process.stdin is None:
            raise RuntimeError("ffmpeg stdin is closed")
        array = (image.detach().clamp(0, 1).permute(1, 2, 0).float().cpu().numpy()
                 * 255.0).round().astype(np.uint8)
        if array.shape != (self.height, self.width, 3):
            raise ValueError(
                f"video frame must be {(self.height, self.width, 3)}, got {array.shape}")
        self.process.stdin.write(array.tobytes())
        self.frames += 1

    def close(self, expected_frames: int) -> None:
        if self.process.stdin is not None:
            self.process.stdin.close()
        stderr = self.process.stderr.read().decode("utf-8", errors="replace") \
            if self.process.stderr is not None else ""
        code = self.process.wait()
        if code != 0:
            self.temporary.unlink(missing_ok=True)
            raise RuntimeError(f"ffmpeg failed with exit code {code}: {stderr.strip()}")
        if self.frames != expected_frames:
            self.temporary.unlink(missing_ok=True)
            raise RuntimeError(
                f"wrote {self.frames} frames to {self.path}, expected {expected_frames}")
        os.replace(self.temporary, self.path)

    def abort(self) -> None:
        if self.process.poll() is None:
            if self.process.stdin is not None:
                self.process.stdin.close()
            self.process.kill()
            self.process.wait()
        self.temporary.unlink(missing_ok=True)


@dataclasses.dataclass
class EncodedScene:
    gaussians: object
    gaussians_per_input: int
    raw_input_c2w: torch.Tensor
    input_c2w: torch.Tensor
    input_k: torch.Tensor
    input_t: torch.Tensor
    align_t: torch.Tensor | None
    exposure_gain: torch.Tensor | None
    exposure_bias: torch.Tensor | None
    scale: float
    scale_fit: dict | None
    exposure_fit: dict | None
    encode_seconds: float


def _atomic_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _jsonable(value):
    if dataclasses.is_dataclass(value):
        return _jsonable(dataclasses.asdict(value))
    if isinstance(value, Path):
        return str(value.resolve())
    if isinstance(value, tuple):
        return [_jsonable(item) for item in value]
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    return value


def _file_identity(path: str) -> dict:
    resolved = Path(path).resolve()
    stat = resolved.stat()
    return {
        "path": str(resolved),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


def _scene_run_config(args, item: dict, step: int) -> dict:
    """Return the semantic identity used to accept a completed scene on resume."""

    ignored = {
        "allow_legacy_resume",
        "aria_cache_root",
        "cache_root",
        "continue_on_error",
        "device",
        "dry_run",
        "only",
        "output",
        "overwrite",
        "render_chunk",
        "resume",
        "sv_decode_chunk",
    }
    if args.source != "aria":
        ignored.update({
            "aria_clip", "aria_pool_frames", "aria_input_frames",
            "aria_target_fps", "aria_sampling", "aria_display_rotation",
        })
    arguments = {
        key: _jsonable(value)
        for key, value in sorted(vars(args).items())
        if key not in ignored
    }
    if arguments.get("freeze_fractions") is None:
        arguments.pop("freeze_fractions", None)
    if args.source == "aria":
        # The default training-grid mode is omitted so signatures stay identical to
        # manifests written without this option.
        if arguments.get("aria_sampling") == "training":
            arguments.pop("aria_sampling")
        arguments["aria_clip"] = [
            clip for clip in arguments["aria_clip"] if clip["label"] == item["scene"]
        ]
        if len(arguments["aria_clip"]) != 1:
            raise ValueError(f"missing unique Aria clip config for {item['scene']}")
    for key in ("base_ckpt", "head_ckpt", "data_root", "dycheck_source_root",
                "sv_video_root", "sv_annotation_root"):
        value = arguments.get(key)
        if value:
            arguments[key] = str(Path(value).resolve())
    source = item.get("metadata")
    if source is not None:
        source = _jsonable(source)
        for key in ("video_path", "annotation_dir", "view_dir", "transforms_path"):
            value = source.get(key)
            if value:
                source[key] = str(Path(value).resolve())
    return {
        "schema": 1,
        "checkpoint_step": step,
        "checkpoints": {
            "base": _file_identity(args.base_ckpt),
            "head": _file_identity(args.head_ckpt),
        },
        "dataset": item["dataset"],
        "scene": item["scene"],
        "image_shape": list(item["shape"]),
        "arguments": arguments,
        "source_metadata": source,
    }


def _config_hash(config: dict) -> str:
    payload = json.dumps(config, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _legacy_resume_identity_matches(payload: dict, args, item: dict, step: int) -> bool:
    """Validate an unsigned manifest (no run-config signature) by its identity fields."""

    if getattr(args, "freeze_fractions", None) is not None:
        return False

    expected_decode = {
        "renderer": args.renderer,
        "magic_num": args.magic_num,
        "pixel_color": args.pixel_color,
        "duration_max": args.duration_max,
        "duration_log": args.duration_log,
        "duration_floor": args.duration_floor,
        "velocity_max": args.gs_velocity_max,
    }
    checks = (
        payload.get("dataset") == item["dataset"],
        payload.get("scene") == item["scene"],
        payload.get("model") == (args.model_label or Path(args.head_ckpt).stem),
        payload.get("base_checkpoint") == str(Path(args.base_ckpt).resolve()),
        payload.get("head_checkpoint") == str(Path(args.head_ckpt).resolve()),
        payload.get("checkpoint_step") == step,
        payload.get("image_shape") == list(item["shape"]),
        payload.get("targets_per_input_gap") == args.targets_per_input_gap,
        payload.get("freeze_fraction") == args.freeze_fraction,
        payload.get("spiral_seconds") == args.spiral_seconds,
        payload.get("spiral_window") == args.spiral_window,
        payload.get("spiral_radii_source_units") == list(args.spiral_radii),
        payload.get("spiral_rotations") == args.spiral_rotations,
        payload.get("decode") == expected_decode,
    )
    if not all(checks):
        return False
    expected_source = item.get("metadata")
    actual_source = payload.get("source_metadata")
    if expected_source is not None:
        if actual_source is None:
            return False
        for key in ("clip_id", "video_path", "annotation_dir", "usable_raw_frames",
                    "output_height", "output_width"):
            expected = expected_source.get(key)
            actual = actual_source.get(key)
            if key in {"video_path", "annotation_dir"}:
                expected = str(Path(expected).resolve()) if expected else expected
                actual = str(Path(actual).resolve()) if actual else actual
            if expected != actual:
                return False
    return True


def _video_matches_manifest(path: Path, expected_frames: int,
                            image_shape: list[int]) -> bool:
    try:
        result = subprocess.run(
            [
                shutil.which("ffprobe") or "ffprobe", "-v", "error",
                "-select_streams", "v:0", "-count_frames",
                "-show_entries", "stream=codec_name,pix_fmt,width,height,nb_read_frames",
                "-of", "json", str(path),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        streams = json.loads(result.stdout).get("streams", [])
        if len(streams) != 1:
            return False
        stream = streams[0]
        return (
            stream.get("codec_name") == "h264"
            and stream.get("pix_fmt") == "yuv420p"
            and int(stream.get("height", -1)) == int(image_shape[0])
            and int(stream.get("width", -1)) == int(image_shape[1])
            and int(stream.get("nb_read_frames", -1)) == expected_frames
        )
    except (OSError, subprocess.SubprocessError, ValueError, json.JSONDecodeError):
        return False


def _artifacts_match_manifest(scene_dir: Path, payload: dict) -> bool:
    replay_frames = int(payload.get("replay_frames", 0))
    freeze_frames = int(payload.get("freeze_spiral_frames", 0))
    image_shape = payload.get("image_shape")
    video_shape = payload.get("video_shape", image_shape)
    if (replay_frames <= 0 or freeze_frames <= 0
            or not isinstance(image_shape, list) or not isinstance(video_shape, list)):
        return False
    replay = scene_dir / "replay.mp4"
    freeze = scene_dir / "freeze_spiral.mp4"
    poster = scene_dir / "poster.png"
    query = scene_dir / "query_path.npz"
    if not all(path.is_file() and path.stat().st_size > 0
               for path in (replay, freeze, poster, query)):
        return False
    try:
        with Image.open(poster) as image:
            image.verify()
        with Image.open(poster) as image:
            if image.size != (int(video_shape[1]), int(video_shape[0])):
                return False
        with np.load(query, allow_pickle=False) as arrays:
            required = {
                "replay_c2w", "replay_intrinsics_px", "replay_timestamps",
                "replay_visible_inputs", "freeze_c2w", "freeze_intrinsics_px",
                "freeze_timestamps", "freeze_visible_inputs", "freeze_replay_indices",
            }
            if set(arrays.files) != required:
                return False
            if any(len(arrays[key]) != replay_frames for key in (
                    "replay_c2w", "replay_intrinsics_px", "replay_timestamps",
                    "replay_visible_inputs")):
                return False
            if any(len(arrays[key]) != freeze_frames for key in (
                    "freeze_c2w", "freeze_intrinsics_px", "freeze_timestamps",
                    "freeze_visible_inputs", "freeze_replay_indices")):
                return False
            replay_indices = np.arange(replay_frames, dtype=np.int64)
            replay_hash = _array_path_hash((
                arrays["replay_c2w"], arrays["replay_intrinsics_px"],
                arrays["replay_timestamps"], arrays["replay_visible_inputs"],
                replay_indices,
            ))
            freeze_hash = _array_path_hash((
                arrays["freeze_c2w"], arrays["freeze_intrinsics_px"],
                arrays["freeze_timestamps"], arrays["freeze_visible_inputs"],
                arrays["freeze_replay_indices"],
            ))
            if (replay_hash != payload.get("replay_path_sha256")
                    or freeze_hash != payload.get("freeze_path_sha256")):
                return False
            routed = arrays["freeze_replay_indices"]
            if not np.array_equal(routed[routed >= 0], replay_indices):
                return False
    except (OSError, ValueError):
        return False
    return (
        _video_matches_manifest(replay, replay_frames, video_shape)
        and _video_matches_manifest(freeze, freeze_frames, video_shape)
    )


def _resume_scene_is_valid(scene_dir: Path, payload: dict, args, item: dict,
                           step: int) -> bool:
    config = _scene_run_config(args, item, step)
    signature = payload.get("run_config_sha256")
    if signature is not None:
        if signature != _config_hash(config) or payload.get("run_config") != config:
            return False
    elif not (
        args.allow_legacy_resume
        and _legacy_resume_identity_matches(payload, args, item, step)
    ):
        return False
    return _artifacts_match_manifest(scene_dir, payload)


def _path_hash(path: DemoPath) -> str:
    digest = hashlib.sha256()
    for tensor in (path.c2w, path.intrinsics_px, path.timestamps,
                   path.visible_inputs, path.replay_indices):
        value = tensor.detach().cpu().contiguous().numpy()
        digest.update(str(value.dtype).encode())
        digest.update(str(value.shape).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def _array_path_hash(values: tuple[np.ndarray, ...]) -> str:
    digest = hashlib.sha256()
    for value in values:
        contiguous = np.ascontiguousarray(value)
        digest.update(str(contiguous.dtype).encode())
        digest.update(str(contiguous.shape).encode())
        digest.update(contiguous.tobytes())
    return digest.hexdigest()


def _primary_trailing_target(batch: BenchmarkClipBatch) \
        -> tuple[float | None, torch.Tensor | None, torch.Tensor | None]:
    input_last = float(batch.input["timestamps"][-1])
    candidates = [index for index, meta in enumerate(batch.target_meta)
                  if meta.get("kind") == "time"
                  and float(batch.target["timestamps"][index]) > input_last]
    if not candidates:
        return None, None, None
    index = min(candidates, key=lambda j: float(batch.target["timestamps"][j]))
    return (
        float(batch.target["timestamps"][index]),
        batch.target["extrinsics_c2w"][index],
        batch.target["intrinsics_px"][index],
    )


def _aria_window_indices(timestamps: torch.Tensor, start_frame: int,
                         pool_frames: int, input_frames: int,
                         target_fps: float,
                         sampling: str = "training",
                         ) -> tuple[list[int], list[int], int, float]:
    """Build either a training-grid or contiguous Aria source window."""

    if pool_frames < 2 or input_frames < 2 or input_frames >= pool_frames:
        raise ValueError(
            f"Aria window needs 2 <= inputs < pool, got {input_frames}/{pool_frames}")
    if target_fps <= 0:
        raise ValueError(f"Aria target FPS must be positive, got {target_fps}")
    duration = float(timestamps[-1] - timestamps[0])
    native_fps = ((len(timestamps) - 1) / duration) if duration > 1e-6 else target_fps
    if sampling == "training":
        stride = max(1, int(round(native_fps / target_fps)))
    elif sampling == "dense":
        stride = 1
    else:
        raise ValueError(f"unknown Aria sampling mode: {sampling}")
    if sampling == "training" and start_frame % stride:
        raise ValueError(
            f"Aria start frame {start_frame} is off the training FPS grid stride {stride}")
    stop = start_frame + stride * pool_frames
    if start_frame < 0 or stop - stride >= len(timestamps):
        raise ValueError(
            f"Aria FPS-grid window start={start_frame}, stride={stride}, "
            f"pool={pool_frames} exceeds a {len(timestamps)}-frame sequence")
    pool = list(range(start_frame, stop, stride))
    if sampling == "dense":
        # Prefer an exact integer cadence when either the half-open or inclusive
        # interval divides cleanly.  This gives 0,2,...,126 for 128/64 and
        # 0,2,...,900 for a 901/451 thirty-second window.
        if pool_frames % input_frames == 0:
            step = pool_frames // input_frames
            offsets = [index * step for index in range(input_frames)]
        elif (pool_frames - 1) % (input_frames - 1) == 0:
            step = (pool_frames - 1) // (input_frames - 1)
            offsets = [index * step for index in range(input_frames)]
        else:
            offsets = [int(index * pool_frames // input_frames)
                       for index in range(input_frames)]
    else:
        offsets = [int(round(value))
                   for value in np.linspace(0, pool_frames - 1, input_frames)]
    inputs = [pool[offset] for offset in offsets]
    if len(set(inputs)) != input_frames:
        raise ValueError("Aria input sampling produced duplicate frame indices")
    return pool, inputs, stride, native_fps


def _ensure_aria_window_cache(sequence: Aria4DGTSequence,
                              frame_indices: list[int]) -> None:
    """Decode only the selected Aria frames using the training JPEG/resize contract."""

    cache_dir = Path(sequence.cache_dir)
    cache_dir.parent.mkdir(parents=True, exist_ok=True)
    video = Path(sequence.view_dir) / "videos.mp4"
    video_stat = video.stat()
    expected_metadata = {
        "view_dir": str(Path(sequence.view_dir).resolve()),
        "video_size": video_stat.st_size,
        "video_mtime_ns": video_stat.st_mtime_ns,
        "image_shape": list(sequence.image_shape),
        "native_indices": frame_indices,
    }

    def valid() -> bool:
        metadata_path = cache_dir / "project_demo_window.json"
        required = [cache_dir / f"{index:06d}.jpg" for index in frame_indices]
        if not ((cache_dir / ".done").is_file() and metadata_path.is_file()
                and all(path.is_file() for path in required)):
            return False
        try:
            return json.loads(metadata_path.read_text(encoding="utf-8")) == expected_metadata
        except (OSError, json.JSONDecodeError):
            return False

    lock_path = cache_dir.parent / f".{cache_dir.name}.lock"
    with lock_path.open("w", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if valid():
            return
        staging = Path(tempfile.mkdtemp(prefix=f".{cache_dir.name}.", dir=cache_dir.parent))
        decoded = staging / "decoded"
        final = staging / "final"
        decoded.mkdir()
        final.mkdir()
        try:
            select = "+".join(f"eq(n\\,{index})" for index in frame_indices)
            height, width = sequence.image_shape
            command = [
                _ffmpeg_executable(), "-nostdin", "-y", "-loglevel", "error",
                "-i", str(video), "-vf", f"select={select},scale={width}:{height}",
                # Preserve exactly the selected frames without duplicating them to
                # fill timestamp gaps. The legacy -vsync option was removed in FFmpeg 9.
                "-fps_mode", "passthrough", "-frames:v", str(len(frame_indices)),
                "-q:v", "2", "-start_number", "0",
                str(decoded / "%06d.jpg"),
            ]
            print(
                f"[demo] extracting {len(frame_indices)} Aria frames -> {cache_dir}",
                flush=True,
            )
            subprocess.run(command, check=True)
            files = sorted(decoded.glob("*.jpg"))
            if len(files) != len(frame_indices):
                raise RuntimeError(
                    f"ffmpeg extracted {len(files)} Aria frames, "
                    f"expected {len(frame_indices)}")
            for source, native_index in zip(files, frame_indices):
                os.replace(source, final / f"{native_index:06d}.jpg")
            _atomic_json(final / "project_demo_window.json", expected_metadata)
            (final / ".done").touch()
            if cache_dir.exists():
                shutil.rmtree(cache_dir)
            os.replace(final, cache_dir)
        finally:
            shutil.rmtree(staging, ignore_errors=True)


def _load_aria_demo_clip(sequence: Aria4DGTSequence, spec: AriaDemoSpec,
                         pool_frames: int, input_frames: int,
                         target_fps: float, sampling: str) -> BenchmarkClipBatch:
    _, input_indices, _, _ = _aria_window_indices(
        sequence.timestamps, spec.start_frame, pool_frames, input_frames,
        target_fps, sampling)
    _ensure_aria_window_cache(sequence, input_indices)
    input_pack = sequence._pack(input_indices)  # noqa: SLF001 - exact dataset contract
    clip_spec = BenchmarkClipSpec(
        "aria", spec.label, str(spec.view_dir), spec.start_frame,
        None, (".",), 0)
    return BenchmarkClipBatch(clip_spec, input_pack, {}, [], None, 0)


def build_scene_paths(batch: BenchmarkClipBatch, args) -> tuple[DemoPath, DemoPath]:
    trailing_t, trailing_c2w, trailing_k = _primary_trailing_target(batch)
    replay = build_replay_path(
        batch.input["extrinsics_c2w"].float(),
        batch.input["intrinsics_px"].float(),
        batch.input["timestamps"].float(),
        targets_per_input_gap=args.targets_per_input_gap,
        anchor_frames=args.anchor_frames,
        trailing_timestamp=trailing_t,
        trailing_c2w=trailing_c2w,
        trailing_intrinsics_px=trailing_k,
    )
    spiral_frames = max(3, int(round(replay.fps * args.spiral_seconds)))
    common = {
        "spiral_frames": spiral_frames,
        "spiral_window": args.spiral_window,
        "radii": tuple(args.spiral_radii),
        "rotations": args.spiral_rotations,
    }
    if args.freeze_fractions is None:
        freeze = build_freeze_spiral_path(
            replay,
            batch.input["extrinsics_c2w"].float(),
            batch.input["timestamps"].float(),
            freeze_fraction=args.freeze_fraction,
            **common,
        )
    else:
        freeze = build_multi_freeze_spiral_path(
            replay,
            batch.input["extrinsics_c2w"].float(),
            batch.input["timestamps"].float(),
            freeze_fractions=tuple(args.freeze_fractions),
            **common,
        )
    return replay, freeze


def _allocate_scene_storage(gaussians, num_inputs: int, anchor_frames: int):
    first = {field: getattr(gaussians, field)[0] for field in _G_FIELDS}
    count = first["means"].shape[0]
    if count % anchor_frames:
        raise ValueError(
            f"anchor emitted {count} Gaussians for {anchor_frames} frames; not frame-major")
    per_frame = count // anchor_frames
    storage = {
        field: value.new_empty((num_inputs * per_frame, *value.shape[1:]))
        for field, value in first.items()
    }
    for field, value in first.items():
        storage[field][:count].copy_(value)
    return storage, per_frame, count


def encode_scene(batch: BenchmarkClipBatch, args, model, predictor, renderer,
                 device: torch.device) -> EncodedScene:
    """Run the streaming evaluator's causal ingest once and retain frame-major emissions."""

    inp = batch.input
    height, width = inp["image"].shape[-2:]
    num_inputs = len(inp["image"])
    n_anchor = args.anchor_frames
    if num_inputs < n_anchor:
        raise ValueError(f"scene has {num_inputs} inputs but needs {n_anchor} anchors")
    if args.keyframe_interval != 1 or args.merge != "none":
        raise ValueError("demo videos require --keyframe_interval 1 --merge none")

    cuda = device.type == "cuda" and torch.cuda.is_available()
    amp_dtype = (torch.bfloat16 if cuda and torch.cuda.is_bf16_supported()
                 else torch.float16 if cuda else None)

    def amp_ctx():
        return (torch.autocast(device_type="cuda", dtype=amp_dtype)
                if cuda else contextlib.nullcontext())

    def fp32_ctx():
        return (torch.autocast(device_type="cuda", enabled=False)
                if cuda else contextlib.nullcontext())

    started = time.time()
    images = inp["image"][None].to(device)
    raw_input_c2w = inp["extrinsics_c2w"][None].to(device).float()
    input_c2w = raw_input_c2w
    input_k = inp["intrinsics_px"][None].to(device).float()
    input_t = inp["timestamps"][None].to(device).float()
    align_t = None
    if args.align_cameras:
        align_t = canonical_from_anchor(input_c2w[:, :n_anchor])
        input_c2w = torch.matmul(align_t[:, None], input_c2w)

    scale0 = float(compute_anchor_scale(
        model, images, n_anchor, source=args.anchor_scale_source)[0])
    encoder = StreamingEncoder(
        model.aggregator,
        window=args.window,
        keyframe_interval=args.keyframe_interval,
        cache_dtype=amp_dtype,
        keep_specials=args.keep_specials,
    )
    anchor_images = images[:, :n_anchor]
    with amp_ctx():
        outputs, patch_starts = encoder.init_anchor(anchor_images)
    with fp32_ctx():
        depth, raw = run_heads(model, outputs, patch_starts, anchor_images)

    scale_fit = None
    if args.anchor_scale_fit:
        probe = list(range(2, n_anchor))
        multiplier, curve = fit_anchor_scale(
            {"depth": depth, "gaussian_params": raw}, predictor, renderer,
            anchor_images, input_c2w[:, :n_anchor], input_k[:, :n_anchor],
            input_t[:, :n_anchor], (height, width), scale0, probe,
            pixel_color=args.pixel_color)
        scale = scale0 * multiplier
        scale_fit = {
            "chosen_multiplier": multiplier,
            "unfitted_scale": scale0,
            "curve": {f"{key:g}": value for key, value in sorted(curve.items())},
        }
    else:
        scale = scale0 * args.anchor_scale_mult

    input_c2w_scaled = input_c2w.clone()
    input_c2w_scaled[..., :3, 3] /= scale
    with fp32_ctx():
        anchor_gaussians = predictor(
            {"depth": depth, "gaussian_params": raw},
            input_c2w_scaled[:, :n_anchor], input_k[:, :n_anchor],
            input_t[:, :n_anchor], (height, width), depth_scale=1.0,
            pixel_colors=(anchor_images if args.pixel_color else None))
    storage, per_frame, offset = _allocate_scene_storage(
        anchor_gaussians, num_inputs, n_anchor)

    exposure_gain = exposure_bias = None
    exposure_info = None
    if args.exposure_fit:
        probe = torch.arange(2, n_anchor, dtype=torch.long, device=device)
        intrinsics_norm = normalize_intrinsics(input_k[:, :n_anchor], (height, width))
        probe_render = renderer(
            anchor_gaussians,
            input_c2w_scaled[:, probe],
            intrinsics_norm[:, probe],
            input_t[:, probe],
            (height, width),
            prefix_counts=probe[None] * per_frame,
        )["color"][0]
        exposure_gain, exposure_bias = fit_exposure_probe(
            probe_render, images[0, probe])
        exposure_info = {
            "gain": [float(value) for value in exposure_gain],
            "bias": [float(value) for value in exposure_bias],
            "probe_anchor_indices": probe.tolist(),
        }

    del outputs, depth, raw, anchor_gaussians
    for index in range(n_anchor, num_inputs):
        image = images[:, index:index + 1]
        with amp_ctx():
            outputs, patch_starts, is_keyframe = encoder.step(image, feedback=None)
        if not is_keyframe:
            raise RuntimeError("demo encoding unexpectedly skipped an input frame")
        with fp32_ctx():
            depth, raw = run_heads(model, outputs, patch_starts, image)
            gaussians = predictor(
                {"depth": depth, "gaussian_params": raw},
                input_c2w_scaled[:, index:index + 1],
                input_k[:, index:index + 1],
                input_t[:, index:index + 1],
                (height, width),
                depth_scale=1.0,
                pixel_colors=(image if args.pixel_color else None),
            )
        fields = {field: getattr(gaussians, field)[0] for field in _G_FIELDS}
        if fields["means"].shape[0] != per_frame:
            raise RuntimeError(
                f"input {index} emitted {fields['means'].shape[0]} Gaussians; "
                f"anchor frames emitted {per_frame} each")
        for field, value in fields.items():
            storage[field][offset:offset + per_frame].copy_(value)
        offset += per_frame
        del outputs, depth, raw, gaussians
    if offset != num_inputs * per_frame:
        raise AssertionError((offset, num_inputs, per_frame))

    scene_gaussians = fields_to_gaussians(storage)
    raw_c2w = raw_input_c2w[0]
    return EncodedScene(
        gaussians=scene_gaussians,
        gaussians_per_input=per_frame,
        raw_input_c2w=raw_c2w,
        input_c2w=input_c2w_scaled[0],
        input_k=input_k[0],
        input_t=input_t[0],
        align_t=align_t,
        exposure_gain=exposure_gain,
        exposure_bias=exposure_bias,
        scale=scale,
        scale_fit=scale_fit,
        exposure_fit=exposure_info,
        encode_seconds=time.time() - started,
    )


def _transform_query_cameras(path: DemoPath, encoded: EncodedScene) -> torch.Tensor:
    c2w = path.c2w.to(encoded.input_c2w)
    if encoded.align_t is not None:
        c2w = torch.matmul(encoded.align_t[:, None], c2w[None])[0]
    c2w = c2w.clone()
    c2w[:, :3, 3] /= encoded.scale
    return c2w


def _display_frame(image: torch.Tensor, rotation: str) -> torch.Tensor:
    if rotation == "none":
        return image
    if rotation == "cw":
        return torch.rot90(image, k=-1, dims=(-2, -1)).contiguous()
    if rotation == "ccw":
        return torch.rot90(image, k=1, dims=(-2, -1)).contiguous()
    raise ValueError(f"unknown display rotation: {rotation}")


def render_scene_videos(batch: BenchmarkClipBatch, replay: DemoPath, freeze: DemoPath,
                        encoded: EncodedScene, args, scene_dir: Path,
                        renderer, device: torch.device,
                        display_rotation: str = "none") -> dict:
    """Render the freeze path once and route its base frames to the replay video."""

    height, width = batch.input["image"].shape[-2:]
    video_height, video_width = ((width, height)
                                 if display_rotation != "none" else (height, width))
    replay_path = scene_dir / "replay.mp4"
    freeze_path = scene_dir / "freeze_spiral.mp4"
    poster_path = scene_dir / "poster.png"
    replay_writer = RawVideoWriter(
        replay_path, video_width, video_height, replay.fps, crf=args.video_crf,
        preset=args.video_preset)
    freeze_writer = RawVideoWriter(
        freeze_path, video_width, video_height, freeze.fps, crf=args.video_crf,
        preset=args.video_preset)
    query_c2w = _transform_query_cameras(freeze, encoded)
    query_k = freeze.intrinsics_px.to(device).float()
    query_k_norm = normalize_intrinsics(query_k[None], (height, width))
    query_t = freeze.timestamps.to(device).float()[None]
    counts = (freeze.visible_inputs.to(device) * encoded.gaussians_per_input)[None]
    replay_written = 0
    poster_written = False
    started = time.time()
    try:
        with torch.inference_mode():
            for begin in range(0, len(freeze.timestamps), args.render_chunk):
                end = min(begin + args.render_chunk, len(freeze.timestamps))
                output = renderer(
                    encoded.gaussians,
                    query_c2w[None, begin:end],
                    query_k_norm[:, begin:end],
                    query_t[:, begin:end],
                    (height, width),
                    prefix_counts=counts[:, begin:end],
                )["color"][0]
                if encoded.exposure_gain is not None:
                    output = apply_exposure(
                        output, encoded.exposure_gain, encoded.exposure_bias)
                for local, image in enumerate(output):
                    image = _display_frame(image, display_rotation)
                    frame_index = begin + local
                    freeze_writer.write(image)
                    replay_index = int(freeze.replay_indices[frame_index])
                    if replay_index >= 0:
                        if replay_index != replay_written:
                            raise RuntimeError(
                                f"replay routing expected {replay_written}, got {replay_index}")
                        replay_writer.write(image)
                        replay_written += 1
                        if replay_index == freeze.freeze_index and not poster_written:
                            array = (image.detach().clamp(0, 1).permute(1, 2, 0)
                                     .float().cpu().numpy() * 255.0).round().astype(np.uint8)
                            Image.fromarray(array).save(poster_path)
                            poster_written = True
                del output
        replay_writer.close(len(replay.timestamps))
        freeze_writer.close(len(freeze.timestamps))
    except Exception:
        replay_writer.abort()
        freeze_writer.abort()
        raise
    if not poster_written:
        raise RuntimeError("freeze event poster was not written")
    return {
        "replay_video": str(replay_path),
        "freeze_spiral_video": str(freeze_path),
        "poster": str(poster_path),
        "replay_frames": len(replay.timestamps),
        "freeze_spiral_frames": len(freeze.timestamps),
        "fps": replay.fps,
        "video_shape": [video_height, video_width],
        "display_rotation": display_rotation,
        "render_seconds": time.time() - started,
    }


def _save_query_path(scene_dir: Path, replay: DemoPath, freeze: DemoPath) -> str:
    path = scene_dir / "query_path.npz"
    temporary = scene_dir / "query_path.tmp.npz"
    np.savez_compressed(
        temporary,
        replay_c2w=replay.c2w.cpu().numpy(),
        replay_intrinsics_px=replay.intrinsics_px.cpu().numpy(),
        replay_timestamps=replay.timestamps.cpu().numpy(),
        replay_visible_inputs=replay.visible_inputs.cpu().numpy(),
        freeze_c2w=freeze.c2w.cpu().numpy(),
        freeze_intrinsics_px=freeze.intrinsics_px.cpu().numpy(),
        freeze_timestamps=freeze.timestamps.cpu().numpy(),
        freeze_visible_inputs=freeze.visible_inputs.cpu().numpy(),
        freeze_replay_indices=freeze.replay_indices.cpu().numpy(),
    )
    os.replace(temporary, path)
    return str(path)


def _parser() -> argparse.ArgumentParser:
    parser = build_stream_parser()
    parser.description = __doc__
    parser.set_defaults(
        output="outputs/demo_videos",
        head_ckpt="checkpoints/memento_base.pt",
        lpips=False,
        anytime_source="off",
        merge="none",
        renderer="2dgs",
        anchor_scale_fit=True,
        exposure_fit=True,
        align_cameras=True,
        gs_velocity_max=2.0,
        ms3_downmax_mult=8.0,
        omega_downmax_mult=8.0,
        ms3_clamp=1e-4,
        omega_clamp=1e-4,
        scale_footprint=True,
        duration_max=4000.0,
        duration_log=True,
        duration_floor=0.06,
    )
    parser.add_argument("--source", choices=("benchmark", "spatialvid", "aria"), required=True)
    parser.add_argument("--sv_video_root", default=SPATIALVID_DEFAULT_VIDEO_ROOT)
    parser.add_argument("--sv_annotation_root", default=SPATIALVID_DEFAULT_ANNOTATION_ROOT)
    parser.add_argument("--sv_max_raw_frames", type=int, default=0)
    parser.add_argument("--sv_decode_chunk", type=int, default=32)
    parser.add_argument(
        "--aria_clip",
        action="append",
        type=_parse_aria_clip,
        default=[],
        metavar="LABEL=VIEW_DIR@NATIVE_START_FRAME",
    )
    parser.add_argument("--aria_pool_frames", type=int, default=128)
    parser.add_argument("--aria_input_frames", type=int, default=64)
    parser.add_argument("--aria_target_fps", type=float, default=15.0)
    parser.add_argument(
        "--aria_sampling",
        choices=("training", "dense"),
        default="training",
        help=(
            "Use the canonical training FPS grid, or a contiguous native-frame "
            "window for smoother camera replay."
        ),
    )
    parser.add_argument("--aria_cache_root", default="/tmp/demo_aria_cache")
    parser.add_argument(
        "--aria_display_rotation", choices=("none", "cw", "ccw"), default="cw")
    parser.add_argument("--targets_per_input_gap", type=int, default=2)
    parser.add_argument("--freeze_fraction", type=float, default=0.5)
    parser.add_argument(
        "--freeze_fractions",
        nargs="+",
        type=float,
        default=None,
        help=(
            "Insert multiple fixed-time spirals at these strictly increasing replay "
            "fractions. Overrides --freeze_fraction when provided."
        ),
    )
    parser.add_argument("--spiral_seconds", type=float, default=1.5)
    parser.add_argument("--spiral_window", type=int, default=32)
    parser.add_argument("--spiral_radii", nargs=3, type=float,
                        default=(0.05, 0.05, 0.005), metavar=("X", "Y", "Z"))
    parser.add_argument("--spiral_rotations", type=float, default=1.0)
    parser.add_argument("--video_crf", type=int, default=18)
    parser.add_argument("--video_preset", default="medium")
    parser.add_argument("--model_label", default="")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--allow_legacy_resume",
        action="store_true",
        help="Trust unsigned manifests after compatibility checks.",
    )
    parser.add_argument("--continue_on_error", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    return parser


def _iter_scenes(args):
    if args.source == "benchmark":
        only = tuple(args.only) if args.only else DEFAULT_BENCHMARK_SCENES
        for spec in select_benchmark_clips(tuple(args.datasets), only):
            image_shape, _ = benchmark_image_shapes(
                spec, args.data_root, nominal_size=args.nominal_size,
                model_multiple=args.magic_patch)
            if args.image_size is not None:
                image_shape = (args.image_size, args.image_size)
            time_spec = dataclasses.replace(
                spec, views=(spec.views[0],), expected_targets=64)
            yield {
                "dataset": spec.dataset,
                "scene": spec.label,
                "shape": image_shape,
                "load": lambda time_spec=time_spec, image_shape=image_shape: load_benchmark_clip(
                    time_spec,
                    data_root=args.data_root,
                    cache_root=args.cache_root,
                    image_shape=image_shape,
                    dycheck_source_root=args.dycheck_source_root,
                ),
            }
        return

    if args.source == "aria":
        specs = list(args.aria_clip)
        labels = [spec.label for spec in specs]
        if len(labels) != len(set(labels)):
            raise ValueError(f"duplicate Aria labels: {labels}")
        requested = set(args.only)
        if requested:
            unknown = requested - set(labels)
            if unknown:
                raise ValueError(f"unknown Aria labels in --only: {sorted(unknown)}")
            specs = [spec for spec in specs if spec.label in requested]
        image_shape = ((args.image_size, args.image_size)
                       if args.image_size is not None else (512, 512))
        for spec in specs:
            for required in ("transforms.json", "videos.mp4"):
                if not (spec.view_dir / required).is_file():
                    raise FileNotFoundError(
                        f"Aria view directory lacks {required}: {spec.view_dir}")
            source_key = hashlib.sha256(str(spec.view_dir).encode("utf-8")).hexdigest()[:10]
            sampling_key = args.aria_sampling
            if args.aria_sampling == "training":
                sampling_key += f"_tfps{args.aria_target_fps:g}"
            cache_key = (
                f"{spec.label}_{source_key}_s{spec.start_frame}_p{args.aria_pool_frames}"
                f"_i{args.aria_input_frames}_{sampling_key}")
            sequence = Aria4DGTSequence(
                str(spec.view_dir),
                cache_root=str(Path(args.aria_cache_root) / spec.label),
                image_shape=image_shape,
                direct_view_dir=True,
                cache_key=cache_key,
            )
            pool, inputs, stride, native_fps = _aria_window_indices(
                sequence.timestamps, spec.start_frame, args.aria_pool_frames,
                args.aria_input_frames, args.aria_target_fps, args.aria_sampling)
            sampled_fps = native_fps / stride
            metadata = {
                "clip_id": spec.label,
                "view_dir": str(spec.view_dir),
                "video_path": str(spec.view_dir / "videos.mp4"),
                "transforms_path": str(spec.view_dir / "transforms.json"),
                "source_frame_count": sequence.num_frames,
                "native_width": sequence.native_wh[0],
                "native_height": sequence.native_wh[1],
                "timestamp_native_fps": native_fps,
                "target_grid_fps": (
                    args.aria_target_fps
                    if args.aria_sampling == "training"
                    else sampled_fps
                ),
                "target_grid_stride": stride,
                "pool_frames": len(pool),
                "input_frames": len(inputs),
                "native_start_frame": pool[0],
                "native_stop_frame_exclusive": pool[-1] + stride,
                "native_input_indices": inputs,
                "training_data_qualitative_only": True,
                "display_rotation": args.aria_display_rotation,
            }
            if args.aria_sampling == "dense":
                metadata.update({
                    "sampling_mode": "dense",
                    "requested_target_fps": args.aria_target_fps,
                    "sampled_pool_fps": sampled_fps,
                })
            yield {
                "dataset": "aria",
                "scene": spec.label,
                "shape": image_shape,
                "metadata": metadata,
                "display_rotation": args.aria_display_rotation,
                "load": lambda sequence=sequence, spec=spec: _load_aria_demo_clip(
                    sequence, spec, args.aria_pool_frames, args.aria_input_frames,
                    args.aria_target_fps, args.aria_sampling),
            }
        return

    ids = spatialvid_ids(
        args.sv_video_root, args.sv_annotation_root, tuple(args.only))
    for clip_id in ids:
        fixed_shape = ((args.image_size, args.image_size)
                       if args.image_size is not None else None)
        metadata = inspect_spatialvid_clip(
            clip_id, args.sv_video_root, args.sv_annotation_root,
            image_shape=fixed_shape, max_raw_frames=args.sv_max_raw_frames)
        yield {
            "dataset": "spatialvid",
            "scene": clip_id,
            "shape": metadata.output_hw,
            "metadata": dataclasses.asdict(metadata),
            "load": lambda clip_id=clip_id, shape=metadata.output_hw: load_spatialvid_clip(
                clip_id,
                args.sv_video_root,
                args.sv_annotation_root,
                image_shape=shape,
                max_raw_frames=args.sv_max_raw_frames,
                decode_chunk_size=args.sv_decode_chunk,
            ),
        }


def main() -> None:
    parser = _parser()
    args = parser.parse_args()
    check_anchor_scale_flags(parser, args)
    if args.merge != "none" or args.keyframe_interval != 1:
        parser.error("demo videos require --merge none --keyframe_interval 1")
    if args.targets_per_input_gap < 1:
        parser.error("--targets_per_input_gap must be positive")
    if args.spiral_seconds <= 0 or args.spiral_window < 2:
        parser.error("spiral duration/window must be positive")
    if args.freeze_fractions is not None:
        if any(not 0.0 < value < 1.0 for value in args.freeze_fractions):
            parser.error("--freeze_fractions values must lie strictly between 0 and 1")
        if any(right <= left for left, right in zip(
                args.freeze_fractions, args.freeze_fractions[1:])):
            parser.error("--freeze_fractions must be strictly increasing")
    if args.resume and args.overwrite:
        parser.error("--resume and --overwrite are mutually exclusive")
    if args.allow_legacy_resume and not args.resume:
        parser.error("--allow_legacy_resume requires --resume")
    if args.target_lookahead != 0 or args.prefix_quantize != 0:
        parser.error(
            "video rendering does not support --target_lookahead or --prefix_quantize")
    if args.source == "aria":
        if not args.aria_clip:
            parser.error("--source aria requires at least one --aria_clip")
        if args.aria_input_frames < args.anchor_frames:
            parser.error("--aria_input_frames must be at least --anchor_frames")
        if args.aria_input_frames >= args.aria_pool_frames:
            parser.error("--aria_input_frames must be smaller than --aria_pool_frames")

    scenes = list(_iter_scenes(args))
    print(f"[demo] source={args.source}, scenes={len(scenes)}, "
          f"model={args.model_label or Path(args.head_ckpt).stem}", flush=True)
    for item in scenes:
        print(f"  {item['dataset']}/{item['scene']} @ {item['shape']}", flush=True)
    if args.dry_run:
        return

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    torch.manual_seed(0)
    np.random.seed(0)
    model, predictor, renderer, step, use_feedback = _load_model(args, device)
    completed, failures = {}, {}

    for position, item in enumerate(scenes, 1):
        key = f"{item['dataset']}/{item['scene']}"
        scene_dir = output / item["dataset"] / item["scene"]
        manifest_path = scene_dir / "manifest.json"
        if args.resume and manifest_path.is_file():
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
            if _resume_scene_is_valid(scene_dir, payload, args, item, step):
                completed[key] = payload
                print(f"[demo] [{position}/{len(scenes)}] resume {key}", flush=True)
                continue
            raise RuntimeError(
                f"{key}: committed scene does not match this run or failed integrity "
                "checks; use a different output root or pass --overwrite")
        if scene_dir.exists():
            if args.resume:
                # A manifest is the commit marker. Anything else is an interrupted,
                # scene-local render and is safe to regenerate atomically.
                shutil.rmtree(scene_dir)
            elif not args.overwrite and any(scene_dir.iterdir()):
                raise FileExistsError(
                    f"{scene_dir} exists; pass --resume or --overwrite")
            elif args.overwrite:
                shutil.rmtree(scene_dir)
        scene_dir.mkdir(parents=True, exist_ok=True)
        print(f"[demo] [{position}/{len(scenes)}] rendering {key}", flush=True)
        started = time.time()
        batch = encoded = None
        try:
            batch = item["load"]()
            replay, freeze = build_scene_paths(batch, args)
            if any(size % args.magic_patch for size in item["shape"]):
                raise ValueError(
                    f"{key}: image shape {item['shape']} is not divisible by "
                    f"magic_patch={args.magic_patch}")
            with torch.inference_mode():
                encoded = encode_scene(
                    batch, args, model, predictor, renderer, device)
                videos = render_scene_videos(
                    batch, replay, freeze, encoded, args, scene_dir, renderer, device,
                    display_rotation=item.get("display_rotation", "none"))
            query_file = _save_query_path(scene_dir, replay, freeze)
            run_config = _scene_run_config(args, item, step)
            freeze_events = [dataclasses.asdict(event) for event in freeze.freeze_events]
            spiral_event_count = len(freeze_events) or 1
            spiral_frames_per_event = (
                len(freeze.timestamps) - len(replay.timestamps)
            ) // spiral_event_count + 1
            payload = {
                "dataset": item["dataset"],
                "scene": item["scene"],
                "model": args.model_label or Path(args.head_ckpt).stem,
                "base_checkpoint": str(Path(args.base_ckpt).resolve()),
                "head_checkpoint": str(Path(args.head_ckpt).resolve()),
                "checkpoint_step": step,
                "image_shape": list(item["shape"]),
                "inputs": len(batch.input["image"]),
                "targets_per_input_gap": args.targets_per_input_gap,
                "causal_prefix": "searchsorted(input_t, query_t, right=True), anchor-clamped",
                "s_anchor": encoded.scale,
                "anchor_scale_fit": encoded.scale_fit,
                "exposure_fit": encoded.exposure_fit,
                "query_path": query_file,
                "replay_path_sha256": _path_hash(replay),
                "freeze_path_sha256": _path_hash(freeze),
                "freeze_fraction": (
                    args.freeze_fraction
                    if args.freeze_fractions is None
                    else args.freeze_fractions[0]
                ),
                "freeze_fractions": [event["fraction"] for event in freeze_events],
                "freeze_timestamp": freeze.freeze_timestamp,
                "freeze_timestamps": [event["timestamp"] for event in freeze_events],
                "freeze_events": freeze_events,
                "spiral_seconds": args.spiral_seconds,
                "spiral_events": spiral_event_count,
                "spiral_frames": spiral_frames_per_event,
                "spiral_frames_total": spiral_frames_per_event * spiral_event_count,
                "spiral_window": args.spiral_window,
                "spiral_radii_source_units": list(args.spiral_radii),
                "spiral_rotations": args.spiral_rotations,
                "spiral_smooth_closed_loop": True,
                "decode": {
                    "renderer": args.renderer,
                    "magic_num": args.magic_num,
                    "pixel_color": args.pixel_color,
                    "duration_max": args.duration_max,
                    "duration_log": args.duration_log,
                    "duration_floor": args.duration_floor,
                    "velocity_max": args.gs_velocity_max,
                },
                "source_metadata": item.get("metadata"),
                "training_data_qualitative_only": args.source == "aria",
                "run_config": run_config,
                "run_config_sha256": _config_hash(run_config),
                "use_feedback_checkpoint": use_feedback,
                "encode_seconds": encoded.encode_seconds,
                "elapsed_seconds": time.time() - started,
                **videos,
            }
            _atomic_json(manifest_path, payload)
            completed[key] = payload
            print(f"[demo] {key}: replay={videos['replay_frames']} frames, "
                  f"freeze={videos['freeze_spiral_frames']} frames, "
                  f"fps={videos['fps']:.3f}", flush=True)
        except Exception as error:  # noqa: BLE001 - resilient long batch run
            failure = {
                "dataset": item["dataset"],
                "scene": item["scene"],
                "error_type": type(error).__name__,
                "error": str(error),
                "traceback": traceback.format_exc(),
                "elapsed_seconds": time.time() - started,
            }
            failures[key] = failure
            _atomic_json(scene_dir / "failure.json", failure)
            print(f"[demo] FAILED {key}: {type(error).__name__}: {error}",
                  file=sys.stderr, flush=True)
            if not args.continue_on_error:
                raise
        finally:
            del batch, encoded
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
        _atomic_json(output / "summary.json", {
            "model": args.model_label or Path(args.head_ckpt).stem,
            "checkpoint_step": step,
            "source": args.source,
            "completed": completed,
            "failures": failures,
        })

    _atomic_json(output / "summary.json", {
        "model": args.model_label or Path(args.head_ckpt).stem,
        "checkpoint_step": step,
        "source": args.source,
        "completed": completed,
        "failures": failures,
    })
    if failures:
        raise RuntimeError(f"{len(failures)} demo scenes failed; see {output}")
    print(f"[demo] complete: {len(completed)} scenes under {output}", flush=True)


if __name__ == "__main__":
    main()
