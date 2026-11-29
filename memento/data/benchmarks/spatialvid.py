"""SpatialVID video/annotation adapter for dense novel-time evaluation.

The downloaded SpatialVID annotations contain sparse cameras (normally 5 Hz)
for a higher-frame-rate MP4. ``indexes.txt`` maps annotation rows to native
video frames. This adapter constructs cameras only inside the annotated time
range, using linear camera-centre/intrinsics interpolation and quaternion
SLERP, then applies the repository's even-input / odd-target protocol.

Camera conventions are deliberately explicit:

* ``poses.npy`` rows are ``[tx, ty, tz, qx, qy, qz, qw]`` OpenCV
  world-to-camera transforms. They are inverted to OpenCV camera-to-world.
* ``intrinsics.npy`` rows are normalized ``[fx, fy, cx, cy]`` and are scaled
  to the full-FOV output image grid after interpolation.
* ``input["index"]``, ``target["index"]``, and ``target_meta.native_index``
  are native video-frame indices, not positions in a compacted array.

The interpolated cameras are an evaluation convenience, not additional sensor
ground truth. No camera is extrapolated past the final annotated native frame.
"""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .benchmark_4dgt import BenchmarkClipBatch, BenchmarkClipSpec


SPATIALVID_DEFAULT_VIDEO_ROOT = "data/spatialvid/videos"
SPATIALVID_DEFAULT_ANNOTATION_ROOT = "data/spatialvid/annotations"
_REQUIRED_ANNOTATIONS = ("indexes.txt", "poses.npy", "intrinsics.npy")
_DECLARED_COUNT_RE = re.compile(r"^#\s*total\s+(\d+)\s+indexes\s*$", re.IGNORECASE)


@dataclass(frozen=True)
class SpatialVidClipMetadata:
    """Cheap, image-free inspection result for one SpatialVID clip."""

    clip_id: str
    video_path: str
    annotation_dir: str
    codec: str
    fps: float
    duration_seconds: float
    native_height: int
    native_width: int
    video_frame_count: int
    annotation_count: int
    first_annotated_frame: int
    last_annotated_frame: int
    usable_raw_frames: int
    output_height: int
    output_width: int
    annotation_native_indices: tuple[int, ...]

    @property
    def native_hw(self) -> tuple[int, int]:
        return self.native_height, self.native_width

    @property
    def output_hw(self) -> tuple[int, int]:
        return self.output_height, self.output_width

    @property
    def num_inputs(self) -> int:
        return self.usable_raw_frames // 2

    @property
    def num_targets(self) -> int:
        return self.usable_raw_frames // 2


def _clip_paths(clip_id: str, video_root: str, annotation_root: str) -> tuple[str, str]:
    if not clip_id or os.path.basename(clip_id) != clip_id:
        raise ValueError(f"clip_id must be one filename stem, got {clip_id!r}")
    return (
        os.path.join(video_root, f"{clip_id}.mp4"),
        os.path.join(annotation_root, clip_id),
    )


def spatialvid_ids(video_root: str = SPATIALVID_DEFAULT_VIDEO_ROOT,
                   annotation_root: str = SPATIALVID_DEFAULT_ANNOTATION_ROOT,
                   only: tuple[str, ...] = ()) -> list[str]:
    """Return sorted MP4 ids, failing on incomplete matching annotations."""

    if not os.path.isdir(video_root):
        raise FileNotFoundError(f"SpatialVID video root missing: {video_root}")
    if not os.path.isdir(annotation_root):
        raise FileNotFoundError(f"SpatialVID annotation root missing: {annotation_root}")
    ids = sorted(
        os.path.splitext(name)[0]
        for name in os.listdir(video_root)
        if name.lower().endswith(".mp4") and os.path.isfile(os.path.join(video_root, name))
    )
    if not ids:
        raise ValueError(f"no SpatialVID MP4 files under {video_root}")
    requested = set(only)
    unknown = requested - set(ids)
    if unknown:
        raise ValueError(f"requested SpatialVID ids are absent: {sorted(unknown)}")
    selected = [clip_id for clip_id in ids if not requested or clip_id in requested]
    for clip_id in selected:
        _, annotation_dir = _clip_paths(clip_id, video_root, annotation_root)
        missing = [name for name in _REQUIRED_ANNOTATIONS
                   if not os.path.isfile(os.path.join(annotation_dir, name))]
        if missing:
            raise FileNotFoundError(
                f"SpatialVID {clip_id} is missing annotation files: {missing}")
    return selected


def spatialvid_image_shape(native_hw: tuple[int, int], nominal_size: int = 504,
                           model_multiple: int = 16) -> tuple[int, int]:
    """Full-FOV model shape at the 4DGT benchmark evaluator's effective pixel budget.

    This is the same two-stage rule used by the HyperNeRF adapter: derive the
    56-multiple reference shape at a ``nominal_size**2`` budget, then find a
    model-multiple shape with the same area and native aspect ratio. A 720x1280
    SpatialVID video therefore maps to 352x640 without cropping.
    """

    if len(native_hw) != 2:
        raise ValueError(f"native_hw must be (height, width), got {native_hw}")
    native_h, native_w = (int(value) for value in native_hw)
    if native_h <= 0 or native_w <= 0 or nominal_size <= 0 or model_multiple <= 0:
        raise ValueError("image dimensions, nominal_size, and model_multiple must be positive")
    scale = math.sqrt(nominal_size ** 2 / (native_h * native_w))
    reference_h = max(56, int((native_h * scale) // 56 * 56 + 0.5))
    reference_w = max(56, int((native_w * scale) // 56 * 56 + 0.5))
    scale = math.sqrt(reference_h * reference_w / (native_h * native_w))
    model_h = max(model_multiple,
                  round(native_h * scale / model_multiple) * model_multiple)
    model_w = max(model_multiple,
                  round(native_w * scale / model_multiple) * model_multiple)
    return model_h, model_w


def read_spatialvid_indexes(path: str) -> tuple[np.ndarray, np.ndarray]:
    """Parse ``annotation_row native_video_frame`` pairs from indexes.txt."""

    rows: list[tuple[int, int]] = []
    declared_count: int | None = None
    with open(path, encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, 1):
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("#"):
                match = _DECLARED_COUNT_RE.match(line)
                if match:
                    declared_count = int(match.group(1))
                continue
            parts = line.split()
            if len(parts) != 2:
                raise ValueError(
                    f"{path}:{line_number}: expected two integer columns, got {line!r}")
            try:
                annotation_row, native_frame = (int(value) for value in parts)
            except ValueError as error:
                raise ValueError(
                    f"{path}:{line_number}: expected two integer columns, got {line!r}") \
                    from error
            rows.append((annotation_row, native_frame))
    if not rows:
        raise ValueError(f"{path}: no index rows")
    values = np.asarray(rows, dtype=np.int64)
    annotation_rows, native_frames = values[:, 0], values[:, 1]
    expected_rows = np.arange(len(rows), dtype=np.int64)
    if not np.array_equal(annotation_rows, expected_rows):
        raise ValueError(
            f"{path}: first column must be contiguous annotation rows 0..{len(rows) - 1}")
    if declared_count is not None and declared_count != len(rows):
        raise ValueError(
            f"{path}: header declares {declared_count} indexes but file has {len(rows)}")
    if native_frames[0] != 0:
        raise ValueError(
            f"{path}: first native frame must be 0 for interpolation from clip start, "
            f"got {native_frames[0]}")
    if np.any(np.diff(native_frames) <= 0):
        raise ValueError(f"{path}: native video-frame indices must be strictly increasing")
    return annotation_rows, native_frames


def _load_annotations(annotation_dir: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    _, native_frames = read_spatialvid_indexes(os.path.join(annotation_dir, "indexes.txt"))
    poses = np.load(os.path.join(annotation_dir, "poses.npy"), allow_pickle=False)
    intrinsics = np.load(os.path.join(annotation_dir, "intrinsics.npy"), allow_pickle=False)
    if poses.shape != (len(native_frames), 7):
        raise ValueError(
            f"{annotation_dir}/poses.npy: expected {(len(native_frames), 7)}, got {poses.shape}")
    if intrinsics.shape != (len(native_frames), 4):
        raise ValueError(
            f"{annotation_dir}/intrinsics.npy: expected {(len(native_frames), 4)}, "
            f"got {intrinsics.shape}")
    poses = np.asarray(poses, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    if not np.all(np.isfinite(poses)) or not np.all(np.isfinite(intrinsics)):
        raise ValueError(f"{annotation_dir}: poses/intrinsics contain NaN or infinity")
    quaternion_norms = np.linalg.norm(poses[:, 3:7], axis=1)
    if np.any(quaternion_norms < 1e-8):
        raise ValueError(f"{annotation_dir}: pose contains a zero quaternion")
    if np.any(intrinsics[:, :2] <= 0):
        raise ValueError(f"{annotation_dir}: normalized fx/fy must be positive")
    return native_frames, poses, intrinsics


def _fourcc_name(value: float) -> str:
    code = int(round(value))
    name = "".join(chr((code >> (8 * offset)) & 0xFF) for offset in range(4))
    return name.rstrip("\x00") or "unknown"


def _probe_video(path: str) -> tuple[str, float, int, int, int]:
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    capture = cv2.VideoCapture(path)
    try:
        if not capture.isOpened():
            raise ValueError(f"OpenCV failed to open video {path}")
        codec = _fourcc_name(capture.get(cv2.CAP_PROP_FOURCC))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        frame_count = int(round(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
        width = int(round(capture.get(cv2.CAP_PROP_FRAME_WIDTH)))
        height = int(round(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    finally:
        capture.release()
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError(f"{path}: invalid video FPS {fps}")
    if frame_count <= 0 or height <= 0 or width <= 0:
        raise ValueError(
            f"{path}: invalid video metadata frames={frame_count}, size={width}x{height}")
    return codec, fps, frame_count, height, width


def _usable_raw_frames(last_annotated_frame: int, video_frame_count: int,
                       max_raw_frames: int) -> int:
    if max_raw_frames < 0:
        raise ValueError(f"max_raw_frames must be non-negative, got {max_raw_frames}")
    annotated_extent = last_annotated_frame + 1
    if annotated_extent > video_frame_count:
        raise ValueError(
            f"last annotated frame {last_annotated_frame} is outside a "
            f"{video_frame_count}-frame video")
    count = annotated_extent
    if max_raw_frames:
        count = min(count, max_raw_frames)
    count -= count % 2
    if count < 2:
        raise ValueError(
            f"SpatialVID clip has only {count} usable frames after even-length capping")
    return count


def inspect_spatialvid_clip(
    clip_id: str,
    video_root: str = SPATIALVID_DEFAULT_VIDEO_ROOT,
    annotation_root: str = SPATIALVID_DEFAULT_ANNOTATION_ROOT,
    image_shape: tuple[int, int] | None = None,
    max_raw_frames: int = 0,
) -> SpatialVidClipMetadata:
    """Validate one clip and return frame-count/camera coverage metadata."""

    video_path, annotation_dir = _clip_paths(clip_id, video_root, annotation_root)
    missing = [name for name in _REQUIRED_ANNOTATIONS
               if not os.path.isfile(os.path.join(annotation_dir, name))]
    if missing:
        raise FileNotFoundError(f"SpatialVID {clip_id} is missing annotation files: {missing}")
    native_indices, _, _ = _load_annotations(annotation_dir)
    codec, fps, video_frame_count, native_h, native_w = _probe_video(video_path)
    usable = _usable_raw_frames(int(native_indices[-1]), video_frame_count, max_raw_frames)
    if image_shape is None:
        image_shape = spatialvid_image_shape((native_h, native_w))
    if len(image_shape) != 2 or any(int(value) <= 0 for value in image_shape):
        raise ValueError(f"image_shape must contain two positive integers, got {image_shape}")
    output_h, output_w = (int(value) for value in image_shape)
    return SpatialVidClipMetadata(
        clip_id=clip_id,
        video_path=os.path.abspath(video_path),
        annotation_dir=os.path.abspath(annotation_dir),
        codec=codec,
        fps=fps,
        duration_seconds=video_frame_count / fps,
        native_height=native_h,
        native_width=native_w,
        video_frame_count=video_frame_count,
        annotation_count=len(native_indices),
        first_annotated_frame=int(native_indices[0]),
        last_annotated_frame=int(native_indices[-1]),
        usable_raw_frames=usable,
        output_height=output_h,
        output_width=output_w,
        annotation_native_indices=tuple(int(value) for value in native_indices),
    )


def _normalize_quaternions(quaternions: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(quaternions, axis=-1, keepdims=True)
    if np.any(norms < 1e-8):
        raise ValueError("cannot normalize a zero quaternion")
    return quaternions / norms


def _quaternion_to_matrix(quaternions_xyzw: np.ndarray) -> np.ndarray:
    q = _normalize_quaternions(np.asarray(quaternions_xyzw, dtype=np.float64))
    x, y, z, w = np.moveaxis(q, -1, 0)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    matrix = np.empty(q.shape[:-1] + (3, 3), dtype=np.float64)
    matrix[..., 0, 0] = 1.0 - 2.0 * (yy + zz)
    matrix[..., 0, 1] = 2.0 * (xy - wz)
    matrix[..., 0, 2] = 2.0 * (xz + wy)
    matrix[..., 1, 0] = 2.0 * (xy + wz)
    matrix[..., 1, 1] = 1.0 - 2.0 * (xx + zz)
    matrix[..., 1, 2] = 2.0 * (yz - wx)
    matrix[..., 2, 0] = 2.0 * (xz - wy)
    matrix[..., 2, 1] = 2.0 * (yz + wx)
    matrix[..., 2, 2] = 1.0 - 2.0 * (xx + yy)
    return matrix


def _slerp(keys: np.ndarray, quaternions_xyzw: np.ndarray,
           query: np.ndarray) -> np.ndarray:
    """Shortest-arc piecewise quaternion SLERP without a SciPy dependency."""

    keys = np.asarray(keys, dtype=np.float64)
    quaternions = _normalize_quaternions(
        np.asarray(quaternions_xyzw, dtype=np.float64)).copy()
    query = np.asarray(query, dtype=np.float64)
    if query.size and (query.min() < keys[0] or query.max() > keys[-1]):
        raise ValueError("SLERP query would extrapolate outside annotation coverage")
    if len(keys) == 1:
        return np.broadcast_to(quaternions[0], query.shape + (4,)).copy()
    # q and -q describe the same rotation. Make adjacent keys share a hemisphere
    # so every interval follows the shortest rotation arc.
    for index in range(1, len(quaternions)):
        if np.dot(quaternions[index - 1], quaternions[index]) < 0:
            quaternions[index] *= -1.0
    right = np.searchsorted(keys, query, side="right")
    right = np.clip(right, 1, len(keys) - 1)
    left = right - 1
    alpha = ((query - keys[left]) / (keys[right] - keys[left]))[:, None]
    q0, q1 = quaternions[left], quaternions[right]
    dot = np.clip(np.sum(q0 * q1, axis=1, keepdims=True), -1.0, 1.0)
    near = np.abs(dot[:, 0]) > 0.9995
    output = np.empty_like(q0)
    if np.any(near):
        output[near] = _normalize_quaternions(
            (1.0 - alpha[near]) * q0[near] + alpha[near] * q1[near])
    if np.any(~near):
        theta = np.arccos(dot[~near])
        sin_theta = np.sin(theta)
        output[~near] = (
            np.sin((1.0 - alpha[~near]) * theta) / sin_theta * q0[~near]
            + np.sin(alpha[~near] * theta) / sin_theta * q1[~near]
        )
    return _normalize_quaternions(output)


def _densify_cameras(native_indices: np.ndarray, poses_w2c: np.ndarray,
                     intrinsics_normalized: np.ndarray,
                     frame_count: int) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate c2w and normalized intrinsics for frames ``0..frame_count-1``."""

    if frame_count <= 0 or frame_count - 1 > int(native_indices[-1]):
        raise ValueError(
            f"frame_count={frame_count} exceeds annotation range 0..{native_indices[-1]}")
    query = np.arange(frame_count, dtype=np.float64)
    translations_w2c = poses_w2c[:, :3]
    quaternions_w2c = _normalize_quaternions(poses_w2c[:, 3:7])
    rotations_w2c = _quaternion_to_matrix(quaternions_w2c)
    camera_centres = -np.einsum(
        "nij,nj->ni", np.swapaxes(rotations_w2c, 1, 2), translations_w2c)
    dense_centres = np.stack([
        np.interp(query, native_indices, camera_centres[:, axis]) for axis in range(3)
    ], axis=1)
    # R_c2w = R_w2c^T, represented by the conjugate unit quaternion.
    quaternions_c2w = quaternions_w2c.copy()
    quaternions_c2w[:, :3] *= -1.0
    dense_rotations_c2w = _quaternion_to_matrix(
        _slerp(native_indices, quaternions_c2w, query))
    c2w = np.broadcast_to(np.eye(4, dtype=np.float64), (frame_count, 4, 4)).copy()
    c2w[:, :3, :3] = dense_rotations_c2w
    c2w[:, :3, 3] = dense_centres
    dense_intrinsics = np.stack([
        np.interp(query, native_indices, intrinsics_normalized[:, axis])
        for axis in range(4)
    ], axis=1)
    return c2w, dense_intrinsics


def _decode_resized_frames(path: str, frame_count: int, native_hw: tuple[int, int],
                           output_hw: tuple[int, int], chunk_size: int = 32) -> torch.Tensor:
    """Sequentially decode native frames and apply the benchmark's float resize path."""

    capture = cv2.VideoCapture(path)
    if not capture.isOpened():
        raise ValueError(f"OpenCV failed to open video {path}")
    native_h, native_w = native_hw
    output_h, output_w = output_hw
    # Preallocation matters for the long clips: 892 float frames at 352x640 are
    # about 2.3 GiB. Keeping a list of chunks and torch.cat'ing it would briefly
    # require a second full-sized allocation.
    output = torch.empty((frame_count, 3, output_h, output_w), dtype=torch.float32)
    output_offset = 0
    chunk: list[np.ndarray] = []

    def flush() -> None:
        nonlocal output_offset
        if not chunk:
            return
        array = np.stack(chunk)
        images = torch.from_numpy(array).permute(0, 3, 1, 2).float() / 255.0
        if (native_h, native_w) != (output_h, output_w):
            # Match Aria4DGTSequence(source_resize_mode="torch_bilinear"):
            # normalize first, map to [-1,1], then resize without a crop.
            images = F.interpolate(
                images * 2.0 - 1.0,
                size=(output_h, output_w),
                mode="bilinear",
                align_corners=False,
            )
            images = images * 0.5 + 0.5
        output[output_offset:output_offset + len(images)].copy_(images)
        output_offset += len(images)
        chunk.clear()

    try:
        for native_index in range(frame_count):
            ok, bgr = capture.read()
            if not ok or bgr is None:
                raise ValueError(
                    f"{path}: decode stopped at native frame {native_index}, "
                    f"wanted {frame_count} frames")
            if bgr.shape[:2] != (native_h, native_w):
                raise ValueError(
                    f"{path}: frame {native_index} is {bgr.shape[1]}x{bgr.shape[0]}, "
                    f"video metadata says {native_w}x{native_h}")
            chunk.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            if len(chunk) == chunk_size:
                flush()
        flush()
    finally:
        capture.release()
    if output_offset != frame_count:
        raise AssertionError(f"decoded {output_offset} frames, expected {frame_count}")
    return output


def _validate_batch(batch: BenchmarkClipBatch, raw_frames: int,
                    image_shape: tuple[int, int]) -> None:
    expected = raw_frames // 2
    height, width = image_shape
    for name, packed, parity in (("input", batch.input, 0), ("target", batch.target, 1)):
        required = {"image", "extrinsics_c2w", "intrinsics_px", "timestamps", "index"}
        if set(packed) != required:
            raise AssertionError(f"{name} keys differ: {sorted(packed)}")
        if packed["image"].shape != (expected, 3, height, width):
            raise AssertionError(f"{name} image shape is {tuple(packed['image'].shape)}")
        if packed["extrinsics_c2w"].shape != (expected, 4, 4):
            raise AssertionError(f"{name} c2w shape is {tuple(packed['extrinsics_c2w'].shape)}")
        if packed["intrinsics_px"].shape != (expected, 3, 3):
            raise AssertionError(f"{name} K shape is {tuple(packed['intrinsics_px'].shape)}")
        if packed["timestamps"].shape != (expected,) or packed["index"].shape != (expected,):
            raise AssertionError(f"{name} timestamps/index length differs")
        expected_indices = torch.arange(parity, raw_frames, 2, dtype=torch.long)
        if not torch.equal(packed["index"], expected_indices):
            raise AssertionError(f"{name} does not preserve native {parity}::2 indices")
        if not torch.isfinite(packed["extrinsics_c2w"]).all() \
                or not torch.isfinite(packed["intrinsics_px"]).all():
            raise AssertionError(f"{name} cameras contain NaN or infinity")
        if torch.any(packed["intrinsics_px"][:, (0, 1), (0, 1)] <= 0):
            raise AssertionError(f"{name} intrinsics have non-positive focal length")
    if len(batch.target_meta) != expected:
        raise AssertionError("target metadata length differs from target tensors")
    meta_indices = [int(item["native_index"]) for item in batch.target_meta]
    if meta_indices != list(range(1, raw_frames, 2)):
        raise AssertionError("target metadata does not preserve native odd indices")


def load_spatialvid_clip(
    clip_id: str,
    video_root: str = SPATIALVID_DEFAULT_VIDEO_ROOT,
    annotation_root: str = SPATIALVID_DEFAULT_ANNOTATION_ROOT,
    image_shape: tuple[int, int] | None = None,
    max_raw_frames: int = 0,
    decode_chunk_size: int = 32,
) -> BenchmarkClipBatch:
    """Load a dense even-input / odd-target SpatialVID ``BenchmarkClipBatch``.

    ``max_raw_frames=0`` uses the complete even-length prefix ending no later
    than the final annotated frame. Positive values cap that consecutive prefix
    before the even/odd split. Use :func:`inspect_spatialvid_clip` to obtain FPS,
    source dimensions, and the exact usable input/target count without decoding.
    """

    if decode_chunk_size <= 0:
        raise ValueError(f"decode_chunk_size must be positive, got {decode_chunk_size}")
    metadata = inspect_spatialvid_clip(
        clip_id,
        video_root=video_root,
        annotation_root=annotation_root,
        image_shape=image_shape,
        max_raw_frames=max_raw_frames,
    )
    native_indices, poses_w2c, intrinsics_normalized = _load_annotations(
        metadata.annotation_dir)
    c2w, intrinsics = _densify_cameras(
        native_indices, poses_w2c, intrinsics_normalized, metadata.usable_raw_frames)
    images = _decode_resized_frames(
        metadata.video_path,
        metadata.usable_raw_frames,
        metadata.native_hw,
        metadata.output_hw,
        chunk_size=decode_chunk_size,
    )
    height, width = metadata.output_hw
    k = np.zeros((metadata.usable_raw_frames, 3, 3), dtype=np.float64)
    k[:, 0, 0] = intrinsics[:, 0] * width
    k[:, 1, 1] = intrinsics[:, 1] * height
    k[:, 0, 2] = intrinsics[:, 2] * width
    k[:, 1, 2] = intrinsics[:, 3] * height
    k[:, 2, 2] = 1.0
    c2w_t = torch.from_numpy(c2w).float()
    k_t = torch.from_numpy(k).float()
    native_index = torch.arange(metadata.usable_raw_frames, dtype=torch.long)
    timestamps = native_index.float() / metadata.fps
    odd = native_index[1::2]

    def pack(parity: int) -> dict[str, torch.Tensor]:
        # Strided views keep input and target backed by the one decoded tensor;
        # advanced indexing would add another full video-sized CPU allocation.
        return {
            "image": images[parity::2],
            "extrinsics_c2w": c2w_t[parity::2],
            "intrinsics_px": k_t[parity::2],
            "timestamps": timestamps[parity::2],
            "index": native_index[parity::2],
        }

    annotated = set(metadata.annotation_native_indices)
    target_meta = [
        {
            "dataset": "spatialvid",
            "clip": clip_id,
            "sequence": clip_id,
            "view": ".",
            "native_index": int(index),
            "image_name": f"frame_{int(index):06d}.png",
            "kind": "time",
            "group": "time",
            "window": metadata.usable_raw_frames,
            "camera_interpolated": int(index) not in annotated,
            "source_fps": metadata.fps,
        }
        for index in odd
    ]
    spec = BenchmarkClipSpec(
        "spatialvid",
        clip_id,
        clip_id,
        0,
        metadata.usable_raw_frames,
        (".",),
        len(target_meta),
    )
    batch = BenchmarkClipBatch(spec, pack(0), pack(1), target_meta, None, 0)
    _validate_batch(batch, metadata.usable_raw_frames, metadata.output_hw)
    return batch
