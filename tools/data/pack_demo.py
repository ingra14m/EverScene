"""Package 64 posed TUM freiburg1_desk frames for the EverScene demo.

Run from the repository root after extracting the public TUM sequence::

    python tools/data/pack_demo.py --sequence_dir /path/to/rgbd_dataset_freiburg1_desk
"""

from __future__ import annotations

import argparse
import json
import tempfile
import zipfile
from decimal import Decimal
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image


DATASET_URL = (
    "https://webshare.cvg.cit.tum.de/g/rgbd/dataset/freiburg1/"
    "rgbd_dataset_freiburg1_desk.tgz"
)
FRAME_COUNT = 64
IMAGE_SIZE = 256


def interpolate_poses(poses: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Interpolate camera-to-world translations and shortest-arc quaternions."""
    right = np.searchsorted(poses[:, 0], times, side="right")
    right = np.clip(right, 1, len(poses) - 1)
    left = right - 1
    fraction = (times - poses[left, 0]) / (poses[right, 0] - poses[left, 0])
    alpha = fraction[:, None]
    translation = (1 - alpha) * poses[left, 1:4] + alpha * poses[right, 1:4]

    quaternions = poses[:, 4:8]
    quaternions = quaternions / np.linalg.norm(quaternions, axis=1, keepdims=True)
    q0, q1 = quaternions[left].copy(), quaternions[right].copy()
    dot = np.sum(q0 * q1, axis=1)
    q1[dot < 0] *= -1
    dot = np.clip(np.abs(dot), 0, 1)
    theta = np.arccos(dot)
    quaternion = (1 - alpha) * q0 + alpha * q1
    curved = dot < 0.9995
    if np.any(curved):
        angle = theta[curved, None]
        blend = alpha[curved]
        quaternion[curved] = (
            np.sin((1 - blend) * angle) * q0[curved]
            + np.sin(blend * angle) * q1[curved]
        ) / np.sin(angle)
    quaternion /= np.linalg.norm(quaternion, axis=1, keepdims=True)

    x, y, z, w = quaternion.T
    matrices = np.repeat(np.eye(4)[None], len(times), axis=0)
    matrices[:, :3, :3] = np.stack(
        [
            1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
            2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
            2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
        ],
        axis=1,
    ).reshape(-1, 3, 3)
    matrices[:, :3, 3] = translation
    return matrices


def read_sequence(sequence_dir: Path) -> tuple[list[tuple[str, Path]], np.ndarray]:
    """Select RGB frames whose capture times lie within the ground-truth range."""
    poses = np.loadtxt(sequence_dir / "groundtruth.txt", ndmin=2)
    if poses.shape[0] < 2 or poses.shape[1] != 8 or not np.isfinite(poses).all():
        raise ValueError("groundtruth.txt must contain finite timestamp, XYZ and XYZW rows")
    if np.any(np.diff(poses[:, 0]) <= 0):
        raise ValueError("Ground-truth timestamps must be strictly increasing")
    if np.any(np.linalg.norm(poses[:, 4:8], axis=1) < 1e-8):
        raise ValueError("Ground-truth quaternions must be nonzero")

    images = []
    for line in (sequence_dir / "rgb.txt").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        timestamp, relative_path = line.split(maxsplit=1)
        time = float(timestamp)
        if poses[0, 0] <= time <= poses[-1, 0]:
            image_path = (sequence_dir / relative_path).resolve()
            if not image_path.is_relative_to(sequence_dir):
                raise ValueError("RGB image paths must remain inside the sequence directory")
            if not image_path.is_file():
                raise FileNotFoundError(image_path)
            images.append((timestamp, image_path))
    images.sort(key=lambda entry: Decimal(entry[0]))
    if len(images) < FRAME_COUNT:
        raise ValueError(f"Need at least {FRAME_COUNT} RGB frames with ground-truth poses")
    images = images[:FRAME_COUNT]
    times = np.array([float(timestamp) for timestamp, _ in images])
    if np.any(np.diff(times) <= 0):
        raise ValueError("RGB timestamps must be strictly increasing")
    return images, interpolate_poses(poses, times)


def pack_demo(sequence_dir: Path, output: Path) -> None:
    """Create a portable archive without retaining source filesystem paths."""
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}; choose another --output")
    images, poses = read_sequence(sequence_dir)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="everscene-demo-") as temporary_dir:
        temporary = Path(temporary_dir)
        video = temporary / "videos.mp4"
        writer = imageio_ffmpeg.write_frames(
            str(video),
            (IMAGE_SIZE, IMAGE_SIZE),
            fps=30,
            codec="libx264",
            output_params=["-crf", "18"],
            macro_block_size=1,
        )
        writer.send(None)
        frames = []
        try:
            for index, ((timestamp, image_path), pose) in enumerate(zip(images, poses)):
                with Image.open(image_path) as image:
                    if image.size != (640, 480):
                        raise ValueError("Expected original 640 x 480 Freiburg1 RGB images")
                    # Freiburg1 RGB calibration, adjusted for the central square crop.
                    left, top, side = 80, 0, 480
                    image = image.convert("RGB").crop((left, top, left + side, top + side))
                    image = image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.LANCZOS)
                    writer.send(np.asarray(image))
                scale = IMAGE_SIZE / side
                frames.append(
                    {
                        "fx": 517.3 * scale,
                        "fy": 516.5 * scale,
                        "cx": (318.6 - left) * scale,
                        "cy": (255.3 - top) * scale,
                        "w": IMAGE_SIZE,
                        "h": IMAGE_SIZE,
                        "image_path": f"{index:06d}.png",
                        "timestamp": int(Decimal(timestamp) * 1_000_000_000),
                        "transform_matrix": pose.tolist(),
                    }
                )
        finally:
            writer.close()
        if not video.is_file() or video.stat().st_size == 0:
            raise RuntimeError("FFmpeg did not produce the demo video")

        source = {
            "dataset": "TUM RGB-D freiburg1_desk",
            "url": DATASET_URL,
            "dataset_homepage": "https://cvg.cit.tum.de/data/datasets/rgbd-dataset",
            "attribution": (
                "J. Sturm, N. Engelhard, F. Endres, W. Burgard and D. Cremers. "
                "A Benchmark for the Evaluation of RGB-D SLAM Systems. IROS 2012."
            ),
            "license": "CC-BY-4.0",
            "license_url": "https://creativecommons.org/licenses/by/4.0/",
            "frames": FRAME_COUNT,
            "timestamps": [images[0][0], images[-1][0]],
            "processing": (
                "First 64 RGB frames inside the ground-truth pose range; central square "
                "crop resized to 256 x 256; Freiburg1 RGB intrinsics adjusted to the crop; "
                "translation interpolation and quaternion SLERP; original timestamps; "
                "H.264 video at 30 fps; no depth or flow priors."
            ),
        }
        (temporary / "transforms.json").write_text(
            json.dumps({"frames": frames}, indent=2) + "\n", encoding="utf-8"
        )
        (temporary / "SOURCE.json").write_text(
            json.dumps(source, indent=2) + "\n", encoding="utf-8"
        )
        # Exclusive creation also protects against a competing invocation.
        with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED) as archive:
            for filename in ("videos.mp4", "transforms.json", "SOURCE.json"):
                archive.write(temporary / filename, f"demo/tum_desk/{filename}")
    print(f"Packed {FRAME_COUNT} frames into {output} ({output.stat().st_size:,} bytes)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sequence_dir", type=Path, required=True,
        help="Extracted TUM RGB-D freiburg1_desk directory containing rgb.txt and groundtruth.txt",
    )
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/release/everscene_demo.zip"),
        help="Destination ZIP; an existing file is never overwritten",
    )
    args = parser.parse_args()
    try:
        pack_demo(args.sequence_dir.expanduser().resolve(), args.output.expanduser())
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
