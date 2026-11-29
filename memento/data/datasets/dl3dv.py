import json
import os
import random

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import IterableDataset, get_worker_info

from ..transforms import resize_cover_center_crop
from ..view_sampler import sample_context_indices


def _dist_rank_world() -> tuple[int, int]:
    import torch.distributed as dist

    if dist.is_available() and dist.is_initialized():
        return dist.get_rank(), dist.get_world_size()
    return 0, 1


def _shard_and_shuffle(items: list, seed: int, epoch: int) -> list:
    """Deterministically shuffle then shard a list across all DDP ranks x dataloader workers."""
    rank, world = _dist_rank_world()
    worker = get_worker_info()
    wid = worker.id if worker is not None else 0
    nworkers = worker.num_workers if worker is not None else 1
    items = list(items)
    random.Random(seed + epoch).shuffle(items)
    gid = rank * nworkers + wid
    gcount = world * nworkers
    sl = items[gid::gcount]
    # Never hand back an empty shard: an empty IterableDataset.__iter__ would spin in a
    # tight non-yielding epoch loop and silently hang the DataLoader / all GPUs.
    if len(sl) == 0 and len(items) > 0:
        sl = [items[gid % len(items)]]
    return sl


def _load_image(path: str) -> torch.Tensor:
    with Image.open(path) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
    return torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0


def build_dl3dv_index(root: str, out_file: str | None = None, subsets: list[str] | None = None) -> list[str]:
    """Scan a raw DL3DV root for scene directories containing ``transforms.json``.

    Layout: ``{root}/{1K,2K,...}/{scene_hash}/transforms.json``. Returns scene paths
    RELATIVE to ``root`` (e.g. ``"1K/<hash>"``) so the index stays valid when the
    dataset is mounted at a different path. Optionally caches to ``out_file``.
    """
    root = str(root)
    sub_dirs = subsets if subsets is not None else sorted(os.listdir(root))
    scenes: list[str] = []
    for sub in sub_dirs:
        subdir = os.path.join(root, sub)
        if not os.path.isdir(subdir):
            continue
        for name in sorted(os.listdir(subdir)):
            scene_dir = os.path.join(subdir, name)
            if os.path.isfile(os.path.join(scene_dir, "transforms.json")):
                scenes.append(os.path.join(sub, name))  # relative to root
    if out_file is not None:
        with open(out_file, "w") as f:
            json.dump(scenes, f)
    return scenes


_BLENDER2OPENCV = np.array(
    [[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]], dtype=np.float32
)


def sample_input_target_indices(
    num_frames: int, num_input: int, num_target: int, rng: np.random.RandomState
) -> tuple[list[int], list[int]]:
    """Strided input frames over a random window + held-out target frames inside it."""
    window = min(num_frames, max(num_input * 4, num_input + num_target + 2))
    start = int(rng.randint(0, max(1, num_frames - window + 1)))
    pool = list(range(start, start + window))
    in_idx = [pool[round(i)] for i in np.linspace(0, len(pool) - 1, num_input)]
    remaining = [i for i in pool if i not in set(in_idx)]
    if len(remaining) >= num_target:
        # Stratified: one random pick per evenly-sized bin so targets span the whole window
        # every step (dense temporal coverage for the motion field), yet vary across steps.
        bins = np.array_split(np.asarray(remaining), num_target)
        tgt_idx = sorted(int(rng.choice(b)) for b in bins if len(b))
    else:
        tgt_idx = in_idx[:num_target]
    return in_idx, tgt_idx


class DL3DV4DDataset(IterableDataset):
    """DL3DV in GT-pose mode: yields input/target splits with OpenCV camera-to-world
    poses, pixel intrinsics and nominal timestamps (static scene -> motion collapses to 0,
    so DL3DV trains static appearance/geometry while ADT supplies the motion signal)."""

    def __init__(
        self,
        root: str,
        image_shape: tuple[int, int] = (256, 256),
        num_input: int = 8,
        num_target: int = 2,
        fps: float = 10.0,
        scenes: list[str] | None = None,
        index_file: str | None = None,
        subsets: list[str] | None = None,
        seed: int = 0,
        infinite: bool = True,
        image_subdir: str = "images_4",
    ) -> None:
        super().__init__()
        self.root = str(root)
        if scenes is not None:
            self.scenes = list(scenes)
        elif index_file is not None and os.path.isfile(index_file):
            with open(index_file) as f:
                self.scenes = json.load(f)
        else:
            self.scenes = build_dl3dv_index(root, out_file=index_file, subsets=subsets)
        self.image_shape = tuple(image_shape)
        self.num_input = num_input
        self.num_target = num_target
        self.fps = fps
        self.seed = seed
        self.infinite = infinite
        self.image_subdir = image_subdir

    def _make_sample(self, scene: str, rng: np.random.RandomState) -> dict | None:
        scene_dir = scene if os.path.isabs(scene) else os.path.join(self.root, scene)
        with open(os.path.join(scene_dir, "transforms.json")) as f:
            meta = json.load(f)
        frames = meta["frames"]
        if len(frames) < self.num_input + 1:
            return None
        w_full, h_full = float(meta["w"]), float(meta["h"])
        fx, fy, cx, cy = float(meta["fl_x"]), float(meta["fl_y"]), float(meta["cx"]), float(meta["cy"])
        out_h, out_w = self.image_shape
        sx, sy = out_w / w_full, out_h / h_full
        K = torch.tensor([[fx * sx, 0, cx * sx], [0, fy * sy, cy * sy], [0, 0, 1.0]], dtype=torch.float32)

        in_idx, tgt_idx = sample_input_target_indices(len(frames), self.num_input, self.num_target, rng)

        def pack(idx: list[int]) -> dict:
            imgs, poses = [], []
            for i in idx:
                base = os.path.basename(frames[i]["file_path"])
                imgs.append(_load_image(os.path.join(scene_dir, self.image_subdir, base)))
                c2w = np.asarray(frames[i]["transform_matrix"], dtype=np.float32) @ _BLENDER2OPENCV
                poses.append(torch.from_numpy(c2w))
            images = torch.stack(imgs)
            if images.shape[-2:] != self.image_shape:
                images = F.interpolate(images, size=self.image_shape, mode="bilinear", align_corners=False, antialias=True)
            return {
                "image": images,
                "extrinsics_c2w": torch.stack(poses),
                "intrinsics_px": K[None].expand(len(idx), 3, 3).contiguous(),
                "timestamps": torch.tensor([i / self.fps for i in idx], dtype=torch.float32),
            }

        return {"input": pack(in_idx), "target": pack(tgt_idx), "scene": f"dl3dv_{os.path.basename(scene_dir.rstrip('/'))}"}

    def __iter__(self):
        epoch = 0
        while True:
            shard = _shard_and_shuffle(self.scenes, self.seed, epoch)
            rng = np.random.RandomState(self.seed + 1_000_000 * _dist_rank_world()[0] + 1000 * epoch + (get_worker_info().id if get_worker_info() else 0))
            for scene in shard:
                try:
                    sample = self._make_sample(scene, rng)
                except Exception:
                    sample = None
                if sample is not None:
                    yield sample
            epoch += 1
            if not self.infinite:
                break


class DL3DVDataset(IterableDataset):
    """Streams self-reconstruction samples from raw DL3DV scenes (transforms.json + images_4).

    Yields ``{"image": (S, 3, H, W) in [0,1], "scene": str}``. Only RGB is needed:
    poses/intrinsics are predicted by the model and the NVS objective is
    self-reconstruction of the input context views.
    """

    def __init__(
        self,
        root: str,
        image_shape: tuple[int, int] = (224, 448),
        num_context: int = 4,
        min_stride: int = 1,
        max_stride: int = 12,
        scenes: list[str] | None = None,
        index_file: str | None = None,
        subsets: list[str] | None = None,
        seed: int = 0,
        infinite: bool = True,
        image_subdir: str = "images_4",
    ) -> None:
        super().__init__()
        self.root = str(root)
        if scenes is not None:
            self.scenes = list(scenes)
        elif index_file is not None and os.path.isfile(index_file):
            with open(index_file) as f:
                self.scenes = json.load(f)
        else:
            self.scenes = build_dl3dv_index(root, out_file=index_file, subsets=subsets)
        if len(self.scenes) == 0:
            raise ValueError(f"DL3DVDataset: no scenes found under {root}")
        self.image_shape = tuple(image_shape)
        self.num_context = num_context
        self.min_stride = min_stride
        self.max_stride = max_stride
        self.seed = seed
        self.infinite = infinite
        self.image_subdir = image_subdir

    def _frame_paths(self, scene_dir: str) -> list[str]:
        scene_dir = scene_dir if os.path.isabs(scene_dir) else os.path.join(self.root, scene_dir)
        with open(os.path.join(scene_dir, "transforms.json")) as f:
            meta = json.load(f)
        paths = []
        for frame in meta["frames"]:
            base = os.path.basename(frame["file_path"])
            paths.append(os.path.join(scene_dir, self.image_subdir, base))
        return paths

    def _make_sample(self, scene_dir: str, rng: np.random.RandomState) -> dict | None:
        frame_paths = self._frame_paths(scene_dir)
        if len(frame_paths) < 2:
            return None
        idx = sample_context_indices(
            len(frame_paths), self.num_context, self.min_stride, self.max_stride, rng=rng
        )
        images = torch.stack([_load_image(frame_paths[i]) for i in idx])  # (S, 3, h, w)
        images = resize_cover_center_crop(images, self.image_shape)
        return {"image": images, "scene": os.path.basename(scene_dir.rstrip("/"))}

    def __iter__(self):
        epoch = 0
        while True:
            shard = _shard_and_shuffle(self.scenes, self.seed, epoch)
            rng = np.random.RandomState(self.seed + 1_000_000 * _dist_rank_world()[0] + 1000 * epoch + (get_worker_info().id if get_worker_info() else 0))
            for scene_dir in shard:
                try:
                    sample = self._make_sample(scene_dir, rng)
                except Exception:
                    sample = None
                if sample is not None:
                    yield sample
            epoch += 1
            if not self.infinite:
                break
