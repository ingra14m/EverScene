"""ADT (Aria Digital Twin) loader for dynamic NVS (GT-pose mode).

Reads a preprocessed per-sequence layout
``<seq>/{frames/NNNNNN.png, poses.npy (N,4,4 c2w), intrinsics.npy (N,4 [fx,fy,cx,cy])}``
and yields input/target splits with GT camera-to-world poses, pixel intrinsics, and
per-frame timestamps (seconds from clip start). Depth comes from the model at runtime.
"""

import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import IterableDataset, get_worker_info


def _load_image(path: str) -> torch.Tensor:
    with Image.open(path) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
    return torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0


class ADTSequence:
    """One ADT sequence; samples input/target view splits for overfitting / training."""

    def __init__(self, seq_dir: str, image_shape: tuple[int, int] = (512, 512), fps: float = 10.0) -> None:
        self.seq_dir = seq_dir
        self.image_shape = tuple(image_shape)
        self.fps = fps
        self.frame_paths = sorted(
            os.path.join(seq_dir, "frames", f) for f in os.listdir(os.path.join(seq_dir, "frames"))
        )
        self.poses = torch.from_numpy(np.load(os.path.join(seq_dir, "poses.npy"))).float()  # (N,4,4) c2w
        intr = np.load(os.path.join(seq_dir, "intrinsics.npy")).astype(np.float32)  # (N,4) [fx,fy,cx,cy]
        if intr.ndim == 1:
            intr = np.broadcast_to(intr, (len(self.frame_paths), 4))
        self.intr_raw = torch.from_numpy(np.ascontiguousarray(intr)).float()
        self.num_frames = len(self.frame_paths)
        # Native resolution from the first frame (intrinsics are given in native pixels).
        with Image.open(self.frame_paths[0]) as im:
            self.native_w, self.native_h = im.size
        self.timestamps = torch.arange(self.num_frames, dtype=torch.float32) / fps

    def _intr_3x3(self, idx: torch.Tensor) -> torch.Tensor:
        out_h, out_w = self.image_shape
        sx, sy = out_w / self.native_w, out_h / self.native_h
        fx, fy, cx, cy = (self.intr_raw[idx, 0], self.intr_raw[idx, 1], self.intr_raw[idx, 2], self.intr_raw[idx, 3])
        K = torch.zeros(len(idx), 3, 3)
        K[:, 0, 0] = fx * sx; K[:, 1, 1] = fy * sy
        K[:, 0, 2] = cx * sx; K[:, 1, 2] = cy * sy; K[:, 2, 2] = 1.0
        return K

    def _images(self, idx: list[int]) -> torch.Tensor:
        imgs = torch.stack([_load_image(self.frame_paths[i]) for i in idx])  # (S,3,h,w)
        if imgs.shape[-2:] != self.image_shape:
            imgs = F.interpolate(imgs, size=self.image_shape, mode="bilinear", align_corners=False, antialias=True)
        return imgs

    def _pack(self, idx: list[int]) -> dict:
        idx_t = torch.tensor(idx)
        return {
            "image": self._images(idx),                 # (S,3,H,W)
            "extrinsics_c2w": self.poses[idx_t],         # (S,4,4)
            "intrinsics_px": self._intr_3x3(idx_t),      # (S,3,3)
            "timestamps": self.timestamps[idx_t],        # (S,)
            "index": idx_t,
        }

    def sample(self, num_input: int, num_target: int, rng: np.random.RandomState | None = None) -> dict:
        """Input = strided frames over a window; target = held-out frames inside the window."""
        rng = np.random if rng is None else rng
        n = self.num_frames
        window = min(n, max(num_input * 4, num_input + num_target + 2))
        start = int(rng.randint(0, max(1, n - window + 1)))
        pool = list(range(start, start + window))
        in_idx = [pool[round(i)] for i in np.linspace(0, len(pool) - 1, num_input)]
        remaining = [i for i in pool if i not in set(in_idx)]
        if len(remaining) >= num_target:
            # Stratified: one random pick per evenly-sized bin so targets span the whole
            # window every step (dense temporal coverage for the motion field), yet vary.
            bins = np.array_split(np.asarray(remaining), num_target)
            tgt_idx = sorted(int(rng.choice(b)) for b in bins if len(b))
        else:
            tgt_idx = in_idx[:num_target]
        return {"input": self._pack(in_idx), "target": self._pack(tgt_idx)}

    def full(self, stride: int = 1) -> dict:
        """All frames (for trajectory rendering / demo)."""
        return self._pack(list(range(0, self.num_frames, stride)))


class ADTDataset(IterableDataset):
    """Streams input/target view splits from a set of ADT sequences (dynamic, GT-pose).

    Yields the dynamic-4D sample contract: ``{"input": {...}, "target": {...}, "scene": str}`` where
    each part has ``image (S,3,H,W)``, ``extrinsics_c2w (S,4,4)``, ``intrinsics_px (S,3,3)``,
    ``timestamps (S,)``.
    """

    def __init__(
        self,
        root: str,                       # directory containing ADT sequence subdirs
        image_shape: tuple[int, int] = (256, 256),
        num_input: int = 8,
        num_target: int = 2,
        fps: float = 10.0,
        seed: int = 0,
        infinite: bool = True,
        samples_per_seq: int = 64,
        seqs: list[str] | None = None,
    ) -> None:
        super().__init__()
        names = seqs if seqs is not None else sorted(
            d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d, "frames"))
        )
        self.seq_dirs = [os.path.join(root, n) for n in names]
        if not self.seq_dirs:
            raise ValueError(f"ADTDataset: no sequences under {root}")
        self.image_shape = tuple(image_shape)
        self.num_input = num_input
        self.num_target = num_target
        self.fps = fps
        self.seed = seed
        self.infinite = infinite
        self.samples_per_seq = samples_per_seq
        self._cache: dict[str, ADTSequence] = {}

    def _seq(self, d: str) -> ADTSequence:
        if d not in self._cache:
            self._cache[d] = ADTSequence(d, image_shape=self.image_shape, fps=self.fps)
        return self._cache[d]

    def __iter__(self):
        from .dl3dv import _dist_rank_world, _shard_and_shuffle

        rank, _ = _dist_rank_world()
        epoch = 0
        while True:
            shard = _shard_and_shuffle(self.seq_dirs, self.seed, epoch)
            wid = get_worker_info().id if get_worker_info() else 0
            # Include DDP rank so ranks landing on the same ADT sequence draw DIFFERENT
            # windows/targets; with few sequences and many ranks, samples would otherwise repeat.
            rng = np.random.RandomState(self.seed + 1_000_000 * rank + 1000 * epoch + wid)
            for d in shard:
                seq = self._seq(d)
                for _ in range(self.samples_per_seq):
                    s = seq.sample(self.num_input, self.num_target, rng)
                    s["scene"] = f"adt_{os.path.basename(d)}"
                    yield s
            epoch += 1
            if not self.infinite:
                break
