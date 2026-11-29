import glob
import os
import random
from io import BytesIO

import numpy as np
import torch
from PIL import Image
from torch.utils.data import IterableDataset, get_worker_info

from .dl3dv import _shard_and_shuffle
from ..transforms import resize_cover_center_crop
from ..view_sampler import sample_context_indices


def _decode_jpeg(byte_tensor: torch.Tensor) -> torch.Tensor:
    with Image.open(BytesIO(byte_tensor.numpy().tobytes())) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
    return torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0


class Re10kAcidDataset(IterableDataset):
    """Streams self-reconstruction samples from pixelSplat-format ``.torch`` chunks
    (RealEstate10K / ACID). Each chunk holds ~13 scenes; a chunk is loaded once and
    all its scenes are served before moving on, amortizing the ~100 MB read.

    Yields ``{"image": (S, 3, H, W) in [0,1], "scene": str}``.
    """

    def __init__(
        self,
        root: str,
        stage: str = "train",
        image_shape: tuple[int, int] = (224, 448),
        num_context: int = 4,
        min_stride: int = 1,
        max_stride: int = 30,
        seed: int = 0,
        infinite: bool = True,
        name: str = "re10k",
    ) -> None:
        super().__init__()
        self.chunks = sorted(glob.glob(os.path.join(root, stage, "*.torch")))
        if len(self.chunks) == 0:
            raise ValueError(f"Re10kAcidDataset: no .torch chunks under {os.path.join(root, stage)}")
        self.image_shape = tuple(image_shape)
        self.num_context = num_context
        self.min_stride = min_stride
        self.max_stride = max_stride
        self.seed = seed
        self.infinite = infinite
        self.name = name

    def _make_sample(self, scene: dict, rng: np.random.RandomState) -> dict | None:
        images_bytes = scene["images"]
        num_frames = len(images_bytes)
        if num_frames < 2:
            return None
        idx = sample_context_indices(
            num_frames, self.num_context, self.min_stride, self.max_stride, rng=rng
        )
        images = torch.stack([_decode_jpeg(images_bytes[i]) for i in idx])  # (S, 3, h, w)
        images = resize_cover_center_crop(images, self.image_shape)
        return {"image": images, "scene": f"{self.name}_{scene.get('key', '?')}"}

    def __iter__(self):
        epoch = 0
        while True:
            shard = _shard_and_shuffle(self.chunks, self.seed, epoch)
            wid = get_worker_info().id if get_worker_info() else 0
            rng = np.random.RandomState(self.seed + 1000 * epoch + wid)
            for chunk_path in shard:
                try:
                    scenes = torch.load(chunk_path, map_location="cpu", weights_only=False)
                except Exception:
                    continue
                order = list(range(len(scenes)))
                rng.shuffle(order)
                for si in order:
                    try:
                        sample = self._make_sample(scenes[si], rng)
                    except Exception:
                        sample = None
                    if sample is not None:
                        yield sample
            epoch += 1
            if not self.infinite:
                break
