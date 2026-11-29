import numpy as np


def sample_context_indices(
    num_frames: int,
    num_context: int,
    min_stride: int = 1,
    max_stride: int | None = None,
    rng: np.random.RandomState | None = None,
) -> list[int]:
    """Sample ``num_context`` evenly-strided, overlapping context frame indices.

    A random stride and start position produce a contiguous bracket of views that
    overlap enough to be reconstructable from one another (the signal the
    self-reconstruction NVS objective relies on).
    """
    rng = np.random if rng is None else rng
    if num_context <= 1:
        return [int(rng.randint(0, max(1, num_frames)))]
    if num_frames <= num_context:
        idx = list(range(num_frames))
        while len(idx) < num_context:  # pad by repeating the last frame
            idx.append(num_frames - 1)
        return idx[:num_context]

    max_possible = (num_frames - 1) // (num_context - 1)
    hi = max_possible if max_stride is None else min(max_stride, max_possible)
    # Clamp the low bound too: if min_stride exceeds what the frame budget allows, the
    # span would exceed num_frames-1 and randint(0, <=0) would raise.
    lo = min(min_stride, max_possible)
    hi = max(lo, hi)
    stride = int(rng.randint(lo, hi + 1))
    span = stride * (num_context - 1)
    start = int(rng.randint(0, num_frames - span))
    return [start + i * stride for i in range(num_context)]
