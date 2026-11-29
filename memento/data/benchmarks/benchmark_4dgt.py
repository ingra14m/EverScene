"""Fixed 128-frame TUM and DyCheck clips of the novel-time protocol.

The windows below are this project's fixed clips on the TUM and DyCheck sequences that
4DGT evaluates, plus the two-camera DyCheck capture ``wheel``. The protocol takes one
native 128-frame window, uses camera-0 frames ``0, 2, ..., 126`` as input, and evaluates
camera-0 odd frames. DyCheck also evaluates every frame from its held-out cameras inside
the camera-0 time interval, using the public covisibility masks.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass

import numpy as np
import torch

from ..datasets.aria4dgt import Aria4DGTSequence


@dataclass(frozen=True)
class BenchmarkClipSpec:
    dataset: str
    label: str
    sequence: str
    start: int
    stop: int | None
    views: tuple[str, ...]
    expected_targets: int


BENCHMARK_CLIPS: tuple[BenchmarkClipSpec, ...] = (
    BenchmarkClipSpec("tum", "desk", "rgbd_dataset_freiburg2_desk_with_person",
                  -256, -128, (".",), 64),
    BenchmarkClipSpec("tum", "talk", "rgbd_dataset_freiburg3_sitting_halfsphere",
                  0, 128, (".",), 64),
    BenchmarkClipSpec("tum", "rotate", "rgbd_dataset_freiburg3_walking_halfsphere",
                  450, 578, (".",), 64),
    BenchmarkClipSpec("dycheck", "teddy", "teddy", 0, 128, ("0", "1", "2"), 253),
    BenchmarkClipSpec("dycheck", "space-out", "space-out", 180, 308,
                  ("0", "1", "2"), 151),
    BenchmarkClipSpec("dycheck", "block", "block", 128, 256, ("0", "1", "2"), 172),
    BenchmarkClipSpec("dycheck", "apple", "apple", 84, 212, ("0", "1", "2"), 148),
    BenchmarkClipSpec("dycheck", "paper-windmill", "paper-windmill", 40, 168,
                  ("0", "1", "2"), 214),
    BenchmarkClipSpec("dycheck", "spin", "spin", 0, 128, ("0", "1", "2"), 249),
    # Seventh DyCheck capture. It has TWO cameras (0 and 1) where the others have three,
    # so it is listed separately; window frames 0..128. The 4DGT paper evaluates the six
    # three-camera captures; this protocol's DyCheck mean averages every capture that is
    # scored (seven when wheel is included).
    BenchmarkClipSpec("dycheck", "wheel", "wheel", 0, 128, ("0", "1"), 144),
)


@dataclass
class BenchmarkClipBatch:
    spec: BenchmarkClipSpec
    input: dict[str, torch.Tensor]
    target: dict[str, torch.Tensor]
    target_meta: list[dict]
    masks: torch.Tensor | None
    mask_files_found: int


def select_benchmark_clips(datasets: tuple[str, ...], only: tuple[str, ...] = ()) \
        -> list[BenchmarkClipSpec]:
    unknown = set(datasets) - {"tum", "dycheck"}
    if unknown:
        raise ValueError(f"unknown datasets: {sorted(unknown)}")
    selected = [s for s in BENCHMARK_CLIPS
                if s.dataset in datasets and (not only or s.label in only)]
    if not selected:
        raise ValueError(f"no clips selected for datasets={datasets}, only={only}")
    return selected


def resolve_window(length: int, start: int, stop: int | None) -> list[int]:
    begin, end, step = slice(start, stop, 1).indices(length)
    indices = list(range(begin, end, step))
    if len(indices) != 128:
        raise ValueError(
            f"benchmark window must contain 128 frames, got {len(indices)} "
            f"from length={length}, slice={start}:{stop}"
        )
    return indices


def resolve_long_window(length: int, start: int, clip_frames: int) -> list[int]:
    """DIAGNOSTIC (non-protocol) window: the benchmark clip's start extended to
    ``clip_frames`` raw frames, shifted back if that would run off the sequence.

    The protocol is 128 raw frames -> 64 inputs, which is far too short for streaming
    state that only starts filling once frames leave the KV window (at window 56 the
    scene memory never fills at all). This lets the SAME public sequences be streamed
    long enough for that state to exist. It is not the protocol result.
    """
    if clip_frames % 2:
        raise ValueError(f"clip_frames must be even (inputs are every other frame), got {clip_frames}")
    if clip_frames > length:
        raise ValueError(f"clip_frames={clip_frames} exceeds sequence length {length}")
    begin = min(slice(start, None, 1).indices(length)[0], length - clip_frames)
    return list(range(begin, begin + clip_frames))


def quantize_visible(visible: int, quantize: int, minimum: int, maximum: int) -> int:
    """Floor a visible-input count to a multiple of ``quantize``, then clamp.

    ``quantize <= 0`` disables the flooring and leaves only the ``[minimum, maximum]``
    clamp, i.e. the plain causal-prefix behaviour.
    """
    if quantize > 0:
        visible = (visible // quantize) * quantize
    return min(max(visible, minimum), maximum)


def aligned_visible_schedule(n_targets: int = 64, n_inputs: int = 64,
                             anchor_frames: int = 8, quantize: int = 4) -> list[int]:
    """Visible-input counts per odd target for the aligned 4DGT-vs-causal-model comparison.

    Odd target ``j`` sits at window position ``2j + 1``, so ``j + 1`` even input frames
    precede it (searchsorted right=True on the benchmark timestamps). The count is floored
    to a multiple of ``quantize`` because TLoD-L3's local level rearranges the frame
    axis with ``local_split=4``, and clamped to ``[anchor_frames, n_inputs]`` to mirror
    the causal model's anchor-prefix clamp.
    """
    return [quantize_visible(j + 1, quantize, anchor_frames, n_inputs)
            for j in range(n_targets)]


def group_targets_by_visible(schedule: list[int]) -> list[tuple[int, list[int]]]:
    """Group target indices by visible-input count, ordered by ascending count."""
    groups: dict[int, list[int]] = {}
    for target, visible in enumerate(schedule):
        groups.setdefault(visible, []).append(target)
    return sorted(groups.items())


def select_test_view_indices(primary_timestamps: torch.Tensor, primary_window: list[int],
                             view_timestamps: torch.Tensor,
                             view_window: list[int] | None = None) -> list[int]:
    """Slice-first timestamp search for the held-out DyCheck cameras.

    Returns the frames of ``view_window`` (all frames if ``None``) whose timestamps lie in
    ``[start, end)`` of the camera-0 window.
    """
    start = float(primary_timestamps[primary_window[0]])
    end = float(primary_timestamps[primary_window[-1]])
    candidates = view_window if view_window is not None else list(range(len(view_timestamps)))
    ts = view_timestamps[candidates].detach().cpu().numpy()
    begin = int(np.searchsorted(ts, start, side="left"))
    stop = int(np.searchsorted(ts, end, side="left"))
    return candidates[begin:stop]


def benchmark_image_shapes(spec: BenchmarkClipSpec, data_root: str, nominal_size: int = 504,
                       model_multiple: int = 16) -> tuple[tuple[int, int], tuple[int, int]]:
    """Return (model H/W, 4DGT-reference H/W) with matched effective pixel counts.

    The reference shape keeps the full native aspect ratio, starts from 4DGT's nominal
    ``nominal_size**2`` budget (``input_image_res``) and floors both dimensions to
    multiples of 56 (the TLoD-L3 size multiple). The causal model's Gaussian grid instead
    needs multiples of 16, so its shape is the closest full-FOV shape at the reference
    shape's pixel count.
    """
    if nominal_size <= 0 or model_multiple <= 0:
        raise ValueError("nominal_size and model_multiple must be positive")
    transforms = os.path.join(data_root, spec.dataset, spec.sequence)
    if spec.views[0] != ".":
        transforms = os.path.join(transforms, spec.views[0])
    with open(os.path.join(transforms, "transforms.json")) as file:
        data = json.load(file)
    frames = data["frames"] if isinstance(data, dict) else data
    native_h, native_w = int(frames[0]["h"]), int(frames[0]["w"])

    scale = math.sqrt(nominal_size ** 2 / (native_h * native_w))
    reference_h = max(56, int((native_h * scale) // 56 * 56 + 0.5))
    reference_w = max(56, int((native_w * scale) // 56 * 56 + 0.5))
    effective_pixels = reference_h * reference_w

    scale = math.sqrt(effective_pixels / (native_h * native_w))
    model_h = max(model_multiple,
                  round(native_h * scale / model_multiple) * model_multiple)
    model_w = max(model_multiple,
                  round(native_w * scale / model_multiple) * model_multiple)
    return (model_h, model_w), (reference_h, reference_w)


def _pack_relative(seq: Aria4DGTSequence, indices: list[int], origin: float) \
        -> dict[str, torch.Tensor]:
    out = seq._pack(indices)  # noqa: SLF001 - benchmark adapter around the established loader
    out["timestamps"] = (out["timestamps"].double() - origin).float()
    return out


def _limit_targets(meta: list[dict], max_per_group: int) -> list[int]:
    if max_per_group <= 0:
        return list(range(len(meta)))
    groups: dict[str, list[int]] = {}
    for i, item in enumerate(meta):
        groups.setdefault(item["group"], []).append(i)
    keep = []
    for indices in groups.values():
        count = min(max_per_group, len(indices))
        positions = np.linspace(0, len(indices) - 1, count).round().astype(int)
        keep.extend(indices[int(p)] for p in positions)
    return sorted(set(keep))


def _covisibility_masks(meta: list[dict], source_root: str, image_shape: tuple[int, int]) \
        -> tuple[torch.Tensor, int]:
    import cv2

    height, width = image_shape
    masks = []
    found = 0
    for item in meta:
        path = os.path.join(source_root, item["sequence"], "covisible", "2x", "val",
                            item["image_name"])
        if os.path.isfile(path):
            mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if mask is None:
                raise ValueError(f"failed to read covisibility mask {path}")
            mask = mask.astype(np.float32) / 255.0
            mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_LINEAR)
            # Quantize the resized float mask to 8 bits (a PNG round trip) before applying
            # the 0.985 threshold.
            mask = np.round(mask * 255.0) / 255.0 > 0.985
            found += 1
        else:
            # A frame without a covisibility file uses an all-ones mask.
            # Camera 0 intentionally falls into this path because it is the input camera.
            mask = np.ones((height, width), dtype=bool)
        masks.append(torch.from_numpy(mask))
    return torch.stack(masks), found


def load_benchmark_clip(spec: BenchmarkClipSpec, data_root: str, cache_root: str,
                    image_shape: tuple[int, int] = (504, 504),
                    dycheck_source_root: str | None = None,
                    max_targets_per_group: int = 0,
                    clip_frames: int = 128,
                    full_capture_max: int = 0) -> BenchmarkClipBatch:
    """Load one exact benchmark clip, including DyCheck held-out views and masks.

    ``clip_frames`` != 128 selects the DIAGNOSTIC long window (resolve_long_window):
    same sequence, same every-other-frame input/target interleave, more frames.

    ``full_capture_max`` > 0 overrides it with the FULL-CAPTURE rule: use the whole
    sequence, capped at ``full_capture_max`` raw frames. This is the protocol that
    actually exercises persistence — the fixed protocol scores one 128-frame window
    (4.27 s) per capture regardless of how long the capture is.

    Both long modes require the single-camera time scope: the held-out-view index
    selection and covisibility masks are 128-frame-protocol-specific.
    """
    if (clip_frames != 128 or full_capture_max) and len(spec.views) > 1:
        raise ValueError("long-clip / full-capture support the single-camera time "
                         f"scope only; spec {spec.dataset}/{spec.label} has "
                         f"views={spec.views}")
    sequences: list[Aria4DGTSequence] = []
    for view in spec.views:
        view_dir = os.path.join(data_root, spec.dataset, spec.sequence)
        if view != ".":
            view_dir = os.path.join(view_dir, view)
        if spec.dataset == "tum":
            source_images_dir = os.path.join(
                data_root, spec.dataset, spec.sequence, "images")
        else:
            if not dycheck_source_root:
                raise ValueError(
                    "dycheck_source_root is required for protocol-aligned DyCheck images")
            source_images_dir = os.path.join(
                dycheck_source_root, spec.sequence, "rgb", "1x")
        view_cache = os.path.join(cache_root, spec.dataset, spec.label, view.replace(".", "0"))
        sequences.append(Aria4DGTSequence(
            view_dir, cache_root=view_cache, image_shape=image_shape,
            loaded_to_seconds=1.0, relative_time=False,
            source_images_dir=source_images_dir, source_resize_mode="torch_bilinear",
        ))

    primary = sequences[0]
    if any(sequence.native_wh != primary.native_wh for sequence in sequences[1:]):
        raise ValueError(
            f"{spec.dataset}/{spec.label}: held-out camera aspect differs from camera 0; "
            "a centre crop for differently shaped held-out views is not implemented"
        )
    if full_capture_max:
        # whole capture, capped; even so the every-other-frame split stays balanced
        clip_frames = min(primary.num_frames // 2 * 2, full_capture_max // 2 * 2)
    if clip_frames == 128 and not full_capture_max:
        window = resolve_window(primary.num_frames, spec.start, spec.stop)
    else:
        # Anchored at the protocol clip's start and shifted back only if it would
        # overrun, so the long window CONTAINS the 128-frame protocol window on every
        # capture. Starting at frame 0 instead would make the long-window and protocol
        # results score disjoint content on TUM (desk's protocol window sits at 3811..3938).
        window = resolve_long_window(primary.num_frames, spec.start, clip_frames)
    origin = float(primary.timestamps[window[0]])
    input_indices = window[::2]
    primary_test = window[1::2]
    input_pack = _pack_relative(primary, input_indices, origin)

    target_packs = [_pack_relative(primary, primary_test, origin)]
    meta = [
        {
            "dataset": spec.dataset,
            "clip": spec.label,
            "sequence": spec.sequence,
            "view": spec.views[0],
            "native_index": i,
            "image_name": primary._names[i],  # noqa: SLF001 - output-name protocol metadata
            "kind": "time",
            "group": "time",
        }
        for i in primary_test
    ]

    for view, seq in zip(spec.views[1:], sequences[1:]):
        # The protocol applies the frame window to every camera before it searches the
        # other cameras. This positional slice is observable on irregular DyCheck camera
        # streams and must precede timestamp alignment.
        view_window = resolve_window(seq.num_frames, spec.start, spec.stop)
        indices = select_test_view_indices(
            primary.timestamps, window, seq.timestamps, view_window=view_window)
        if not indices:
            raise AssertionError(f"{spec.dataset}/{spec.label}/{view}: no held-out targets")
        # Each camera is rebased after selecting its frames (as in the released 4DGT loader),
        # rather than preserving a shared absolute origin across cameras.
        view_origin = float(seq.timestamps[indices].min())
        target_packs.append(_pack_relative(seq, indices, view_origin))
        meta.extend(
            {
                "dataset": spec.dataset,
                "clip": spec.label,
                "sequence": spec.sequence,
                "view": view,
                "native_index": i,
                "image_name": seq._names[i],  # noqa: SLF001 - output-name protocol metadata
                "kind": "view",
                "group": f"view-{view}",
            }
            for i in indices
        )

    tensor_keys = ("image", "extrinsics_c2w", "intrinsics_px", "timestamps", "index")
    target = {key: torch.cat([part[key] for part in target_packs], dim=0)
              for key in tensor_keys}
    # full-capture resolves its own length from the sequence, so the spec's count is
    # not knowable at the call site; every other mode keeps the hard check.
    expected = clip_frames // 2 if full_capture_max else spec.expected_targets
    if len(meta) != expected:
        raise AssertionError(
            f"{spec.dataset}/{spec.label}: expected {expected} benchmark targets, "
            f"got {len(meta)}; check slice-first camera alignment"
        )
    keep = _limit_targets(meta, max_targets_per_group)
    keep_t = torch.tensor(keep, dtype=torch.long)
    target = {key: value[keep_t] for key, value in target.items()}
    meta = [meta[i] for i in keep]

    masks = None
    found = 0
    if spec.dataset == "dycheck":
        if not dycheck_source_root:
            raise ValueError("dycheck_source_root is required for protocol-aligned DyCheck metrics")
        masks, found = _covisibility_masks(meta, dycheck_source_root, image_shape)

    if input_pack["image"].shape[0] != clip_frames // 2:
        raise AssertionError(f"expected {clip_frames // 2} input frames, "
                             f"got {input_pack['image'].shape[0]}")
    if target["image"].shape[0] != len(meta):
        raise AssertionError("target tensor and metadata lengths differ")
    return BenchmarkClipBatch(spec, input_pack, target, meta, masks, found)
