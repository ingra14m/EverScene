"""Loader for Aria-layout datasets, emitting the dynamic-4D sample contract.

"aria4dgt" is the per-stream ``transforms.json`` + ``videos.mp4`` layout that 4DGT's public
Project Aria preprocessing writes (used here for ego-exo4d, nymeria, hot3d, aea, adt); TUM,
DyCheck and other sequences converted to the same layout load through the same class.
Expected per-sequence layout::

    <root>/<seq>/[<rig>/]<rgb-stream>/
        transforms.json                   per-frame cameras + timestamps
        videos.mp4                        RGB, frame i <-> transforms.json frames[i]
        depths_v2.mp4 + da2_bboxes.json   optional depth priors (``load_depth``)
        flows.mp4 + flo_mnorms.json       optional flow priors (``load_flow``)
        depth_gt/*.npy                    optional true GT depth (adt only)

The prior files are not part of 4DGT's preprocessing output and are not distributed with
this repository: generate them yourself (e.g. with a monocular depth model and an
optical-flow model) in the encodings documented in ``depth_priors`` and ``flow_priors``.

``<rig>`` is e.g. ``aria01`` (ego-exo4d) / ``recording_head`` (nymeria) / ``recording``
(aea/hot3d) / ``synthetic_video`` (adt) or absent; the RGB stream is the first existing
name in ``_RGB_STREAMS`` (the ``camera-rgb-rectified-600-h1000-factory-calib-*`` and
``camera-rgb-180-h1000-synthetic-image`` names of the processed sequences used for the
reported models, then the public ``camera-rgb-rectified-600-h1000``). Converted TUM/DyCheck
sequences keep ``transforms.json`` + ``videos.mp4`` directly in the sequence (or
``sequence_subdir``) directory. Sibling ``camera-slam-*`` streams under the rig provide
optional monochrome supervision (``mono_targets``).

``transforms.json`` (Nerfstudio-style, Aria-modified): ``frames[i]`` has ``fx/fy`` (or
``fl_x/fl_y``), ``cx/cy``, ``w/h``, ``image_path``, ``timestamp`` (ns by default, see
``loaded_to_seconds``) and ``transform_matrix``, which IS camera-to-world (do NOT invert).

RGB: ``videos.mp4`` is ffmpeg-decoded once, at the training resolution, into a per-sequence
JPG cache ``<cache_root>/.../<seq>_<H>x<W>/%06d.jpg`` (4DGT's ``prepare_video`` approach) and
then read like image frames. The prior memmaps (``depth.npy``, ``flow.npy`` + their bitmaps and
``flow.align.json``) live in the same directory. ``cache_root`` should be fast local disk;
``Aria4DGTDataset`` evicts each sequence's cache after its visit, so disk use stays at about one
sequence per worker.

Monocular per clip (RGB stream); normal priors are ignored — the frozen backbone supplies
geometry. With ``load_depth`` the depth priors (format: ``depth_priors``) are decoded LAZILY per
sampled window into a sparse scalar-depth memmap (``depth_priors.DepthPriorCache``; an eager
whole-video decode is far too slow on long sequences) and emitted per TARGET frame as ``depth``
(S, H, W) float16 metric + ``depth_valid`` (S, H, W) bool, for the ``w_depth_gt`` loss.

With ``load_flow`` the flow priors (format: ``flow_priors``) are additionally decoded lazily
(``flow_priors.FlowPriorCache``, same windowed discipline) and the EGO-MOTION-COMPENSATED
residual is computed LOADER-SIDE — this is the only place it is cheaply correct: the flow's
partner frame is a NATIVE-fps neighbor whose pose is NOT in the sampled batch but IS in the
full ``self.poses`` table, and loader poses are RAW METRIC (pre-anchor-scale) by construction.
Emitted per INPUT frame as ``flow_residual`` (S, H, W) float16 speed in px/s at the training
resolution + ``flow_valid`` (S, H, W) bool. Requires ``load_depth`` (the rigid flow unprojects
the depth prior).
"""

import json
import os
import random
import shutil
import subprocess
import time
import zlib

import numpy as np
import torch
from PIL import Image
from torch.utils.data import IterableDataset

from ..priors.depth_priors import DepthPriorCache
from .dl3dv import _dist_rank_world
from ..priors.flow_priors import FlowPriorCache, choose_alignment, rigid_flow, rotate_flow

# RGB view-stream names probed in order; first existing wins. The last entry is the stream
# name written by 4DGT's public Aria preprocessing.
_RGB_STREAMS = (
    "camera-rgb-rectified-600-h1000-factory-calib-color_transformed",
    "camera-rgb-rectified-600-h1000-factory-calib-color-transformed-2",
    "camera-rgb-180-h1000-synthetic-image",
    "camera-rgb-rectified-600-h1000",
)
# Per-dataset intermediate rig subdir (between <seq> and the view stream), probed in order.
# ``synthetic_video`` is the rig of ADT sequences written by 4DGT's public preprocessing.
_RIG_SUBDIRS = ("aria01", "recording_head", "recording", "", "synthetic_video")


def make_exposure_jitter_rng(seed: int, rank: int, worker: int, epoch: int,
                             sequence: str) -> np.random.RandomState:
    """Independent stable RNG stream so augmentation cannot perturb window sampling."""
    sequence_id = zlib.crc32(str(sequence).encode("utf-8"))
    jitter_seed = (
        int(seed) + 0x5F3759DF + 1_000_003 * int(rank) + 10_007 * int(worker)
        + 101 * int(epoch) + sequence_id
    ) % (2**32)
    return np.random.RandomState(jitter_seed)


def make_window_sampling_rng(seed: int, rank: int, worker: int, epoch: int,
                             sequence: str) -> np.random.RandomState:
    """Stable per-sequence sampling stream, identical across training variants with one seed."""
    sequence_id = zlib.crc32(str(sequence).encode("utf-8")) % 997
    window_seed = (
        int(seed) + 1_000_000 * int(rank) + 1000 * int(epoch)
        + int(worker) + sequence_id
    ) % (2**32)
    return np.random.RandomState(window_seed)


def jitter_input_exposure(sample: dict, rng: np.random.RandomState, gain: float,
                          bias: float, gamma: float) -> dict:
    """Return a sample with independently jittered INPUT frames and untouched targets.

    The transform is ``clamp(g * clamp(x, 0, 1) ** gamma + b, 0, 1)``. Factors are
    sampled once per frame (shared by its RGB channels) from symmetric ranges around the
    identity. Both mapping levels and the image tensor are copied, which is important for
    superset samples where an input time also appears as a clean supervision target.
    """
    if not (0 <= gain < 1) or bias < 0 or not (0 <= gamma < 1):
        raise ValueError(
            "exposure jitter needs gain/gamma in [0, 1) and bias >= 0, got "
            f"gain={gain}, bias={bias}, gamma={gamma}"
        )
    images = sample["input"]["image"]
    if not images.is_floating_point() or images.ndim != 4 or images.shape[1] != 3:
        raise ValueError(
            "exposure jitter expects input images shaped (S,3,H,W) with floating dtype, "
            f"got {tuple(images.shape)} {images.dtype}"
        )
    n_frames = images.shape[0]
    gains = images.new_tensor(rng.uniform(1.0 - gain, 1.0 + gain, n_frames))
    biases = images.new_tensor(rng.uniform(-bias, bias, n_frames))
    gammas = images.new_tensor(rng.uniform(1.0 - gamma, 1.0 + gamma, n_frames))
    shape = (n_frames, 1, 1, 1)
    jittered = images.clone().clamp(0.0, 1.0).pow(gammas.view(shape))
    jittered = (jittered * gains.view(shape) + biases.view(shape)).clamp(0.0, 1.0)
    return {**sample, "input": {**sample["input"], "image": jittered}}


def _ffmpeg() -> str:
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


def _resolve_view_dir(seq_dir: str) -> str | None:
    """Find ``<seq_dir>/<rig>/<rgb-stream>`` (the dir containing transforms.json + videos.mp4)."""
    # TUM and DyCheck store the posed RGB stream directly in the sequence/view directory.
    if (os.path.isfile(os.path.join(seq_dir, "transforms.json"))
            and os.path.isfile(os.path.join(seq_dir, "videos.mp4"))):
        return seq_dir
    for rig in _RIG_SUBDIRS:
        base = os.path.join(seq_dir, rig) if rig else seq_dir
        if not os.path.isdir(base):
            continue
        for stream in _RGB_STREAMS:
            vd = os.path.join(base, stream)
            if os.path.isfile(os.path.join(vd, "transforms.json")):
                return vd
    return None


def _extract_frames(view_dir: str, cache_dir: str, size: tuple[int, int] | None = None) -> None:
    """One-time ffmpeg decode of videos.mp4 -> cache_dir/%06d.jpg (idempotent).

    Decodes AT THE TARGET resolution (``-vf scale=W:H``) — critical for throughput: the
    native 1000² frames make per-sample reads (~48 JPGs/sample) the GPU-starving bottleneck
    (~2.7s/sample vs ~0.3s compute -> SM util <10%). Extracting at e.g. 512² shrinks JPGs ~4x,
    so reads keep the GPU fed. 4DGT does the same (`scale={resize}` in its ffmpeg)."""
    done = os.path.join(cache_dir, ".done")
    if os.path.exists(done):
        return
    os.makedirs(cache_dir, exist_ok=True)
    video = os.path.join(view_dir, "videos.mp4")
    vf = ["-vf", f"scale={size[1]}:{size[0]}"] if size else []
    cmd = [_ffmpeg(), "-loglevel", "error", "-hide_banner", "-i", video, *vf,
           "-q:v", "2", "-start_number", "0", os.path.join(cache_dir, "%06d.jpg"), "-y"]
    # Log around the one-time decode: on a network filesystem the first batch can take a
    # minute, and the log should show it is making progress.
    print(f"[aria4dgt] ffmpeg-extracting {video} -> {cache_dir}", flush=True)
    _t = time.time()
    subprocess.run(cmd, check=True)
    open(done, "w").close()
    print(f"[aria4dgt] extracted {os.path.basename(cache_dir)} in {time.time() - _t:.1f}s", flush=True)


def _resolve_mono_view_dirs(rgb_view_dir: str) -> list[str]:
    """Sibling monochrome SLAM view-streams of the resolved RGB stream.

    The extracted layout keeps every camera's stream as a sibling dir under the rig
    (`camera-rgb-*`, `camera-slam-left-*`, `camera-slam-right-*`; 4DGT's public Aria VRS
    extractor can write camera-slam-left/right). Prefix-match rather than match exact
    suffixes: the RGB stream names carry rectification suffixes and the slam ones may too.
    Sorted for determinism. Empty list = no slam streams were extracted."""
    rig_dir = os.path.dirname(rgb_view_dir.rstrip("/"))
    out = []
    try:
        entries = sorted(os.listdir(rig_dir))
    except OSError:
        return out
    for d in entries:
        if not d.startswith("camera-slam-"):
            continue
        full = os.path.join(rig_dir, d)
        if (os.path.isfile(os.path.join(full, "transforms.json"))
                and os.path.isfile(os.path.join(full, "videos.mp4"))):
            out.append(full)
    return out


def load_camera_poses(transforms_json: str, loaded_to_seconds: float = 1e9,
                      relative_time: bool = True, time_offset: float | None = None):
    """Parse transforms.json -> (image_names[N], K[N,3,3] px, c2w[N,4,4], ts[N] s,
    (w,h) native, t0_raw).

    ``t0_raw`` is the sequence's first RAW timestamp (post loaded_to_seconds scaling,
    BEFORE any subtraction) — the anchor other streams of the same recording align to.
    ``time_offset``: subtract THIS raw value instead of the stream's own minimum
    (monochrome supervision: SLAM streams share the device clock with camera-rgb, so aligning them
    onto the RGB stream's relative axis is one subtraction — using each stream's OWN
    minimum would silently shear the time axes apart)."""
    if loaded_to_seconds <= 0:
        raise ValueError(f"loaded_to_seconds must be positive, got {loaded_to_seconds}")
    with open(transforms_json) as f:
        data = json.load(f)
    frames = data["frames"] if isinstance(data, dict) else data
    if not frames:
        raise ValueError(f"no frames in {transforms_json}")
    names, Ks, c2ws, ts = [], [], [], []
    for fr in frames:
        fx = fr.get("fx", fr.get("fl_x"))
        fy = fr.get("fy", fr.get("fl_y"))
        Ks.append([[fx, 0.0, fr["cx"]], [0.0, fy, fr["cy"]], [0.0, 0.0, 1.0]])
        c2w = fr["transform_matrix"]                     # already camera-to-world
        if len(c2w) == 3 and all(len(row) == 4 for row in c2w):
            c2w = [*c2w, [0.0, 0.0, 0.0, 1.0]]          # DyCheck stores affine 3x4
        c2ws.append(c2w)
        ts.append(float(fr["timestamp"]) / loaded_to_seconds)
        names.append(os.path.basename(fr["image_path"]))
    K = torch.tensor(Ks, dtype=torch.float32)            # (N,3,3)
    c2w = torch.tensor(c2ws, dtype=torch.float32)        # (N,4,4)
    # Subtract in float64 before casting: TUM timestamps are Unix seconds (~1e9), where a
    # float32 subtraction would quantize an entire 128-frame window to one or two values.
    t = torch.tensor(ts, dtype=torch.float64)             # (N,)
    t0_raw = float(t.min())
    if time_offset is not None:
        t = (t - float(time_offset)).float()              # caller-supplied shared axis
    elif relative_time:
        t = (t - t.min()).float()                         # sequence-relative seconds
    native_wh = (int(frames[0]["w"]), int(frames[0]["h"]))
    return names, K, c2w, t, native_wh, t0_raw


class Aria4DGTSequence:
    """One aria4dgt-layout sequence; samples input/target splits (monocular, GT-pose)."""

    def __init__(self, seq_dir: str, cache_root: str, image_shape: tuple[int, int] = (512, 512),
                 load_depth: bool = False, load_flow: bool = False,
                 loaded_to_seconds: float = 1e9, relative_time: bool = True,
                 source_images_dir: str | None = None,
                 source_resize_mode: str = "pil",
                 direct_view_dir: bool = False,
                 cache_key: str | None = None,
                 mono_targets: bool = False,
                 mono_shape: tuple[int, int] = (256, 256),
                 mono_per_stream: int = 1) -> None:
        self.image_shape = image_shape
        self.load_depth = load_depth
        # The flow residual unprojects the depth prior, so flow implies depth.
        self.load_flow = load_flow
        self.source_images_dir = source_images_dir
        if source_resize_mode not in {"pil", "torch_bilinear"}:
            raise ValueError(f"unknown source_resize_mode={source_resize_mode!r}")
        self.source_resize_mode = source_resize_mode
        if source_resize_mode != "pil" and source_images_dir is None:
            raise ValueError(f"source_resize_mode={source_resize_mode!r} requires "
                             "source_images_dir")
        if source_images_dir is not None and not os.path.isdir(source_images_dir):
            raise FileNotFoundError(f"source image directory does not exist: {source_images_dir}")
        if load_flow:
            self.load_depth = True
        if source_resize_mode != "pil" and self.load_depth:
            raise ValueError("exact source-image resizing cannot be combined with depth/flow "
                             "priors until the priors use the same resize path")
        self._depth_prior: DepthPriorCache | None = None
        self._flow_prior: FlowPriorCache | None = None
        self._flow_pair = None       # lazy calibration: (delta, k) | "rejected" | None=not yet
        self._flow_calib_info: dict | None = None
        if direct_view_dir:
            # Monochrome sub-sequences: seq_dir IS the view-stream dir (a SLAM stream
            # has {transforms.json, videos.mp4} directly; the RGB resolver would not
            # find it because its name is not an RGB stream name).
            if not os.path.isfile(os.path.join(seq_dir, "transforms.json")):
                raise FileNotFoundError(f"direct view dir has no transforms.json: {seq_dir}")
            view_dir = seq_dir
        elif (source_images_dir is not None
                and os.path.isfile(os.path.join(seq_dir, "transforms.json"))):
            view_dir = seq_dir
        else:
            view_dir = _resolve_view_dir(seq_dir)
        if view_dir is None:
            raise FileNotFoundError(f"no RGB view-stream with transforms.json under {seq_dir}")
        self.view_dir = view_dir
        (self._names, self.K_native, self.poses, self.timestamps, self.native_wh,
         self.t0_raw) = load_camera_poses(
            os.path.join(view_dir, "transforms.json"), loaded_to_seconds=loaded_to_seconds,
            relative_time=relative_time)
        self.num_frames = len(self._names)
        # Cache keyed by resolution too: frames are pre-scaled to image_shape, so different-res
        # runs must not share a cache dir.
        h, w = image_shape
        # cache_key defaults to the sequence dir name. Mono subs MUST override it: their
        # seq_dir is the SLAM stream dir, whose basename is identical for every sequence in
        # a dataset, so every sequence would share one cache dir -- one sequence's .done
        # then hands out paths into another's (shorter) extraction, which can desync
        # distributed ranks into a collective timeout.
        self.seq_key = cache_key or os.path.basename(seq_dir.rstrip('/'))
        self.cache_dir = os.path.join(cache_root, f"{self.seq_key}_{h}x{w}")
        # Monochrome supervision: sibling SLAM streams wrapped as their own sequences,
        # LAZILY (json-parsing two more 30k-frame transforms up front for every visit
        # would be paid even by samples that never render a mono view). Time axes are
        # aligned by subtracting the RGB stream's raw t0 (shared device clock).
        self.mono_targets = bool(mono_targets)
        self.mono_shape = tuple(mono_shape)
        self.mono_per_stream = int(mono_per_stream)
        self._mono_cache_root = cache_root
        self._mono_subs: list["Aria4DGTSequence"] | None = None
        self._loaded_to_seconds = loaded_to_seconds
        if self.mono_targets and mono_per_stream < 1:
            raise ValueError(f"mono_per_stream must be >= 1, got {mono_per_stream}")

    def _mono_sequences(self) -> list["Aria4DGTSequence"]:
        if self._mono_subs is None:
            dirs = _resolve_mono_view_dirs(self.view_dir)
            if not dirs:
                raise FileNotFoundError(
                    f"mono_targets=True but no camera-slam-* view-stream with "
                    f"transforms.json + videos.mp4 next to {self.view_dir}; this "
                    f"sequence has no usable monochrome streams")
            subs = []
            for d in dirs:
                sub = Aria4DGTSequence(
                    d, self._mono_cache_root, self.mono_shape,
                    loaded_to_seconds=self._loaded_to_seconds,
                    relative_time=False, direct_view_dir=True,
                    cache_key=f"{self.seq_key}__{os.path.basename(d.rstrip('/'))}")
                # one subtraction puts the SLAM stream on the RGB stream's relative
                # axis (float64 inside load_camera_poses handled the big raw values;
                # here both are already scaled seconds)
                sub.timestamps = (sub.timestamps.double() - self.t0_raw).float()
                subs.append(sub)
            self._mono_subs = subs
            print(f"[aria4dgt] mono streams for {os.path.basename(self.view_dir)}: "
                  f"{[os.path.basename(s.view_dir) for s in subs]}", flush=True)
        return self._mono_subs

    def _mono_warn(self, msg: str) -> None:
        """One line per sequence — a per-sample warning would flood every rank's log."""
        if not getattr(self, "_mono_warned", False):
            self._mono_warned = True
            print(f"[aria4dgt] mono DISABLED for {self.seq_key}: {msg}", flush=True)

    def _mono_group(self, t_lo: float, t_hi: float,
                    rng: np.random.RandomState) -> dict | None:
        """mono_per_stream frames per SLAM stream inside the sampled window [t_lo, t_hi],
        packed with their own cameras/shape. None when no stream has coverage there
        (sequence edges) — the trainer treats absence as a no-op step for the term."""
        # The mono group is OPTIONAL supervision, so it must never be able to take a
        # sequence down with it: a raised read error propagates to the sequence-level
        # handler, which drops the whole RGB sequence from the mix and leaves that rank
        # scanning for a replacement while its peers march on into the next allreduce.
        try:
            subs = self._mono_sequences()
        except Exception as e:
            self._mono_warn(f"stream discovery failed: {type(e).__name__}: {e}")
            return None
        packs = []
        for sub in subs:
            ts = sub.timestamps
            lo = int(torch.searchsorted(ts, torch.tensor(t_lo, dtype=ts.dtype)))
            hi = int(torch.searchsorted(ts, torch.tensor(t_hi, dtype=ts.dtype), right=True))
            if hi <= lo:
                continue
            n_want = min(self.mono_per_stream, hi - lo)
            picks = sorted(int(v) for v in
                           rng.choice(np.arange(lo, hi), size=n_want, replace=False))
            try:
                packs.append(sub._pack(picks))
            except Exception as e:
                self._mono_warn(f"{os.path.basename(sub.view_dir)} read failed: "
                                f"{type(e).__name__}: {e}")
        if not packs:
            return None
        return {k: torch.cat([p[k] for p in packs]) for k in packs[0]}

    def _frame_path(self, i: int) -> str:
        if self.source_images_dir is not None:
            path = os.path.join(self.source_images_dir, self._names[i])
            if not os.path.isfile(path):
                raise FileNotFoundError(f"source frame does not exist: {path}")
            return path
        # Re-check .done on every read (a local stat, ~µs vs the JPG read): with epoch-rotating
        # disjoint shards, ANOTHER epoch's owner may have evicted this shared cache dir since we
        # extracted it — a one-shot "extracted" flag would then hand out paths into a deleted dir
        # and burn the whole 256-sample seq visit. _extract_frames itself is .done-gated/idempotent.
        if not os.path.exists(os.path.join(self.cache_dir, ".done")):
            _extract_frames(self.view_dir, self.cache_dir, self.image_shape)
        return os.path.join(self.cache_dir, f"{i:06d}.jpg")

    def _depths(self, idx: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        """(S, H, W) float16 metric depth + validity mask, decoded LAZILY per window through
        DepthPriorCache (an eager whole-video decode is far too slow on 30k-frame sequences).
        The cache re-inits itself after an eviction (same re-check-per-read pattern as
        _frame_path)."""
        if self._depth_prior is None:
            self._depth_prior = DepthPriorCache(self.view_dir, self.cache_dir, self.num_frames,
                                                self.K_native.numpy(), self.native_wh,
                                                self.image_shape)
            print(f"[aria4dgt] depth priors {os.path.basename(self.cache_dir)}: "
                  f"{self._depth_prior.status}", flush=True)
        depth = torch.from_numpy(self._depth_prior.fetch(idx))
        return depth, depth > 0

    def _K_at(self, i: int) -> np.ndarray:
        """Native intrinsics of frame i rescaled to the training resolution."""
        H, W = self.image_shape
        nw, nh = self.native_wh
        K = self.K_native[i].numpy().copy()
        K[0, :] *= W / nw
        K[1, :] *= H / nh
        return K

    def grid_len(self, fps: float | None) -> int:
        """Number of frames the fps-subsampled grid would have (mirrors sample()'s stride)."""
        if not fps or fps <= 0 or self.num_frames <= 1:
            return self.num_frames
        span = float(self.timestamps[-1] - self.timestamps[0])
        native = (self.num_frames - 1) / span if span > 1e-6 else fps
        return len(range(0, self.num_frames, max(1, int(round(native / fps)))))

    def _ensure_flow_prior(self) -> None:
        if self._flow_prior is None:
            self._flow_prior = FlowPriorCache(self.view_dir, self.cache_dir, self.num_frames,
                                              self.native_wh, self.image_shape)
            print(f"[flow_priors] {os.path.basename(self.cache_dir)}: "
                  f"{self._flow_prior.status}", flush=True)

    _FLOW_CAL_DELTAS = (-2, -1, 0, 1, 2)
    _FLOW_CAL_KS = (1, -1, 2, -2)
    _FLOW_CAL_PROBES = 8

    def _calibrate_flow_alignment(self) -> None:
        """One-time per-sequence flow→pose alignment calibration: the flow↔pose convention
        differs per dataset, so MEASURE it instead of assuming. On ~8 probe frames, score:
          * rigid-pair hypotheses "flow frame f, ROTATED by rot·90° in the image plane,
            has source ``a = f + delta`` and encodes ``a -> a+k``" (rot∈{0,1,2,3} — real
            Aria data calibrates to rot=1 because flows.mp4 is stored in the sensor-native
            portrait orientation, see ``flow_priors``; Δ∈±2; k∈±1,±2 plus a data-driven
            ±round(mag-ratio) when the flow magnitude suggests a multi-frame gap) —
            score = median static residual ``‖rotate_flow(flow, rot) − rigid(a→a+k)‖``;
          * the **"obj" hypothesis**: the flow is ALREADY ego-compensated (object-only —
            static pixels ≈ 0) — score = median ``‖flow‖`` on the static majority. Guarded
            against degenerate all-zero flow by the ``flo_mnorms`` per-frame max-norm
            statistics (a real object-only flow still has a dynamic tail; mnorm median
            ≤ ~3 px ⇒ no signal ⇒ obj excluded).
        Acceptance = the per-probe VOTING rule (``choose_alignment``); no winner ⇒ REJECT
        (all-invalid, the predicted-speed gate takes over, loudly). Diagnostics recorded:
        ``n_flow`` (mnorm count) vs ``n_pose``, the flow/step magnitude ratio (≈0 ⇒
        compensated, ≈1 ⇒ optical, ≈g ⇒ g-frame gap), and mnorm stats. Cached to
        ``flow.align.json`` (version 4) next to the flow memmap."""
        self._ensure_flow_prior()
        cal_path = os.path.join(self.cache_dir, "flow.align.json")
        if os.path.isfile(cal_path):
            try:
                with open(cal_path) as f:
                    saved = json.load(f)
                # Version 4 adds the image-plane rotation hypotheses; older cached
                # verdicts cannot represent a rotation and are recalibrated.
                if int(saved.get("version", 1)) >= 4:
                    if saved.get("rejected"):
                        self._flow_pair = "rejected"
                    elif saved.get("obj"):
                        self._flow_pair = "obj"
                    else:
                        self._flow_pair = (int(saved.get("rot", 0)), int(saved["delta"]),
                                           int(saved["k"]))
                    self._flow_calib_info = saved
                    return
            except Exception:  # noqa: BLE001 — stale/corrupt cache: recalibrate
                pass
        n = self.num_frames
        lo, hi = 2, n - 4
        result: dict = {"version": 4, "cand": {}, "null": None, "probes": 0}
        mn = getattr(self._flow_prior, "_mnorms", None)
        if mn is not None:
            try:
                mags = [float(np.abs(np.asarray(m, dtype=np.float32)).max())
                        for m in mn[:: max(1, len(mn) // 200)]]
                result["mnorm_med"] = round(float(np.median(mags)), 2)
                result["n_flow"] = len(mn)
                result["n_pose"] = n
            except Exception:  # noqa: BLE001
                pass
        include_obj = result.get("mnorm_med", 0.0) > 3.0
        if hi <= lo:
            self._flow_pair = "rejected"
            result["rejected"] = "sequence too short"
        else:
            probes = sorted({int(round(x)) for x in np.linspace(lo, hi,
                                                                self._FLOW_CAL_PROBES)})
            flow_ids = sorted({i - d for i in probes for d in self._FLOW_CAL_DELTAS})
            flow_all, fval_all = self._flow_prior.fetch(flow_ids)
            fmap = {fi: (flow_all[k], bool(fval_all[k])) for k, fi in enumerate(flow_ids)}
            depth, _ = self._depths(probes)
            # pass 1: usable probes + their one-step rigid (null) + flow/step magnitude ratio
            aux, ratios = [], []
            for pi, i in enumerate(probes):
                d_i = depth[pi].float().numpy()
                if (d_i > 0).mean() < 0.1:
                    continue
                j = i + 1
                if not (0 <= j < n):
                    continue
                rig1, rv1 = rigid_flow(d_i, self._K_at(i), self._K_at(j),
                                       self.poses[i].numpy(), self.poses[j].numpy())
                if rv1.mean() < 0.3:      # fraction-based: resolution-independent coverage
                    continue
                null = float(np.median(np.linalg.norm(rig1, axis=-1)[rv1]))
                fl0 = fmap.get(i)
                mag = (float(np.median(np.linalg.norm(fl0[0], axis=-1)[rv1]))
                       if fl0 is not None and fl0[1] else None)
                if mag is not None and null >= 1.5:
                    ratios.append(mag / null)
                aux.append((i, d_i, (rig1, rv1), null, mag))
            # data-driven extra pair-gap: flow ~ g steps long suggests a g-frame pair
            ks = set(self._FLOW_CAL_KS)
            if ratios:
                r_med = float(np.median(ratios))
                result["mag_ratio"] = round(r_med, 2)
                if 2.5 <= r_med <= 8.0:
                    g = int(round(r_med))
                    ks.update((g, -g))
            # pass 2: score every hypothesis per probe. Rotations of each fetched flow
            # frame are cached per flow id (H==W required for rot 1/3 — training is 512²).
            H, W = self.image_shape
            rots = (0, 1, 2, 3) if H == W else (0, 2)
            rot_cache: dict[tuple[int, int], np.ndarray] = {}

            def _rot(fid, r):
                if r == 0:
                    return fmap[fid][0]
                key = (fid, r)
                if key not in rot_cache:
                    rot_cache[key] = rotate_flow(fmap[fid][0], r)
                return rot_cache[key]

            probe_recs = []
            for i, d_i, rig1_pair, null, mag in aux:
                rigids = {1: rig1_pair}
                for kk in ks:
                    if kk == 1:
                        continue
                    j = i + kk
                    if not (0 <= j < n):
                        continue
                    rigids[kk] = rigid_flow(d_i, self._K_at(i), self._K_at(j),
                                            self.poses[i].numpy(), self.poses[j].numpy())
                rec = {"null": null, "res": {}}
                for dd in self._FLOW_CAL_DELTAS:
                    fl = fmap.get(i - dd)
                    if fl is None or not fl[1]:
                        continue
                    for rr in rots:
                        flr = _rot(i - dd, rr)
                        for kk, (rig, rv) in rigids.items():
                            if rv.mean() < 0.3:
                                continue
                            rec["res"][(rr, dd, kk)] = float(
                                np.median(np.linalg.norm(flr - rig, axis=-1)[rv]))
                if include_obj and mag is not None:
                    # "obj": flow already ego-compensated -> statics should read ~0 flow
                    # (magnitude-based, so rotation-invariant — no rot variants needed)
                    rec["res"]["obj"] = mag
                probe_recs.append(rec)
            result["probes"] = len(probe_recs)
            if len(probe_recs) < 3:
                self._flow_pair = "rejected"
                result["rejected"] = (f"only {len(probe_recs)} usable probes "
                                      f"(depth/flow missing)")
            else:
                pick = choose_alignment(probe_recs)
                # diagnostic summary: per-hypothesis (median residual, votes) + per-probe nulls
                all_h = sorted({h for p in probe_recs for h in p["res"]}, key=str)
                summ = {}
                for h in all_h:
                    vals = [p["res"][h] for p in probe_recs if h in p["res"]]
                    vote = sum(1 for p in probe_recs
                               if p["null"] >= 1.5 and h in p["res"]
                               and p["res"][h] < max(0.5 * p["null"], 1.5))
                    key = h if isinstance(h, str) else f"r{h[0]},{h[1]},{h[2]}"
                    summ[key] = [round(float(np.median(vals)), 3), vote]
                result["cand"] = dict(sorted(summ.items(), key=lambda x: (-x[1][1], x[1][0])))
                result["null"] = round(float(np.median([p["null"] for p in probe_recs])), 3)
                result["nulls"] = [round(p["null"], 2) for p in probe_recs]
                if pick is None:
                    self._flow_pair = "rejected"
                    result["rejected"] = "no hypothesis wins enough probe votes vs the null"
                elif pick == "obj":
                    self._flow_pair = "obj"
                    result["obj"] = True
                else:
                    self._flow_pair = pick
                    result["rot"], result["delta"], result["k"] = pick
        self._flow_calib_info = result
        try:
            with open(cal_path, "w") as f:
                json.dump(result, f)
        except Exception:  # noqa: BLE001
            pass
        if self._flow_pair == "rejected":
            tag = f"REJECTED ({result.get('rejected')})"
        elif self._flow_pair == "obj":
            tag = "OBJ (flow is ego-compensated; residual = ||flow||/dt directly)"
        else:
            tag = (f"rot={self._flow_pair[0] * 90}° delta={self._flow_pair[1]} "
                   f"k={self._flow_pair[2]}")
        print(f"[flow_align] {os.path.basename(self.cache_dir)}: {tag}", flush=True)

    def _flow_residuals(self, idx: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        """(S, H, W) float16 residual-flow SPEED (px/s at the training resolution, ego-motion
        compensated) + (S, H, W) bool validity, per frame index.

        Under a CALIBRATED rigid-pair convention (``_calibrate_flow_alignment``): residual
        = ||rotate_flow(flow_prior, rot) − rigid_flow|| — the calibrated image-plane
        rotation (rot90 on real Aria data, see ``flow_priors``) is applied to the fetched
        flow first; flow frame ``i − delta`` has source i and
        encodes motion ``i -> i+k``. Under the **"obj" verdict** (flow already ego-compensated):
        residual = ||flow||/dt directly, with the rigid flow kept only as the per-frame
        trust reference (a frame where the "compensated" flow suddenly reads ~the camera
        step is locally broken -> invalid). The rigid (camera-induced) flow uses the RAW
        METRIC poses of the native partner from the full ``self.poses`` table (the partner
        is generally NOT on the fps-subsampled grid) and the metric depth prior at i —
        never the anchor-scaled copies train_4d makes later. px -> px/s divides by the
        native pair dt so ``flow_motion_thresh`` is comparable across datasets with
        different native fps. A REJECTED calibration returns all-invalid (the predicted-speed
        gate takes over). Lazy/windowed like ``_depths``; numpy on the worker CPU
        (~ms/frame @512²)."""
        H, W = self.image_shape
        res = torch.zeros(len(idx), H, W, dtype=torch.float16)
        val = torch.zeros(len(idx), H, W, dtype=torch.bool)
        if self._flow_pair is None:
            try:
                self._calibrate_flow_alignment()
            except Exception as e:  # noqa: BLE001 — never cost RGB training
                self._flow_pair = "rejected"
                print(f"[flow_align] {os.path.basename(self.cache_dir)}: calibration "
                      f"FAILED ({type(e).__name__}: {e}); flow invalid", flush=True)
        if self._flow_pair == "rejected":
            return res, val
        if self._flow_pair == "obj":
            self._ensure_flow_prior()
            flow, fvalid = self._flow_prior.fetch(list(idx))
            depth, _ = self._depths(idx)
            for k, i in enumerate(idx):
                j = i + 1
                if not bool(fvalid[k]) or not (0 <= j < self.num_frames):
                    continue
                dt = abs(float(self.timestamps[j] - self.timestamps[i]))
                if dt <= 1e-6:
                    continue
                rig, rvalid = rigid_flow(depth[k].float().numpy(), self._K_at(i),
                                         self._K_at(j), self.poses[i].numpy(),
                                         self.poses[j].numpy())
                if not rvalid.any():
                    continue
                mag = np.linalg.norm(flow[k], axis=-1)
                step = float(np.median(np.linalg.norm(rig, axis=-1)[rvalid]))
                # obj-mode per-frame trust: the flow must still LOOK compensated here —
                # a static-majority magnitude at the camera-step scale means this segment
                # is NOT compensated/aligned -> predicted-speed gate for this frame.
                if step >= 1.5 and float(np.median(mag[rvalid])) >= 0.6 * step:
                    continue
                speed = mag / dt
                sane = speed < 6.0e4
                res[k] = torch.from_numpy(np.where(sane, speed, 0.0).astype(np.float16))
                val[k] = torch.from_numpy(rvalid & sane)
            return res, val
        rot, delta, kk = self._flow_pair
        self._ensure_flow_prior()
        flow, fvalid = self._flow_prior.fetch([i - delta for i in idx])  # source-aligned
        depth, _ = self._depths(idx)                   # (S,H,W) float16 metric (0 = invalid)
        for k, i in enumerate(idx):
            j = i + kk                                 # the calibrated encoded partner
            if not bool(fvalid[k]) or not (0 <= j < self.num_frames):
                continue
            dt = abs(float(self.timestamps[j] - self.timestamps[i]))
            if dt <= 1e-6:
                continue
            rig, rvalid = rigid_flow(depth[k].float().numpy(), self._K_at(i), self._K_at(j),
                                     self.poses[i].numpy(), self.poses[j].numpy())
            if not rvalid.any():
                continue
            fl = rotate_flow(flow[k], rot) if rot else flow[k]
            speed = np.linalg.norm(fl - rig, axis=-1) / dt               # px/s
            # PER-FRAME trust gate: long real sequences can be locally inconsistent —
            # clean mid-sequence, but with segments where flow/depth/pose disagree at the
            # camera-step scale. If this frame's STATIC-MAJORITY residual is on the order of
            # its own camera step, the segment is locally misaligned (or the frame is
            # overwhelmingly dynamic — rare, and the conservative call is the same):
            # invalidate the FRAME so the predicted-speed gate takes over there, instead of feeding misaligned masks to the
            # band/decay. Low-motion frames (step below the 1.5 px discrimination floor)
            # cannot be meaningfully misaligned — always trusted.
            null_i = float(np.median(np.linalg.norm(rig, axis=-1)[rvalid])) / dt   # px/s
            med_i = float(np.median(speed[rvalid]))
            if null_i * dt >= 1.5 and med_i >= 0.6 * null_i:
                continue
            # Grazing-z reprojections (z barely above rigid_flow's 1e-6 cutoff) can produce
            # astronomically large rigid flow at a geometrically-"valid" pixel — the fp16
            # cast below would store inf at valid=True and the loss would classify garbage
            # as a mover. Anything beyond the fp16-safe bound is edge-geometry noise:
            # invalidate it (falls back to the predicted-speed gate).
            sane = speed < 6.0e4
            res[k] = torch.from_numpy(np.where(sane, speed, 0.0).astype(np.float16))
            val[k] = torch.from_numpy(rvalid & sane)
        return res, val

    def _images(self, idx: list[int]) -> torch.Tensor:
        H, W = self.image_shape
        out = []
        for i in idx:
            if self.source_resize_mode == "torch_bilinear":
                import cv2

                frame_path = self._frame_path(i)
                arr = cv2.imread(frame_path, cv2.IMREAD_COLOR)
                if arr is None:
                    raise ValueError(f"failed to decode source frame {frame_path}")
                if (arr.shape[1], arr.shape[0]) != self.native_wh:
                    raise ValueError(
                        f"source frame {frame_path} has size "
                        f"{arr.shape[1]}x{arr.shape[0]}, transforms.json says "
                        f"{self.native_wh[0]}x{self.native_wh[1]}"
                    )
                # Normalize to float before resizing: OpenCV's uint8 resize rounds
                # intermediate values.
                arr = arr[..., ::-1].astype(np.float32) / 255.0
                arr = np.ascontiguousarray(arr)
            else:
                with Image.open(self._frame_path(i)) as im:
                    arr = np.asarray(im.convert("RGB").resize((W, H), Image.BILINEAR),
                                     dtype=np.uint8).copy()
                arr = arr.astype(np.float32) / 255.0
            out.append(torch.from_numpy(arr).permute(2, 0, 1))
        images = torch.stack(out)
        if self.source_resize_mode == "torch_bilinear" and images.shape[-2:] != (H, W):
            # Interpolate in [-1, 1] and map back, so the result matches a resize of
            # [-1, 1]-normalized RGB down to fp32 rounding.
            images = torch.nn.functional.interpolate(
                images * 2.0 - 1.0, size=(H, W), mode="bilinear", align_corners=False)
            images = images * 0.5 + 0.5
        return images  # (S,3,H,W)

    def _pack(self, idx: list[int], with_depth: bool = False, with_flow: bool = False) -> dict:
        H, W = self.image_shape
        nw, nh = self.native_wh
        idx_t = torch.tensor(idx)
        K = self.K_native[idx_t].clone()
        K[:, 0, :] *= W / nw
        K[:, 1, :] *= H / nh
        out = {
            "image": self._images(idx),
            "extrinsics_c2w": self.poses[idx_t],
            "intrinsics_px": K,
            "timestamps": self.timestamps[idx_t],
            "index": idx_t,
        }
        if with_depth:
            out["depth"], out["depth_valid"] = self._depths(idx)
        if with_flow:
            out["flow_residual"], out["flow_valid"] = self._flow_residuals(idx)
        return out

    def sample(self, num_input: int, num_target: int, rng: np.random.RandomState | None = None,
               fps: float | None = None, target_mode: str = "disjoint",
               future: dict | None = None) -> dict:
        """``future`` (revisit targets, superset mode only): dict with keys
        {frac, min_s, max_s, prox, dir_deg}. Up to frac*num_target NOVEL in-window target
        slots are replaced by frames AFTER the window (horizon log-uniform in
        [min_s, max_s] seconds) whose camera REVISITS an input viewpoint (position within
        prox world units AND viewing direction within dir_deg of the SAME input). The batch
        then additionally carries target["is_future"]. None disables it."""
        rng = np.random if rng is None else rng
        n = self.num_frames
        # Subsample frames to the target fps (ego-exo4d is ~30fps native; fps=15 -> stride 2).
        # A lower target fps widens the temporal window (more parallax/motion signal); the
        # window then spans ~1.5x num_input subsampled frames so targets are novel-TIME.
        if fps and fps > 0 and n > 1:
            span = float(self.timestamps[-1] - self.timestamps[0])
            native_fps = (n - 1) / span if span > 1e-6 else fps
            stride = max(1, int(round(native_fps / fps)))
        else:
            stride = 1
        grid = list(range(0, n, stride))

        if target_mode == "superset":
            # 4DGT-style: sample a contiguous num_target-frame window; TARGET = the full window
            # (reconstruction of the seen times + interpolation of the in-between), INPUT = an
            # evenly-spaced num_input STRICT subset of it (requires num_input < num_target).
            window = min(len(grid), num_target)
            if num_input >= window:
                raise ValueError(
                    f"superset target_mode needs num_input < window (num_input={num_input}, "
                    f"window={window}=min(len(grid)={len(grid)}, num_target={num_target})); "
                    f"else inputs==targets (trivial self-reconstruction)")
            start = int(rng.randint(0, max(1, len(grid) - window + 1)))
            pool = grid[start:start + window]
            tgt_idx = list(pool)
            in_idx = [pool[int(round(i))] for i in np.linspace(0, len(pool) - 1, num_input)]
            in_set = set(in_idx)
            # Revisit targets: replace novel in-window slots with post-window revisit
            # frames. Horizon is log-uniform per sample so the temporal-gate gradient stays
            # alive at EVERY scale throughout training (a fixed far horizon would sit at
            # exp(-dt^2/2sigma^2) ~ 0 for the trained sigma_t ~ 0.2 s and never climb).
            fut: list[int] = []
            if future is not None and future.get("frac", 0.0) > 0:
                n_want = int(round(future["frac"] * num_target))
                h = float(np.exp(rng.uniform(np.log(future["min_s"]), np.log(future["max_s"]))))
                fut = pick_future_targets(
                    grid[start + window:], float(self.timestamps[pool[-1]]),
                    self.timestamps, self.poses, in_idx, n_want, h,
                    future["prox"], float(np.cos(np.radians(future["dir_deg"]))))
                if fut:
                    novel_slots = [k for k, i in enumerate(tgt_idx) if i not in in_set]
                    fut = fut[:len(novel_slots)]
                    drop = set(rng.choice(novel_slots, size=len(fut), replace=False).tolist())
                    tgt_idx = [i for k, i in enumerate(tgt_idx) if k not in drop] + fut
            tgt = self._pack(tgt_idx, with_depth=self.load_depth)
            # recon (input-time) vs novel-time mask, so the loss can log psnr_recon/psnr_novel and a
            # coasting model (high recon, flat novel) is visible on a long run.
            tgt["is_input"] = torch.tensor([i in in_set for i in tgt_idx], dtype=torch.bool)
            if future is not None and future.get("frac", 0.0) > 0:
                # constant key set across samples (fut may be empty near the sequence end)
                tgt["is_future"] = torch.tensor(
                    [False] * (len(tgt_idx) - len(fut)) + [True] * len(fut), dtype=torch.bool)
            out = {"input": self._pack(in_idx, with_flow=self.load_flow), "target": tgt}
            if self.mono_targets:
                mono = self._mono_group(float(self.timestamps[in_idx[0]]),
                                        float(self.timestamps[in_idx[-1]]), rng)
                if mono is not None:
                    out["mono"] = mono
            return out

        # disjoint (default): targets are held-out novel-TIME frames, excluded from the inputs.
        window = min(len(grid), max(num_input + num_target + 4, int(round(num_input * 1.5))))
        start = int(rng.randint(0, max(1, len(grid) - window + 1)))
        pool = grid[start:start + window]
        in_idx = [pool[round(i)] for i in np.linspace(0, len(pool) - 1, num_input)]
        remaining = [i for i in pool if i not in set(in_idx)]
        if len(remaining) >= num_target:
            bins = np.array_split(np.asarray(remaining), num_target)
            tgt_idx = sorted(int(rng.choice(b)) for b in bins if len(b))
        else:
            tgt_idx = in_idx[:num_target]
        tgt = self._pack(tgt_idx, with_depth=self.load_depth)
        tgt["is_input"] = torch.zeros(len(tgt_idx), dtype=torch.bool)   # disjoint => all novel-time
        out = {"input": self._pack(in_idx, with_flow=self.load_flow), "target": tgt}
        if self.mono_targets:
            mono = self._mono_group(float(self.timestamps[in_idx[0]]),
                                    float(self.timestamps[in_idx[-1]]), rng)
            if mono is not None:
                out["mono"] = mono
        return out


def pick_future_targets(tail_idx: list[int], t_end: float, timestamps: torch.Tensor,
                        poses: torch.Tensor, in_idx: list[int], n_want: int,
                        horizon_s: float, prox: float, dir_cos: float) -> list[int]:
    """Revisit-target selection (pure, CPU-testable). From the post-window grid frames
    ``tail_idx``, keep those within ``horizon_s`` seconds after ``t_end`` whose camera
    REVISITS one of the input viewpoints: position within ``prox`` world units of input i
    AND viewing direction within ``dir_cos`` of THE SAME input i (the direction test uses
    the dot of the two c2w z-axes — convention-free, both cameras share one convention).
    Returns up to ``n_want`` frame indices, evenly spread over the candidates in time,
    ascending. Empty list when nothing qualifies (the sample degrades to pure in-window)."""
    if n_want <= 0 or not tail_idx:
        return []
    tail = torch.as_tensor(tail_idx, dtype=torch.long)
    dt = timestamps[tail].float() - float(t_end)
    ok_t = (dt > 0) & (dt <= horizon_s)
    if not bool(ok_t.any()):
        return []
    tail = tail[ok_t]
    cp = poses[tail][:, :3, 3].float()                              # (M, 3) candidate centers
    cd = poses[tail][:, :3, 2].float()                              # (M, 3) candidate z-axes
    inp = torch.as_tensor(in_idx, dtype=torch.long)
    ip = poses[inp][:, :3, 3].float()                               # (K, 3)
    idir = poses[inp][:, :3, 2].float()
    near = (cp[:, None] - ip[None]).norm(dim=-1) <= prox            # (M, K)
    aligned = (cd[:, None] * idir[None]).sum(-1) >= dir_cos         # (M, K)
    ok = (near & aligned).any(dim=1)
    cand = tail[ok].tolist()
    if len(cand) <= n_want:
        return cand
    sel = np.linspace(0, len(cand) - 1, n_want).round().astype(int)
    return [cand[i] for i in dict.fromkeys(sel.tolist())]


def _select_shard(seqs: list, seed: int, epoch: int, slot: int, n_slots: int) -> list:
    """Choose one worker-slot's sequence list for one epoch.

    With >= n_slots sequences: deterministic shuffle, then ONE disjoint ``[slot::n_slots]``
    stride shard. (Do not also pass the list through ``_shard_and_shuffle``: it already
    slices ``[slot::n_slots]`` internally, and slicing twice leaves most workers with an
    EMPTY shard, which WeightedInterleave then drops, silently skewing the training mix.)

    With fewer sequences than slots (a small dataset in a multi-dataset mix): every worker
    walks ALL sequences in its own per-slot order — a stride shard would be empty on most
    workers, starving the weighted mix.
    """
    items = list(seqs)
    if len(items) >= n_slots:
        random.Random(seed + epoch).shuffle(items)
        return items[slot::n_slots]
    random.Random(seed + 7919 * (slot + 1) + epoch).shuffle(items)
    return items


class Aria4DGTDataset(IterableDataset):
    """Streams input/target splits from a set of aria4dgt-layout sequences (monocular, GT-pose)."""

    def __init__(self, root: str, seq_list: list[str] | None = None, num_input: int = 16,
                 num_target: int = 16, image_shape: tuple[int, int] = (512, 512), fps: float = 10.0,
                 samples_per_seq: int = 64, cache_root: str = "/tmp/aria4dgt_frames", seed: int = 0,
                 target_mode: str = "disjoint", load_depth: bool = False,
                 load_flow: bool = False, fps_set: list[float] | None = None,
                 future: dict | None = None,
                 sequence_allowlist: list[str] | None = None,
                 sequence_subdir: str | None = None,
                 loaded_to_seconds: float = 1e9,
                 relative_time: bool = True,
                 mono_targets: bool = False,
                 mono_shape: tuple[int, int] = (256, 256),
                 mono_per_stream: int = 1,
                 exp_jitter: bool = False,
                 exp_jitter_gain: float = 0.25,
                 exp_jitter_bias: float = 0.05,
                 exp_jitter_gamma: float = 0.15) -> None:
        super().__init__()
        self.root = str(root)
        if sequence_allowlist is not None and seq_list is not None:
            if list(sequence_allowlist) != list(seq_list):
                raise ValueError("sequence_allowlist and seq_list disagree")
        self.strict_allowlist = sequence_allowlist is not None
        selected = sequence_allowlist if sequence_allowlist is not None else seq_list

        subdir = "" if sequence_subdir is None else os.path.normpath(str(sequence_subdir))
        if subdir == ".":
            subdir = ""
        if os.path.isabs(subdir) or subdir == ".." or subdir.startswith(f"..{os.sep}"):
            raise ValueError(f"sequence_subdir must stay inside each sequence: {sequence_subdir!r}")
        self.sequence_subdir = subdir

        if selected is None:
            selected = sorted(
                d for d in os.listdir(self.root)
                if not d.startswith(".") and os.path.isdir(self._sequence_dir(d))
            )
        self.seqs = list(selected)
        if self.strict_allowlist:
            invalid = [name for name in self.seqs if not self._valid_sequence_name(name)]
            if invalid:
                raise ValueError(f"sequence_allowlist entries must be relative paths: {invalid}")
            missing = [name for name in self.seqs if not os.path.isdir(self._sequence_dir(name))]
            if missing:
                raise FileNotFoundError(
                    f"allowlisted sequences missing under {self.root}"
                    f"{f' (subdir={self.sequence_subdir})' if self.sequence_subdir else ''}: "
                    f"{missing}"
                )
        self.num_input = num_input
        self.num_target = num_target
        self.image_shape = tuple(image_shape)
        self.fps = fps
        # Frame-rate randomization: per-sample fps drawn uniformly from this list (repeat
        # an entry to weight it). A sample whose sequence is too short at the drawn fps
        # falls back to max(fps_set) (finest stride = most grid frames). []/None disables it.
        self.fps_set = [float(f) for f in fps_set] if fps_set else []
        # Revisit targets (see Aria4DGTSequence.sample); None disables them.
        self.future = future
        self.samples_per_seq = samples_per_seq
        self.target_mode = target_mode
        self.load_depth = load_depth
        self.load_flow = load_flow
        self.cache_root = cache_root
        self.seed = seed
        self.loaded_to_seconds = float(loaded_to_seconds)
        if self.loaded_to_seconds <= 0:
            raise ValueError(f"loaded_to_seconds must be positive, got {loaded_to_seconds}")
        self.relative_time = bool(relative_time)
        self.mono_targets = bool(mono_targets)
        self.mono_shape = tuple(mono_shape)
        self.mono_per_stream = int(mono_per_stream)
        self.exp_jitter = bool(exp_jitter)
        self.exp_jitter_gain = float(exp_jitter_gain)
        self.exp_jitter_bias = float(exp_jitter_bias)
        self.exp_jitter_gamma = float(exp_jitter_gamma)
        if not (0 <= self.exp_jitter_gain < 1) or self.exp_jitter_bias < 0 \
                or not (0 <= self.exp_jitter_gamma < 1):
            raise ValueError(
                "exposure jitter needs gain/gamma in [0, 1) and bias >= 0, got "
                f"gain={self.exp_jitter_gain}, bias={self.exp_jitter_bias}, "
                f"gamma={self.exp_jitter_gamma}"
            )
        self._cache: dict[str, Aria4DGTSequence] = {}
        # Effective frame-cache root for THIS worker; __iter__ redirects it to a per-slot subdir
        # when sequences are duplicated across workers (see there).
        self._cache_root_slot = cache_root

    @staticmethod
    def _valid_sequence_name(name: str) -> bool:
        path = str(name)
        normalized = os.path.normpath(path)
        return bool(path) and not os.path.isabs(path) \
            and normalized != ".." and not normalized.startswith(f"..{os.sep}")

    def _sequence_dir(self, name: str) -> str:
        base = os.path.join(self.root, str(name))
        return os.path.join(base, self.sequence_subdir) if self.sequence_subdir else base

    def _seq(self, name: str) -> Aria4DGTSequence:
        if name not in self._cache:
            # DyCheck-style layouts use the same view suffix (for example ``0``) for every
            # scene. Namespace those caches by scene so ``apple/0`` and ``spin/0`` cannot
            # both decode into ``0_400x544``. Layouts without a subdir keep the plain cache path.
            cache_root = self._cache_root_slot
            if self.sequence_subdir:
                cache_key = os.path.normpath(str(name)).replace(os.sep, "__")
                cache_root = os.path.join(cache_root, cache_key)
            self._cache[name] = Aria4DGTSequence(
                self._sequence_dir(name), cache_root, self.image_shape,
                load_depth=self.load_depth, load_flow=self.load_flow,
                loaded_to_seconds=self.loaded_to_seconds,
                relative_time=self.relative_time,
                mono_targets=self.mono_targets, mono_shape=self.mono_shape,
                mono_per_stream=self.mono_per_stream)
        return self._cache[name]

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        wid = info.id if info else 0
        nworkers = info.num_workers if info else 1
        rank, world = _dist_rank_world()
        n_slots = max(1, world) * nworkers
        slot = rank * nworkers + wid
        if not self.seqs:
            return
        if len(self.seqs) < n_slots:
            # Duplicated-shard mode: workers share sequences, so give each worker slot its OWN
            # frame-cache subtree. With a shared one, concurrent ffmpeg extractions interleave
            # writes into the same JPGs and _evict rmtree-s a cache another worker is mid-read
            # on -> corrupt/failed reads -> silently skipped sequences + re-extract churn.
            # (Disjoint shards keep sharing self.cache_root: at most one owner per sequence per
            # epoch, and a leftover cache is adopted + evicted by the next epoch's owner.)
            self._cache_root_slot = os.path.join(self.cache_root, f"slot{slot:03d}")
        epoch = 0
        while True:
            shard = _select_shard(self.seqs, self.seed, epoch, slot, n_slots)
            prev = None
            yielded = False
            n_skip_short = 0
            need = (self.num_target if self.target_mode == "superset"
                    else self.num_input + self.num_target) + 4
            for name in shard:
                try:
                    seq = self._seq(name)
                except Exception:
                    if self.strict_allowlist:
                        raise
                    continue
                # Ensure the fps-subsampled grid has enough frames. disjoint needs
                # num_input+num_target DISTINCT frames (else sample() falls back to targets==inputs);
                # superset only needs a num_target-frame window (inputs are a subset of it).
                # With fps_set, admission is checked at max(fps_set) — the per-sample
                # fallback fps below — so an admitted sequence can always produce a sample.
                check_fps = max(self.fps_set) if self.fps_set else self.fps
                if seq.grid_len(check_fps) < need:
                    if self.strict_allowlist:
                        raise ValueError(
                            f"allowlisted sequence {name!r} is too short for "
                            f"'{self.target_mode}' (need {need} grid frames @ fps={check_fps})"
                        )
                    n_skip_short += 1
                    continue
                rng = make_window_sampling_rng(self.seed, rank, wid, epoch, name)
                jitter_rng = make_exposure_jitter_rng(
                    self.seed, rank, wid, epoch, name
                )
                for _ in range(self.samples_per_seq):
                    # A single corrupt/undecodable video (ffmpeg extract or JPG read failure) must
                    # NOT crash the worker -> on a distributed job one failed rank kills the whole
                    # job (JobFailedError). Skip the bad sequence instead.
                    f = self.fps
                    if self.fps_set:
                        f = self.fps_set[int(rng.randint(len(self.fps_set)))]
                        if seq.grid_len(f) < need:
                            f = max(self.fps_set)
                    try:
                        sample = seq.sample(self.num_input, self.num_target, rng, fps=f,
                                            target_mode=self.target_mode, future=self.future)
                    except Exception as e:  # noqa: BLE001
                        if self.strict_allowlist:
                            raise
                        print(f"[aria4dgt] skipping seq {name}: {type(e).__name__}: {e}", flush=True)
                        break
                    if self.exp_jitter:
                        sample = jitter_input_exposure(
                            sample, jitter_rng, self.exp_jitter_gain, self.exp_jitter_bias,
                            self.exp_jitter_gamma
                        )
                    yielded = True
                    yield {**sample, "scene": f"aria4dgt_{name}"}
                # Evict the just-finished seq's extracted frames so /tmp stays bounded (~1 seq per
                # worker on disk). Disjoint shards own their seqs; duplicated-shard workers evict
                # inside their private slot cache dir — either way only this worker's own caches are deleted.
                if prev is not None:
                    self._evict(prev)
                prev = name
            if epoch == 0 and wid == 0 and n_skip_short:
                print(f"[aria4dgt] {self.root}: {n_skip_short}/{len(shard)} seqs too short for "
                      f"'{self.target_mode}' (need {need} grid frames @ fps={self.fps}); using the rest",
                      flush=True)
            if not yielded:
                # Entire shard unusable this epoch (every seq failed/too-short) -> exit cleanly
                # instead of spinning `while True` forever (which would spam + hang the loader).
                return
            epoch += 1

    def _evict(self, name: str) -> None:
        seq = self._cache.pop(name, None)
        if seq is not None and os.path.isdir(seq.cache_dir):
            shutil.rmtree(seq.cache_dir, ignore_errors=True)
