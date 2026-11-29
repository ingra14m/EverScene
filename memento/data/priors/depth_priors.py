# Portions adapted from 4DGT (CC BY-NC 4.0).

"""Decode packed per-frame depth priors.

An aria4dgt-layout stream directory may contain ``depths_v2.mp4`` + ``da2_bboxes.json`` next
to ``videos.mp4``: per-frame monocular depth estimates (e.g. Depth Anything V2, optionally
scale/shift-anchored to a metric depth model) stored as packed point-maps. Neither this
repository nor the 4DGT release distributes or generates these files; produce them with a
depth model of your choice and write them in this format:

* ``depths_v2.mp4`` is NOT a colormap. Each 8-bit RGB frame (HEVC, typically 1000x1000 at a
  constant 20 fps) is a byte-packed camera-space XYZ point-map, min-max normalized per frame:
  ``R = (x - xmin) / (xmax - xmin)``, ``G`` likewise for ``y``, ``B`` for ``z``, all in [0, 1].
* ``da2_bboxes.json`` is a list with one entry per video frame,
  ``[[xmin, ymin, zmin], [xmax, ymax, zmax]]`` in metres.
* Alignment is 1:1 with no offset: depth frame ``i`` <-> ``videos.mp4`` frame ``i`` <->
  ``transforms.json["frames"][i]``, whose ``fx, fy, cx, cy`` give the back-projection rays
  (rescaled if the depth video's resolution differs from the RGB one).
* :func:`decode_depth_frame` de-normalizes with the frame's bbox and turns the point-map into
  a scalar metric depth with 4DGT's angle-weighted ray blend; the result is metric up to video
  quantization.
* An ``adt`` sequence may additionally provide TRUE synthetic GT depth (converted from the
  dataset's ground-truth depth maps) as ``depth_gt/camera-rgb_<ts>.npy`` (float16, metric,
  native resolution), where ``<ts>`` is the frame's ``transforms.json`` timestamp in ns
  (matched within 1 ms). It is preferred where available.

``0`` encodes invalid (the 4DGT mask convention). Depth is NEVER read through the JPG frame
cache (JPG would corrupt the packed xyz) and is nearest-subsampled to the training resolution
(nearest, not bilinear: interpolating depth across occlusion edges invents mid-air points). The
priors are monocular estimates, consistent only up to a per-frame affine transform, which is why
the depth loss is scale-and-shift invariant.

This module is torch-free (numpy + ffmpeg only) so the decode math is unit-testable without a
GPU env; ``aria4dgt`` drives it. Decode is LAZY and WINDOWED (``DepthPriorCache``): an eager
whole-video decode takes tens of minutes on 30k-frame sequences, long enough to stall
distributed ranks into a collective timeout.
"""

import json
import os
import time

import numpy as np

DEPTH_VIDEO = "depths_v2.mp4"
DEPTH_BBOXES = "da2_bboxes.json"
DEPTH_GT_DIR = "depth_gt"

_FP16_MAX_DEPTH = 6.0e4          # clamp so metric depths survive the float16 cache
_GT_MATCH_TOL_NS = 1_000_000     # 1 ms: depth_gt filename ts vs transforms.json frame ts
_RUN_GAP = 32                    # requested frames closer than this decode as ONE ffmpeg run
_SEEK_CHECK_AT = 25              # per-seq self-check frame (skipped on shorter videos)


def ray_grid(K: np.ndarray, h: int, w: int) -> np.ndarray:
    """Pixel-center ray directions (h, w, 3) for intrinsics ``K`` (z-component == 1)."""
    u, v = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    xy1 = np.stack([u + 0.5, v + 0.5, np.ones_like(u)], axis=-1)
    return xy1 @ np.linalg.inv(K).T.astype(np.float32)


def decode_depth_frame(frame_u8: np.ndarray, bbox, K: np.ndarray | None = None,
                       ray: np.ndarray | None = None) -> np.ndarray:
    """Packed-XYZ frame (H, W, 3) uint8 -> metric scalar depth (H, W) float32.

    Port of 4DGT's ``bbox_and_xyz_to_depth``: de-normalize with this
    frame's ``[min_xyz, max_xyz]``, divide by the ray direction per axis, then angle-weighted
    blend the three per-axis depth candidates (pure z near the optical axis, x/y mixed in
    off-axis). Pass a precomputed ``ray`` (from :func:`ray_grid`, possibly pixel-subsampled —
    all ops are per-pixel, so subsampling commutes with decoding) to skip the grid build."""
    bbox = np.asarray(bbox, dtype=np.float32).reshape(2, 3)
    xyz = frame_u8.astype(np.float32) / 255.0 * (bbox[1] - bbox[0]) + bbox[0]
    if ray is None:
        ray = ray_grid(K, *xyz.shape[:2])
    d = xyz / (ray + 1e-8)
    wx = np.clip(np.abs(ray[..., 0]) - 0.2, 0.0, 1.0) / 3.0
    wy = np.clip(np.abs(ray[..., 1]) - 0.2, 0.0, 1.0) / 3.0
    return d[..., 0] * wx + d[..., 1] * wy + d[..., 2] * (1.0 - wx - wy)


def match_depth_gt_files(view_dir: str) -> list[str | None] | None:
    """adt: per-frame ``depth_gt/*.npy`` paths, matched to ``transforms.json`` frames by
    nearest ns timestamp (exact in practice; tolerance 1 ms). None if the dir is absent or
    fewer than 95% of frames match — the caller then falls back to the depth mp4."""
    ddir = os.path.join(view_dir, DEPTH_GT_DIR)
    if not os.path.isdir(ddir):
        return None
    names = sorted(n for n in os.listdir(ddir) if n.endswith(".npy"))
    if not names:
        return None
    try:
        stamps = np.array([int(n.rsplit("_", 1)[1][: -len(".npy")]) for n in names], dtype=np.int64)
    except (ValueError, IndexError):
        return None
    order = np.argsort(stamps)
    stamps = stamps[order]
    names = [names[i] for i in order]
    with open(os.path.join(view_dir, "transforms.json")) as f:
        frames = json.load(f)["frames"]
    want = np.array([int(round(float(fr["timestamp"]))) for fr in frames], dtype=np.int64)
    pos = np.clip(np.searchsorted(stamps, want), 0, len(stamps) - 1)
    prev = np.clip(pos - 1, 0, len(stamps) - 1)
    pick = np.where(np.abs(stamps[prev] - want) <= np.abs(stamps[pos] - want), prev, pos)
    ok = np.abs(stamps[pick] - want) <= _GT_MATCH_TOL_NS
    if ok.mean() < 0.95:
        return None
    return [os.path.join(ddir, names[int(p)]) if o else None for p, o in zip(pick, ok)]


def _clean(dep: np.ndarray) -> np.ndarray:
    """Nonfinite/nonpositive -> 0 (invalid); clamp into float16 range."""
    return np.where(np.isfinite(dep) & (dep > 1e-4),
                    np.minimum(dep, _FP16_MAX_DEPTH), 0.0).astype(np.float16)


def _subsample_idx(h0: int, w0: int, h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    ri = np.round(np.linspace(0, h0 - 1, h)).astype(np.int64)
    ci = np.round(np.linspace(0, w0 - 1, w)).astype(np.int64)
    return ri[:, None], ci[None, :]


def _runs(sorted_idx: list[int], gap: int) -> list[tuple[int, int]]:
    """Group sorted indices into [a, b) spans, bridging gaps <= ``gap`` (dense fill: frames
    between stride-sampled requests are decoded anyway — other windows will want them)."""
    out = []
    start = prev = sorted_idx[0]
    for x in sorted_idx[1:]:
        if x - prev > gap:
            out.append((start, prev + 1))
            start = x
        prev = x
    out.append((start, prev + 1))
    return out


class DepthPriorCache:
    """Lazy, windowed decode of ONE sequence's depth priors into a sparse fp16 memmap.

    ``fetch(idx)`` decodes only the frames a sample actually touches: requested indices are
    grouped into contiguous runs, each run is one ffmpeg accurate input-seek (``-ss`` before
    ``-i``) + short sequential decode, and the ray math runs at the SUBSAMPLED training
    resolution. Results persist in ``depth.npy`` plus a ``depth.done.npy`` bitmap (0 = not
    yet decoded — distinct from decoded-but-invalid zeros in the depth file), so warm fetches
    are pure memmap reads and re-visits across epochs reuse everything. ``open_memmap`` only
    ftruncates, so untouched frames cost no disk. A cold 128-target window costs seconds,
    versus tens of minutes for an eager whole-video decode of a long sequence.

    Frame-index accuracy of the seek relies on exact-CFR pts (these are standard
    ffmpeg-written 20 fps videos). Guards, because a silent shift would poison supervision:
    (a) a one-time per-sequence SELF-CHECK decodes one mid frame both via seek and
    sequentially from 0 and byte-compares — mismatch disables depth for the sequence (loud
    ``status``); (b) a run delivering fewer frames than requested zeroes the tail and warns.
    """

    def __init__(self, view_dir: str, cache_dir: str, num_frames: int, K_native: np.ndarray,
                 native_wh: tuple[int, int], image_shape: tuple[int, int],
                 depth_filename: str = "depth.npy") -> None:
        self.view_dir = view_dir
        self.cache_dir = cache_dir
        self.num_frames = int(num_frames)
        self.image_shape = tuple(image_shape)
        self._K_native = np.asarray(K_native, dtype=np.float32)
        self._native_wh = tuple(native_wh)
        self.depth_path = os.path.join(cache_dir, depth_filename)
        self.done_path = self.depth_path[: -len(".npy")] + ".done.npy"
        self.n_decoded = 0            # frames decoded from the source (tests/eager status)
        self._warned = False
        self.status = self._init()

    # ---- init: cache files + source probe + seek self-check ----
    def _init(self) -> str:
        t0 = time.time()
        os.makedirs(self.cache_dir, exist_ok=True)
        h, w = self.image_shape
        self._broken = False
        self._gt_files = None
        self._bboxes = None
        try:
            fresh = not (os.path.isfile(self.depth_path) and os.path.isfile(self.done_path))
            if not fresh:
                self._depth = np.lib.format.open_memmap(self.depth_path, mode="r+")
                self._done = np.lib.format.open_memmap(self.done_path, mode="r+")
                if self._depth.shape != (self.num_frames, h, w) or self._done.shape != (self.num_frames,):
                    fresh = True          # stale cache from another resolution/config
            if fresh:
                self._depth = np.lib.format.open_memmap(self.depth_path, mode="w+",
                                                        dtype=np.float16, shape=(self.num_frames, h, w))
                self._done = np.lib.format.open_memmap(self.done_path, mode="w+",
                                                       dtype=np.uint8, shape=(self.num_frames,))

            self._gt_files = match_depth_gt_files(self.view_dir)
            if self._gt_files is not None:
                self._grids: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
                matched = 0
                for i in range(self.num_frames):
                    if i >= len(self._gt_files) or self._gt_files[i] is None:
                        self._done[i] = 1                   # no gt for this frame -> invalid
                    else:
                        matched += 1
                return f"{DEPTH_GT_DIR} npy (lazy, {matched}/{self.num_frames} matched)"

            vpath = os.path.join(self.view_dir, DEPTH_VIDEO)
            bpath = os.path.join(self.view_dir, DEPTH_BBOXES)
            if not (os.path.isfile(vpath) and os.path.isfile(bpath)):
                self._broken = True
                self._done[:] = 1
                return f"MISSING ({DEPTH_VIDEO}/{DEPTH_BBOXES} not found); depth zeroed"
            self._video = vpath
            with open(bpath) as f:
                self._bboxes = json.load(f)
            for i in range(min(len(self._bboxes), self.num_frames), self.num_frames):
                self._done[i] = 1                           # no bbox -> cannot denormalize

            import imageio_ffmpeg

            gen = imageio_ffmpeg.read_frames(vpath, pix_fmt="rgb24")
            meta = next(gen)
            gen.close()
            self._w0, self._h0 = meta["size"]
            self._fps = float(meta.get("fps") or 20.0)
            # transforms.json intrinsics are for the native RGB resolution; rescale if the
            # depth stream differs (they match on all verified datasets — cheap insurance).
            K = self._K_native.copy()
            K[:, 0, :] *= self._w0 / float(self._native_wh[0])
            K[:, 1, :] *= self._h0 / float(self._native_wh[1])
            self._K = K
            self._same_k = bool((K == K[0]).all())
            self._ri, self._ci = _subsample_idx(self._h0, self._w0, h, w)
            self._ray = ray_grid(K[0], self._h0, self._w0)[self._ri, self._ci] if self._same_k else None
            check = self._seek_self_check()
            return f"{DEPTH_VIDEO} (lazy, {check}, {self.num_frames} frames, {time.time() - t0:.1f}s init)"
        except Exception as e:  # noqa: BLE001 — auxiliary signal: never cost RGB training
            self._broken = True
            try:
                self._done[:] = 1
            except Exception:  # noqa: BLE001
                pass
            return f"FAILED init ({type(e).__name__}: {e}); depth zeroed"

    def _seek_self_check(self) -> str:
        """Byte-compare one mid frame decoded via accurate-seek vs sequentially from 0.
        Raises (-> FAILED status, depth disabled) on mismatch: a ±1 seek shift would silently
        supervise every window with the wrong frames' depth."""
        if self.num_frames <= _SEEK_CHECK_AT + 3 or len(self._bboxes) <= _SEEK_CHECK_AT + 3:
            return "seek-check skipped"
        import imageio_ffmpeg

        ref = None
        gen = imageio_ffmpeg.read_frames(self._video, pix_fmt="rgb24")
        next(gen)
        try:
            for k, buf in enumerate(gen):
                if k == _SEEK_CHECK_AT:
                    ref = bytes(buf)
                    break
        finally:
            gen.close()
        got = None
        for _, frame in self._iter_span(_SEEK_CHECK_AT, _SEEK_CHECK_AT + 1):
            got = frame.tobytes()
        if ref is None or got is None or ref != got:
            raise RuntimeError(f"seek-check MISMATCH at frame {_SEEK_CHECK_AT} (non-CFR video?)")
        return "seek-check OK"

    def _iter_span(self, a: int, b: int):
        """Yield (index, native uint8 frame) for frames [a, b): ONE ffmpeg accurate input-seek
        (half a frame early — the first delivered pts >= target is frame ``a`` on CFR video)
        + sequential read, capped by -frames:v so ffmpeg stops instead of decoding to EOF."""
        import imageio_ffmpeg

        ip = ["-ss", f"{max(0.0, (a - 0.5) / self._fps):.6f}"] if a > 0 else None
        gen = imageio_ffmpeg.read_frames(self._video, pix_fmt="rgb24", input_params=ip,
                                         output_params=["-frames:v", str(b - a)])
        next(gen)
        try:
            for k, buf in enumerate(gen):
                if k >= b - a:
                    break
                yield a + k, np.frombuffer(buf, dtype=np.uint8).reshape(self._h0, self._w0, 3)
        finally:
            gen.close()

    def _decode_run(self, a: int, b: int) -> None:
        if a >= b:
            return
        n_got = 0
        for i, frame in self._iter_span(a, b):
            ray = self._ray if self._same_k else \
                ray_grid(self._K[i], self._h0, self._w0)[self._ri, self._ci]
            dep = decode_depth_frame(frame[self._ri, self._ci], self._bboxes[i], ray=ray)
            self._depth[i] = _clean(dep)
            self._done[i] = 1
            self.n_decoded += 1
            n_got += 1
        if n_got < b - a:
            for i in range(a + n_got, b):
                self._done[i] = 1                           # short video: tail stays invalid
            if not self._warned:
                self._warned = True
                print(f"[depth_priors] {os.path.basename(self.view_dir)}: video delivered "
                      f"{n_got}/{b - a} frames for span [{a},{b}) — tail zeroed", flush=True)

    def _fetch_gt(self, need: list[int]) -> None:
        for i in need:
            a = np.load(self._gt_files[i]).astype(np.float32)
            if a.shape not in self._grids:
                self._grids[a.shape] = _subsample_idx(*a.shape, *self.image_shape)
            rr, cc = self._grids[a.shape]
            self._depth[i] = _clean(a[rr, cc])
            self._done[i] = 1
            self.n_decoded += 1

    def fetch(self, idx) -> np.ndarray:
        """(S, H, W) float16 depth for the given frame indices, decoding any not yet cached."""
        if not (os.path.isfile(self.depth_path) and os.path.isfile(self.done_path)):
            self.status = self._init()                      # cache evicted underneath us
        ids = [int(i) for i in idx]
        if getattr(self, "_depth", None) is None or getattr(self, "_done", None) is None:
            # Cache files could never be created (ENOSPC / permissions): degrade to
            # all-invalid zeros instead of raising — an AttributeError here would bubble
            # into the loader's per-seq skip and cost RGB training for the whole sequence.
            return np.stack([np.zeros(self.image_shape, np.float16) for _ in ids])
        need = sorted({i for i in ids if 0 <= i < self.num_frames and not self._done[i]})
        if need and not self._broken:
            try:
                if self._gt_files is not None:
                    self._fetch_gt(need)
                else:
                    for a, b in _runs(need, _RUN_GAP):
                        self._decode_run(a, min(b, len(self._bboxes), self.num_frames))
            except Exception as e:  # noqa: BLE001 — zero + warn, keep RGB training alive
                for i in need:
                    self._done[i] = 1
                if not self._warned:
                    self._warned = True
                    print(f"[depth_priors] {os.path.basename(self.view_dir)}: fetch FAILED "
                          f"({type(e).__name__}: {e}); frames zeroed", flush=True)
            self._depth.flush()
            self._done.flush()
        return np.stack([np.asarray(self._depth[i]) if 0 <= i < self.num_frames
                         else np.zeros(self.image_shape, np.float16) for i in ids])


def extract_depth_cache(view_dir: str, out_path: str, num_frames: int, K_native: np.ndarray,
                        native_wh: tuple[int, int], image_shape: tuple[int, int]) -> str:
    """Eagerly decode frames [0, num_frames) through the lazy cache (sanity tools + tests).
    Training must use ``DepthPriorCache`` directly — an eager whole-video decode is far too
    slow on 30k-frame sequences. Returns a one-line status string."""
    t0 = time.time()
    cache = DepthPriorCache(view_dir, os.path.dirname(out_path) or ".", num_frames, K_native,
                            native_wh, image_shape, depth_filename=os.path.basename(out_path))
    if cache._broken:
        return cache.status
    cache.fetch(list(range(num_frames)))
    src = f"{DEPTH_GT_DIR} npy" if cache._gt_files is not None else DEPTH_VIDEO
    return f"{src} ({cache.n_decoded}/{num_frames} frames, {time.time() - t0:.1f}s)"
