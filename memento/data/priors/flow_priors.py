"""Decode packed per-frame optical-flow priors.

An aria4dgt-layout stream directory may contain ``flows.mp4`` + ``flo_mnorms.json`` next to
``videos.mp4``, packed like the depth priors (see ``depth_priors``). Neither this repository
nor the 4DGT release distributes or generates these files; produce them with an optical-flow
model of your choice and write them in this format:

* ``flows.mp4``: each 8-bit RGB frame (same resolution and constant frame rate as the RGB
  stream, typically 1000x1000 at 20 fps) packs one flow field. Both flow components are
  divided by that frame's maximum L2 flow norm ``s`` to [-1, 1] and mapped to [0, 255]
  in channels 0 and 1 (decoded here as ``(u, v)``); channel 2 is unused.
* ``flo_mnorms.json``: a flat list with ONE scalar ``s`` per frame, in pixels at the flow
  video's resolution, so decoding is symmetric: ``uv = c / 255 * 2s - s``. The decoder also
  accepts ``[[umin, vmin], [umax, vmax]]`` and flat ``[min, max]`` entries (synthetic data).
* Values are pixel displacements at the flow video's resolution; ``FlowPriorCache`` rescales
  them to training-resolution pixels.
* ``flows.mp4`` typically has N or N-1 frames for N poses; frames without an ``flo_mnorms``
  entry cannot be de-normalized and are invalid.

The flow↔pose alignment is MEASURED, not assumed. Flow frames encode motion between nearby
frames at the video's NATIVE frame rate, but the exact pairing varies between dataset
generations; the field may be stored in the Aria sensor-native portrait orientation while
RGB, poses and depth are rotated to the rectified landscape frame (such data needs
``rotate_flow(F, 1)``); and some streams store ego-motion-compensated (object-only) flow.
``Aria4DGTSequence._calibrate_flow_alignment`` therefore calibrates, per sequence, the
image-plane rotation, the source offset ``delta`` and the partner offset ``k`` (or the
object-only case) against pose-induced rigid flow on static pixels via
:func:`choose_alignment`. ``tests/data/test_flow_priors.py --seq_dir`` runs the same check on real
sequences.

Torch-free (numpy + ffmpeg), mirroring ``depth_priors``: decode is LAZY and WINDOWED
(``FlowPriorCache``), with ONE deliberate deviation: an EXPLICIT per-frame validity bitmap
(``flow.valid.npy``). DepthPriorCache uses ``value == 0`` as its invalid convention; for flow,
zero is the STATIC mode — the exact signal the covt gate keys on — so a decode failure must
never be readable as "perfectly static" (it would hand garbage regions the persistence push
and the static motion decay).
"""

import json
import os
import time

import numpy as np

try:
    from .depth_priors import _runs, _subsample_idx, ray_grid
except ImportError:  # loaded by path (torch-less test env; the package import pulls in torch)
    import importlib.util as _ilu

    _p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "depth_priors.py")
    _spec = _ilu.spec_from_file_location("depth_priors", _p)
    _dp = _ilu.module_from_spec(_spec)
    _spec.loader.exec_module(_dp)
    _runs, _subsample_idx, ray_grid = _dp._runs, _dp._subsample_idx, _dp.ray_grid

FLOW_VIDEO = "flows.mp4"
FLOW_MNORMS = "flo_mnorms.json"

_RUN_GAP = 32                # requested frames closer than this decode as ONE ffmpeg run
_SEEK_CHECK_AT = 25          # per-seq self-check frame (skipped on shorter videos)
_FP16_MAX = 6.0e4            # clamp so px values survive the float16 cache


def decode_flow_frame(frame_u8: np.ndarray, mnorm) -> np.ndarray:
    """Packed flow frame ``(H, W, 3) uint8`` -> ``(H, W, 2) float32`` (u, v) in the flow
    video's native pixels. ``mnorm`` is this frame's denorm entry from ``flo_mnorms.json``;
    accepted shapes: a single scalar ``s`` (the standard ``flo_mnorms.json`` format — one
    per-frame max-norm; decoded symmetrically over ``[-s, +s]``), ``[[umin, vmin], [umax,
    vmax]]``, or flat ``[min, max]`` (range shared by u and v)."""
    m = np.asarray(mnorm, dtype=np.float32).reshape(-1)
    if m.size == 1:
        # flows.mp4 packing: flo_mnorms is ONE scalar s/frame = that frame's max L2 flow
        # norm; both u,v were divided by s to [-1, 1] before the uint8 pack, so decode
        # symmetrically over [-s, +s].
        s = float(m[0])
        lo = np.array([-s, -s], np.float32)
        hi = np.array([s, s], np.float32)
    else:
        m2 = m.reshape(2, -1)                                  # (2, k): [mins; maxs]
        lo, hi = m2[0], m2[1]
        if lo.size == 1:
            lo, hi = np.repeat(lo, 2), np.repeat(hi, 2)
        lo, hi = lo[:2], hi[:2]
    return frame_u8[..., :2].astype(np.float32) / 255.0 * (hi - lo) + lo


def rigid_flow(depth: np.ndarray, K_a: np.ndarray, K_b: np.ndarray,
               c2w_a: np.ndarray, c2w_b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Camera-induced image flow of the STATIC world from frame a to frame b.

    ``depth``: (h, w) metric z-depth at frame a (0 = invalid). ``K_a``/``K_b``: pixel
    intrinsics AT the (h, w) resolution. ``c2w_a``/``c2w_b``: (4, 4) RAW METRIC camera-to-
    world (OpenCV pinhole; NEVER the anchor-scaled copies — metric depth times a scaled
    relative translation is silently wrong). Pixel centers at
    +0.5, matching ``depth_priors.ray_grid``. Returns ``(flow_uv (h, w, 2) float32,
    valid (h, w) bool)``; invalid pixels (no depth / behind camera b) have flow 0 and
    valid False."""
    h, w = depth.shape
    ray = ray_grid(K_a, h, w)                                  # (h, w, 3), z == 1
    pts_cam = ray * depth[..., None].astype(np.float32)        # z-depth along z==1 rays
    R_a, t_a = c2w_a[:3, :3].astype(np.float32), c2w_a[:3, 3].astype(np.float32)
    R_b, t_b = c2w_b[:3, :3].astype(np.float32), c2w_b[:3, 3].astype(np.float32)
    world = pts_cam @ R_a.T + t_a
    cam_b = (world - t_b) @ R_b                                # == R_b^T @ x, row-vector form
    z = cam_b[..., 2]
    valid = (depth > 0) & (z > 1e-6)
    uvw = cam_b @ K_b.T.astype(np.float32)
    uv = uvw[..., :2] / np.maximum(z, 1e-9)[..., None]
    u0, v0 = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    flow = uv - np.stack([u0 + 0.5, v0 + 0.5], axis=-1)
    flow = np.where(valid[..., None], flow, 0.0).astype(np.float32)
    return flow, valid


def rotate_flow(F: np.ndarray, k: int) -> np.ndarray:
    """Rotate a flow FIELD ``(H, W, 2)`` by ``k``·90° in the image plane: the spatial grid
    rotation (``np.rot90``) PLUS the matching (u, v) vector rotation (for k=1:
    ``(u', v') = (−v, u)``). ``k=1`` is the portrait→landscape alignment for Aria flow
    priors stored in the sensor-native portrait orientation while RGB, poses and depth are
    in the rotated landscape frame.
    Requires H == W for k=1/3 (the training frames are square)."""
    k = k % 4
    if k == 0:
        return F
    G = np.rot90(F, k, axes=(0, 1))
    u, v = G[..., 0], G[..., 1]
    for _ in range(k):
        u, v = -v, u
    return np.stack([u, v], axis=-1).astype(F.dtype, copy=False)


def choose_alignment(probes: list, low_motion_px: float = 1.5, accept_ratio: float = 0.5,
                     min_frac: float = 0.4, low_motion_default=(0, 0, 1)):
    """Pick the flow→pose pairing hypothesis from PER-PROBE residual measurements.

    The flow↔pose alignment differs per dataset, so it is calibrated per sequence. Long real
    sequences can be locally INCONSISTENT (clean mid-sequence, misaligned in some segments),
    so acceptance counts aligned probes instead of pooling one whole-sequence median, which
    the bad segments would dominate.

    ``probes``: ``[{"null": px, "res": {hyp: median-static-residual px}}]`` (``hyp`` is a
    ``(rot, delta, k)`` tuple or ``"obj"``) — one
    entry per usable probe frame; ``null`` is that probe's median one-step rigid magnitude
    (the residual scale of flow≈0/uncorrelated flow).

    Rules:
      * probes with ``null < low_motion_px`` cannot discriminate (and cannot mislead the
        gate) — they are excluded from voting; if ALL probes are low-motion, return
        ``low_motion_default`` (the caller's identity hypothesis);
      * a discriminative probe VOTES for hypothesis h iff its residual under h beats
        ``max(accept_ratio * null, low_motion_px)``;
      * acceptance needs at least ``max(2, ceil(min_frac * n_discriminative))`` votes;
        among hypotheses at (or within 1 of) the max vote count, the winner is the LOWEST
        median residual over its own voting probes — under smooth camera motion a
        Δ-shifted hypothesis also clears the vote bar (its residual is only
        acceleration-scale), and segment asymmetries can even hand it one extra vote, but
        the TRUE pairing sits at the noise floor while shifted ones sit at the
        acceleration scale, so the median separates them; otherwise ``None`` (REJECT →
        the predicted-speed gate takes over)."""
    if not probes:
        return None
    disc = [p for p in probes if p["null"] >= low_motion_px]
    if not disc:
        return low_motion_default
    hyps = set()
    for p in disc:
        hyps.update(p["res"].keys())
    if not hyps:
        return None

    def bar(p):
        return max(accept_ratio * p["null"], low_motion_px)

    def votes(h):
        return sum(1 for p in disc if h in p["res"] and p["res"][h] < bar(p))

    def med_sup(h):        # median residual over the probes that voted for h
        vals = [p["res"][h] for p in disc if h in p["res"] and p["res"][h] < bar(p)]
        return float(np.median(vals)) if vals else float("inf")

    mx = max(votes(h) for h in hyps)
    need = max(2, int(np.ceil(min_frac * len(disc))))
    if mx < need:
        return None
    cands = [h for h in hyps if votes(h) >= max(need, mx - 1)]
    return min(cands, key=med_sup)


def _clean_flow(uv: np.ndarray) -> np.ndarray:
    """Nonfinite -> 0; clamp into float16 range (validity is tracked SEPARATELY — zero flow
    here only ever coexists with valid=1 when the source genuinely decoded)."""
    return np.clip(np.nan_to_num(uv, nan=0.0, posinf=0.0, neginf=0.0),
                   -_FP16_MAX, _FP16_MAX).astype(np.float16)


class FlowPriorCache:
    """Lazy, windowed decode of ONE sequence's ``flows.mp4`` into a sparse fp16 memmap.

    Mirrors ``DepthPriorCache`` (fetch -> contiguous ffmpeg runs -> memmap persist; seek
    self-check; short-video tail handling) with the explicit VALIDITY deviation: three
    files — ``flow.npy`` (N, h, w, 2) float16 in TRAINING-resolution pixels, ``flow.done.npy``
    (decode attempted) and ``flow.valid.npy`` (data trustworthy). ``fetch`` returns the
    per-frame valid bits alongside the values; a consumer must never treat done-but-invalid
    frames as static (zero) flow."""

    def __init__(self, view_dir: str, cache_dir: str, num_frames: int,
                 native_wh: tuple[int, int], image_shape: tuple[int, int],
                 flow_filename: str = "flow.npy") -> None:
        self.view_dir = view_dir
        self.cache_dir = cache_dir
        self.num_frames = int(num_frames)
        self.image_shape = tuple(image_shape)
        self._native_wh = tuple(native_wh)   # RGB native (w, h) — only a fallback identity ref
        self.flow_path = os.path.join(cache_dir, flow_filename)
        base = self.flow_path[: -len(".npy")]
        self.done_path = base + ".done.npy"
        self.valid_path = base + ".valid.npy"
        self.n_decoded = 0
        self._warned = False
        self.status = self._init()

    # ---- init: cache files + source probe + seek self-check ----
    def _init(self) -> str:
        t0 = time.time()
        os.makedirs(self.cache_dir, exist_ok=True)
        h, w = self.image_shape
        self._broken = False
        self._mnorms = None
        try:
            fresh = not (os.path.isfile(self.flow_path) and os.path.isfile(self.done_path)
                         and os.path.isfile(self.valid_path))
            if not fresh:
                self._flow = np.lib.format.open_memmap(self.flow_path, mode="r+")
                self._done = np.lib.format.open_memmap(self.done_path, mode="r+")
                self._valid = np.lib.format.open_memmap(self.valid_path, mode="r+")
                if (self._flow.shape != (self.num_frames, h, w, 2)
                        or self._done.shape != (self.num_frames,)
                        or self._valid.shape != (self.num_frames,)):
                    fresh = True         # stale cache from another resolution/config
            if fresh:
                self._flow = np.lib.format.open_memmap(
                    self.flow_path, mode="w+", dtype=np.float16, shape=(self.num_frames, h, w, 2))
                self._done = np.lib.format.open_memmap(
                    self.done_path, mode="w+", dtype=np.uint8, shape=(self.num_frames,))
                self._valid = np.lib.format.open_memmap(
                    self.valid_path, mode="w+", dtype=np.uint8, shape=(self.num_frames,))

            vpath = os.path.join(self.view_dir, FLOW_VIDEO)
            mpath = os.path.join(self.view_dir, FLOW_MNORMS)
            if not (os.path.isfile(vpath) and os.path.isfile(mpath)):
                self._broken = True
                self._done[:] = 1        # attempted; valid stays 0 everywhere
                return f"MISSING ({FLOW_VIDEO}/{FLOW_MNORMS} not found); flow INVALID"
            self._video = vpath
            with open(mpath) as f:
                self._mnorms = json.load(f)
            # Frames with no mnorm entry (flows.mp4 typically has N or N-1 frames) can never
            # be denormalized -> done, invalid.
            for i in range(min(len(self._mnorms), self.num_frames), self.num_frames):
                self._done[i] = 1

            import imageio_ffmpeg

            gen = imageio_ffmpeg.read_frames(vpath, pix_fmt="rgb24")
            meta = next(gen)
            gen.close()
            self._w0, self._h0 = meta["size"]
            self._fps = float(meta.get("fps") or 20.0)
            self._ri, self._ci = _subsample_idx(self._h0, self._w0, h, w)
            # Flow values are px at the flow video's own resolution -> rescale to training px.
            self._uv_scale = np.array([w / float(self._w0), h / float(self._h0)],
                                      dtype=np.float32)
            check = self._seek_self_check()
            return (f"{FLOW_VIDEO} (lazy, {check}, {self.num_frames} frames, "
                    f"{time.time() - t0:.1f}s init)")
        except Exception as e:  # noqa: BLE001 — auxiliary signal: never cost RGB training
            self._broken = True
            try:
                self._done[:] = 1
            except Exception:  # noqa: BLE001
                pass
            return f"FAILED init ({type(e).__name__}: {e}); flow INVALID"

    def _seek_self_check(self) -> str:
        """Byte-compare one mid frame decoded via accurate-seek vs sequentially from 0 (a ±1
        seek shift would silently pair every flow with the wrong frames' poses)."""
        if self.num_frames <= _SEEK_CHECK_AT + 3 or len(self._mnorms) <= _SEEK_CHECK_AT + 3:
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
        + sequential read, capped by -frames:v (same machinery as DepthPriorCache)."""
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
            uv = decode_flow_frame(frame[self._ri, self._ci], self._mnorms[i])
            self._flow[i] = _clean_flow(uv * self._uv_scale)
            self._done[i] = 1
            self._valid[i] = 1
            self.n_decoded += 1
            n_got += 1
        if n_got < b - a:
            for i in range(a + n_got, b):
                self._done[i] = 1                    # short video: tail stays INVALID
            if not self._warned:
                self._warned = True
                print(f"[flow_priors] {os.path.basename(self.view_dir)}: video delivered "
                      f"{n_got}/{b - a} frames for span [{a},{b}) — tail invalid", flush=True)

    def fetch(self, idx) -> tuple[np.ndarray, np.ndarray]:
        """(S, H, W, 2) float32 training-res pixel flow + (S,) bool per-frame validity for the
        given frame indices, decoding any not yet cached. Invalid frames return zero flow
        AND valid=False — callers must gate on the mask, never on the values."""
        if not (os.path.isfile(self.flow_path) and os.path.isfile(self.done_path)
                and os.path.isfile(self.valid_path)):
            self.status = self._init()               # cache evicted underneath us
        ids = [int(i) for i in idx]
        if getattr(self, "_flow", None) is None or getattr(self, "_done", None) is None:
            # Cache files could never be created (ENOSPC / permissions): degrade to
            # invalid-everywhere instead of raising — an AttributeError here would bubble
            # into the loader's per-seq skip and cost RGB training for the whole sequence.
            h, w = self.image_shape
            return (np.zeros((len(ids), h, w, 2), np.float32),
                    np.zeros(len(ids), dtype=bool))
        need = sorted({i for i in ids if 0 <= i < self.num_frames and not self._done[i]})
        if need and not self._broken:
            try:
                for a, b in _runs(need, _RUN_GAP):
                    self._decode_run(a, min(b, len(self._mnorms), self.num_frames))
            except Exception as e:  # noqa: BLE001 — mark attempted+invalid, keep training alive
                for i in need:
                    self._done[i] = 1
                if not self._warned:
                    self._warned = True
                    print(f"[flow_priors] {os.path.basename(self.view_dir)}: fetch FAILED "
                          f"({type(e).__name__}: {e}); frames invalid", flush=True)
            self._flow.flush()
            self._done.flush()
            self._valid.flush()
        h, w = self.image_shape
        flow = np.stack([np.asarray(self._flow[i], dtype=np.float32)
                         if 0 <= i < self.num_frames else np.zeros((h, w, 2), np.float32)
                         for i in ids])
        valid = np.array([bool(self._valid[i]) if 0 <= i < self.num_frames else False
                          for i in ids])
        return flow, valid
