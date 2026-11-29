"""Streaming inference: single-frame ingest with a per-block KV cache + a persistent,
incrementally-updated 4D Gaussian memory ("anytime anywhere").

The streaming VGGT-Omega encoder and its NVS (Gaussian) head maintain a 4D memory of the
scene at two levels: the encoder state held in ``StreamingCache`` (the KV cache of the anchor
block and the sliding window and, for scene-memory checkpoints, the scene memory: per-block
rings of pooled patch KV from evicted frames) and the 4D Gaussian memory (the persistent
Gaussian set kept by the merge policy: ``GaussianSetManager`` for single-tier merging, a
``HotBuffer`` plus a ``GaussianSetManager`` map under ``hybrid``, and the managers in
``trackfuse.py`` / ``causalfuse.py`` for the other policies).

StreamingEncoder replays the causal training semantics EXACTLY (tests/validate_causal_streaming.py
checks batch-causal == streaming, token for token):
  - init_anchor(frames[:n]): one bidirectional pass among the anchor frames == the training
    anchor block; their (k, v) seed the cache and are pinned (never evicted).
  - step(frame): the new frame attends [anchor | last window-1 cached frames | itself] in
    every inter-frame block — the same context set as training's frame-block-causal mask.
    Keyframes append their (k, v) to the cache; non-keyframes attend-then-discard
    (lingbot-map's skip_append), so cache growth is 1/keyframe_interval.
Order inside the KV context is irrelevant (the inter-frame blocks are rope-free, softmax is
permutation-invariant over keys) — only membership must match the training mask, which it does.

GaussianSetManager owns the 4D Gaussian memory and merges each new frame's Gaussians into it:
  - spawn gating happens UPSTREAM (the driver masks the raw opacity logits by render error
    before magic_filter); dead-on-arrival Gaussians are dropped here by an opacity floor.
  - refresh: existing near-static Gaussians that the new frame CONFIRMS (visible, low render
    error, low speed) get re-anchored to now — position advected to t_now, temporal center
    t := t_now — so persistent static content survives beyond its trained lifespan without
    being re-emitted (the FreeTimeGS lifespan gate would otherwise expire it).
  - prune/archive: temporally expired Gaussians (t_now - t >> sigma_t, unrefreshed) can never
    render a FUTURE query again (t_now only grows) -> moved to a CPU archive (still renderable
    for past-time queries: "anytime") or dropped; a live-set budget keeps render cost bounded.
"""

from collections import deque
from dataclasses import dataclass

import torch

from memento.models.aggregator import empty_feedback, slice_expand_and_flatten
from memento.models.gaussian.gaussians import Gaussians4D

_G_FIELDS = ("means", "scales", "rotations", "opacities", "colors", "t", "cov_t", "ms3", "omega")


def advect_means(means: torch.Tensor, ms3: torch.Tensor, dt: torch.Tensor) -> torch.Tensor:
    """Polynomial position motion, mirroring GaussianRenderer4D._render_view:
    means_t = means + sum_d ms3_d * dt^(d+1). means (N,3), ms3 (N,3*deg), dt (N,)."""
    out = means.clone()
    dtc = dt[:, None]
    for d in range(ms3.shape[-1] // 3):
        out = out + ms3[:, 3 * d:3 * d + 3] * dtc ** (d + 1)
    return out


class StreamingCache:
    """Per inter-frame block: pinned anchor KV + a bounded FIFO of per-frame window KV.

    Evicted special-token retention (``keep_specials``): a frame evicted from the window
    leaves its first ``spec_tokens`` tokens (the camera+register specials for global-type
    blocks; the WHOLE entry for register-type blocks, whose stream is all-specials) behind
    in an append-only list — matching the training mask's third segment (anchor | evicted
    specials | window). ~17 tokens/frame: unbounded but tiny (a 10-minute stream at 15 fps
    is ~150k tokens ≈ one 2-frame window).

    Bounded scene memory (``scene_mem``; layers/scene_memory.py): a frame evicted from the
    window has its PATCH KV pooled to a grid^2 summary, novelty-selected against the pooled
    anchor block + the previously evicted frame, and appended to a per-block RING of at
    most ``tokens`` KV slots (last-M semantics, in-place, O(1)/frame). Global-type blocks
    only. Read separately from ``context`` (the gated read is not part of the main softmax)."""

    def __init__(self, depth: int, window: int, cache_dtype: torch.dtype | None = None,
                 keep_specials: bool = False, scene_mem: dict | None = None) -> None:
        assert window >= 1
        assert not (keep_specials and scene_mem is not None), \
            "scene_mem and keep_specials are mutually exclusive third segments"
        self.window = window
        self.cache_dtype = cache_dtype
        self.keep_specials = keep_specials
        # {"tokens", "grid", "novelty", "pts"}; "grid_hw" is set by the encoder once the
        # image size is known (set_scene_mem_grid_hw).
        self.scene_mem = dict(scene_mem) if scene_mem is not None else None
        self.anchor_k: list[torch.Tensor | None] = [None] * depth
        self.anchor_v: list[torch.Tensor | None] = [None] * depth
        self.win: list[deque] = [deque() for _ in range(depth)]
        self.spec: list[list] = [[] for _ in range(depth)]
        self.mem_k: list[torch.Tensor | None] = [None] * depth
        self.mem_v: list[torch.Tensor | None] = [None] * depth
        self.mem_anchor_ref: list[torch.Tensor | None] = [None] * depth
        self.mem_prev_k: list[torch.Tensor | None] = [None] * depth

    def _cast(self, t: torch.Tensor) -> torch.Tensor:
        return t.to(self.cache_dtype) if self.cache_dtype is not None else t

    def set_scene_mem_grid_hw(self, grid_hw: tuple[int, int]) -> None:
        if self.scene_mem is not None:
            self.scene_mem["grid_hw"] = grid_hw

    def set_anchor(self, idx: int, k: torch.Tensor, v: torch.Tensor,
                   n_anchor: int = 1, scene_mem_ref: bool = False) -> None:
        if self.scene_mem is not None and scene_mem_ref:
            # pooled anchor keys = the standing novelty reference ("what the reader can
            # already see forever"); pooled per frame, exactly as the batch path does —
            # from the PRE-cast keys, so selection is independent of the cache dtype
            # (batch pools fp32 post-LayerNorm keys; pooling a bf16-cast cache would
            # quantise at the same order as the entire centered signal).
            from memento.models.layers.scene_memory import pool_patch_kv
            sm = self.scene_mem
            P = k.shape[2] // n_anchor
            refs = []
            for f in range(n_anchor):
                pk, _ = pool_patch_kv(k[:, :, f * P:(f + 1) * P],
                                      v[:, :, f * P:(f + 1) * P],
                                      sm["pts"], sm["grid_hw"], sm["grid"])
                refs.append(pk)
            self.mem_anchor_ref[idx] = torch.cat(refs, dim=2)
        self.anchor_k[idx] = self._cast(k).contiguous()
        self.anchor_v[idx] = self._cast(v).contiguous()

    def _write_scene_mem(self, idx: int, pk: torch.Tensor, pv: torch.Tensor) -> None:
        """Novelty-select one evicted frame's PRE-CAST pooled summary into the ring.
        Selection runs in fp32 pooled space (identical bytes to the batch path); only
        the stored ring is cast to the cache dtype, like every other cache tensor."""
        from memento.models.layers.scene_memory import novelty_keep_mask
        sm = self.scene_mem
        ref = self.mem_anchor_ref[idx]
        if self.mem_prev_k[idx] is not None:
            ref = (torch.cat([ref, self.mem_prev_k[idx]], dim=2)
                   if ref is not None else self.mem_prev_k[idx])
        keep = novelty_keep_mask(pk, ref, float(sm["novelty"]))
        if float(sm["novelty"]) > 0.0:
            assert pk.shape[0] == 1, "adaptive scene_mem selection requires batch size 1"
            sel_k, sel_v = pk[:, :, keep[0]], pv[:, :, keep[0]]
        else:
            sel_k, sel_v = pk, pv
        # the reference is the FULL pooled frame (pre-selection), matching the batch path
        self.mem_prev_k[idx] = pk
        if sel_k.shape[2] > 0:
            M = int(sm["tokens"])
            sel_k, sel_v = self._cast(sel_k), self._cast(sel_v)
            cur_k, cur_v = self.mem_k[idx], self.mem_v[idx]
            new_k = sel_k if cur_k is None else torch.cat([cur_k, sel_k], dim=2)
            new_v = sel_v if cur_v is None else torch.cat([cur_v, sel_v], dim=2)
            self.mem_k[idx] = new_k[:, :, -M:].contiguous()
            self.mem_v[idx] = new_v[:, :, -M:].contiguous()

    def append(self, idx: int, k: torch.Tensor, v: torch.Tensor, spec_tokens: int = 0,
               scene_mem_write: bool = False) -> None:
        # Scene memory: the pooled summary is computed NOW, from the pre-cast fp32
        # keys/values, and rides the window entry until eviction — so the selection at
        # eviction time is byte-identical to the batch path under ANY cache dtype
        # (pooling a bf16-stored entry at eviction time would put ~1/256 quantisation
        # noise under a ~0.008-wide signal).
        summ = None
        if self.scene_mem is not None and scene_mem_write:
            from memento.models.layers.scene_memory import pool_patch_kv
            sm = self.scene_mem
            summ = pool_patch_kv(k, v, sm["pts"], sm["grid_hw"], sm["grid"])
        self.win[idx].append((self._cast(k).contiguous(), self._cast(v).contiguous(),
                              summ))
        # Serve at most window-1 past frames (the current frame is the window's last slot).
        while len(self.win[idx]) > self.window - 1:
            old_k, old_v, old_summ = self.win[idx].popleft()
            if self.keep_specials and spec_tokens > 0:
                self.spec[idx].append((old_k[:, :, :spec_tokens].contiguous(),
                                       old_v[:, :, :spec_tokens].contiguous()))
            if self.scene_mem is not None and old_summ is not None:
                self._write_scene_mem(idx, *old_summ)

    def memory(self, idx: int) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """The block's scene-memory ring (None while empty / disabled)."""
        return self.mem_k[idx], self.mem_v[idx]

    def context(self, idx: int) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        parts_k, parts_v = [], []
        if self.anchor_k[idx] is not None:
            parts_k.append(self.anchor_k[idx])
            parts_v.append(self.anchor_v[idx])
        for k, v in self.spec[idx]:      # evicted-frame specials (oldest first)
            parts_k.append(k)
            parts_v.append(v)
        for k, v, _ in self.win[idx]:    # (k, v, scene-mem summary | None)
            parts_k.append(k)
            parts_v.append(v)
        if not parts_k:
            return None, None
        return torch.cat(parts_k, dim=2), torch.cat(parts_v, dim=2)


class StreamingEncoder:
    """Frame-by-frame drive of a (trained-causal) Aggregator with a KV cache and, for
    scene-memory checkpoints, the bounded scene memory (token memory) of evicted frames.

    Returns per call the same contract as ``Aggregator.forward``: a per-block list with
    ``(B, S, P, 2C)`` concat[frame_tokens, inter_frame_tokens] at the cached layer indices
    (None elsewhere), ready for the dense/gs heads.
    """

    def __init__(self, aggregator, window: int = 56, keyframe_interval: int = 1,
                 cache_dtype: torch.dtype | None = None,
                 keep_specials: bool = False) -> None:
        """keep_specials (evicted special-token retention): MUST match the checkpoint's
        training (causal_keep_specials) — the mask membership is part of the learned function.

        Bounded scene memory: derived from the AGGREGATOR itself (scene_mem_gate +
        scene_mem_* attrs) — the checkpoint's architecture is the single source of
        truth, so an encoder cannot silently run a scene-mem checkpoint without its
        memory."""
        self.agg = aggregator
        self.window = window
        self.keyframe_interval = keyframe_interval
        self.keep_specials = keep_specials
        self._cache_dtype = cache_dtype
        scene_mem = None
        if getattr(aggregator, "scene_mem_gate", None) is not None:
            assert not keep_specials, \
                "scene_mem and keep_specials are mutually exclusive third segments"
            scene_mem = {"tokens": aggregator.scene_mem_tokens,
                         "grid": aggregator.scene_mem_grid,
                         "novelty": aggregator.scene_mem_novelty,
                         "pts": aggregator.patch_token_start}
        self.cache = StreamingCache(aggregator.depth, window, cache_dtype,
                                    keep_specials=keep_specials, scene_mem=scene_mem)
        self.frames_seen = 0          # total frames ingested (anchor included)
        self.steps_since_anchor = 0   # keyframe phase counter
        self._rope = None
        self._rope_hw = None

    def reset(self) -> None:
        """Discard the stream and its caches while preserving encoder configuration."""
        self.__init__(self.agg, window=self.window, keyframe_interval=self.keyframe_interval,
                      cache_dtype=self._cache_dtype, keep_specials=self.keep_specials)

    # ---- shared plumbing (mirrors Aggregator.forward exactly) ----

    def _embed(self, images: torch.Tensor, first_frame: bool,
               feedback: torch.Tensor | None = None):
        agg = self.agg
        B, S, C_in, H, W = images.shape
        x = (images - agg._resnet_mean) / agg._resnet_std
        x = x.view(B * S, C_in, H, W)
        frozen = not next(agg.patch_embed.parameters()).requires_grad
        if frozen:
            with torch.no_grad():
                patch_tokens = agg.patch_embed(x)
        else:  # follow the ambient grad mode (inference drivers run everything under no_grad)
            patch_tokens = agg.patch_embed(x)
        if isinstance(patch_tokens, dict):
            patch_tokens = patch_tokens["x_norm_patchtokens"]
        # Render feedback (mirrors Aggregator.forward): a feedback-trained ckpt ALWAYS gets a
        # feedback input — the empty-map default when the caller has nothing rendered
        # (anchor init / cold start), the real [render, err, alpha] of the incoming frame
        # otherwise (the driver already computes it for the pred-PSNR metric).
        if getattr(agg, "feedback_embed", None) is not None:
            if feedback is None:
                feedback = empty_feedback(images)
            fb = feedback.reshape(B * S, feedback.shape[2], H, W)
            patch_tokens = patch_tokens + agg.feedback_embed(fb.to(patch_tokens.dtype))
        if first_frame:
            cam = slice_expand_and_flatten(agg.camera_token, B, S)
            reg = slice_expand_and_flatten(agg.register_token, B, S)
        else:
            # Every non-first frame uses the "rest" (index-1) token, matching
            # slice_expand_and_flatten's convention for frames >= 1.
            cam = agg.camera_token[:, 1].expand(B * S, -1, -1)
            reg = agg.register_token[:, 1].expand(B * S, -1, -1)
        tokens = torch.cat([cam, reg, patch_tokens], dim=1)      # (B*S, P, C)
        if self._rope is None or self._rope_hw != (H, W):
            with torch.no_grad():
                sin, cos = agg.rope_embed(H=H // agg.patch_size, W=W // agg.patch_size)
            self._rope = (sin.to(device=tokens.device, dtype=torch.float32),
                          cos.to(device=tokens.device, dtype=torch.float32))
            self._rope_hw = (H, W)
            self.cache.set_scene_mem_grid_hw((H // agg.patch_size, W // agg.patch_size))
        return tokens, B, S

    def _run_blocks(self, tokens: torch.Tensor, B: int, S: int, append_kv: bool):
        """Alternating frame/inter-frame blocks over S frames' tokens, attending the cache in
        every inter-frame block. S>1 only for the anchor init (bidirectional among the S frames,
        empty cache). Returns the aggregator-contract output list."""
        agg = self.agg
        P = tokens.shape[1]
        C = tokens.shape[2]
        pts = agg.patch_token_start
        outputs = []
        for block_idx in range(agg.depth):
            tokens = agg.frame_blocks[block_idx](tokens, self._rope)          # (B*S, P, C)
            frame_tokens = tokens.view(B, S, P, C)
            attn_type = agg.inter_frame_attention_types[block_idx]
            k_ctx, v_ctx = self.cache.context(block_idx)
            if attn_type == "global":
                # scene memory: read the block's bounded ring through the zero-init gate
                # (empty ring / disabled -> no memory read).
                k_mem, v_mem = self.cache.memory(block_idx)
                mem_gate = (agg.scene_mem_gate[block_idx]
                            if getattr(agg, "scene_mem_gate", None) is not None else None)
                mem_adapt = None
                if getattr(agg, "scene_mem_adapt_k", None) is not None:
                    mem_adapt = (agg.scene_mem_adapt_k[block_idx],
                                 agg.scene_mem_adapt_v[block_idx])
                flat = tokens.view(B, S * P, C)
                flat, k_new, v_new = agg.inter_frame_blocks[block_idx].forward_streaming(
                    flat, k_ctx, v_ctx, k_mem=k_mem, v_mem=v_mem, mem_gate=mem_gate,
                    mem_adapt=mem_adapt)
                tokens = flat.view(B, S, P, C)
            elif attn_type == "register":
                t4 = tokens.view(B, S, P, C)
                specials = t4[:, :, :pts].reshape(B, S * pts, C)
                patches = t4[:, :, pts:]
                specials, k_new, v_new = agg.inter_frame_blocks[block_idx].forward_streaming(
                    specials, k_ctx, v_ctx)
                tokens = torch.cat([specials.view(B, S, pts, C), patches], dim=2)
            else:
                raise ValueError(f"Unknown inter-frame attention type: {attn_type}")
            if append_kv:
                if self.frames_seen == 0:   # anchor init: kept permanently, never evicted
                    self.cache.set_anchor(block_idx, k_new, v_new, n_anchor=S,
                                          scene_mem_ref=(attn_type == "global"))
                else:
                    # keep_specials retention on eviction: global blocks keep the
                    # specials slice (first pts tokens of the frame); register blocks'
                    # stream IS all-specials -> retain the whole entry (== the training
                    # mask's unbounded window over the specials stream).
                    # scene_mem: eviction writes the pooled patch summary (global only).
                    spec_tokens = 0
                    if self.keep_specials:
                        spec_tokens = pts if attn_type == "global" else k_new.shape[2]
                    self.cache.append(block_idx, k_new, v_new, spec_tokens=spec_tokens,
                                      scene_mem_write=(attn_type == "global"))
            if block_idx in agg.cached_layer_indices:
                outputs.append(torch.cat([frame_tokens, tokens.view(B, S, P, C)], dim=-1))
            else:
                outputs.append(None)
            tokens = tokens.reshape(B * S, P, C)
        return outputs

    # ---- public API ----

    def init_anchor(self, images: torch.Tensor, feedback: torch.Tensor | None = None):
        """images (B, n_anchor, 3, H, W): joint bidirectional pass among the anchor frames
        (== the training anchor block); their KV seeds the pinned anchor cache. feedback is
        normally None here (anchor = empty map, matching training)."""
        assert self.frames_seen == 0, "init_anchor must be the first call (fresh cache)"
        tokens, B, S = self._embed(images, first_frame=True, feedback=feedback)
        outputs = self._run_blocks(tokens, B, S, append_kv=True)
        self.frames_seen = S
        return outputs, self.agg.patch_token_start

    def step(self, image: torch.Tensor, feedback: torch.Tensor | None = None):
        """image (B, 1, 3, H, W): ingest one frame; attends anchor + window + self. feedback
        (B, 1, 5, H, W) = [render, err, alpha] of THIS frame from the persistent set
        (render-feedback ckpts; None -> empty-map default). Returns (outputs,
        patch_token_start, is_keyframe)."""
        assert self.frames_seen > 0, "call init_anchor first"
        is_keyframe = (self.keyframe_interval <= 1) or \
            (self.steps_since_anchor % self.keyframe_interval == 0)
        tokens, B, S = self._embed(image, first_frame=False, feedback=feedback)
        outputs = self._run_blocks(tokens, B, S, append_kv=is_keyframe)
        self.frames_seen += 1
        self.steps_since_anchor += 1
        return outputs, self.agg.patch_token_start, is_keyframe


def fields_to_gaussians(fields: dict) -> Gaussians4D:
    """Per-frame field dict (N, ...) -> renderable Gaussians4D (batch dim added)."""
    return Gaussians4D(**{f: fields[f][None] for f in _G_FIELDS})


def gate_by_projection(fields: dict, w2c: torch.Tensor, K_px: torch.Tensor,
                       keep_map: torch.Tensor, hw: tuple[int, int]) -> dict:
    """Age-out spawn gating (two-tier streaming): emissions are PIXEL-ALIGNED — each
    Gaussian's mean at its emission time unprojects from its source pixel — so projecting
    the means with the frame's OWN camera recovers the source pixel exactly (no advection:
    the means are evaluated at the frame's own timestamp). Keep the Gaussians whose pixel
    falls where ``keep_map`` (H, W, bool) is True (= the map failed to explain it with K
    frames of hindsight); drop the rest — they were only ever needed for the hot tier's
    per-frame quality, which their frame already delivered."""
    h, w = hw
    mu = fields["means"]
    cam = mu @ w2c[:3, :3].T + w2c[:3, 3]
    z = cam[:, 2].clamp_min(1e-6)
    u = (cam[:, 0] * K_px[0, 0] / z + K_px[0, 2]).round().long().clamp(0, w - 1)
    v = (cam[:, 1] * K_px[1, 1] / z + K_px[1, 2]).round().long().clamp(0, h - 1)
    keep = keep_map[v, u]
    return {f: t[keep] for f, t in fields.items()}


class HotBuffer:
    """Two-tier streaming, HOT tier: FIFO of the last K frames' FULL, ungated emissions +
    their observation meta.

    The design splits two jobs between the tiers:
      - HOT owns per-frame render quality. Within the buffer, deployment matches the
        TRAINING semantics exactly — a view is rendered from the complete emissions of the
        recent frames (no spawn gating, no merge losses): the quality of the no-merge
        (`none`) mode, but bounded at K frames (K x 65k Gaussians).
      - The persistent MAP (GaussianSetManager; with the hot buffer it forms the 4D Gaussian
        memory) owns everything
        OLDER. A frame's emissions are merged into it only when the frame AGES OUT of the
        buffer — the merge then has K frames of hindsight about what the map still fails
        to explain (gate_by_projection on the map's own render error at the aged frame's
        view), instead of gating at arrival, which leaves holes that only become visible a
        few frames later.
    Rendering composites the tiers (hot in front, map fills the rest):
        composite = hot + (1 - alpha_hot) * (map - bg)     [premultiplied algebra, shared bg]
    """

    def __init__(self, max_frames: int) -> None:
        assert max_frames >= 1
        self.max_frames = max_frames
        self.frames: deque = deque()

    @property
    def num_live(self) -> int:
        return sum(fr["fields"]["means"].shape[0] for fr in self.frames)

    def push(self, new_g: Gaussians4D, image: torch.Tensor, c2w: torch.Tensor,
             K_px: torch.Tensor, t: float, aux: dict | None = None) -> dict | None:
        """Store one frame's full emission (batch dim 1) + the observation meta the
        age-out merge will need (image for the hindsight error map, camera, timestamp).
        Returns the aged-out frame dict once the buffer exceeds K, else None.
        aux: optional side tensors riding with the frame (e.g. the per-Gaussian
        backbone features the CausalFuse merge pools at age-out); snapshot() ignores it."""
        fields = {f: getattr(new_g, f)[0] for f in _G_FIELDS}
        entry = {"fields": fields, "image": image, "c2w": c2w,
                 "K_px": K_px, "t": float(t)}
        if aux is not None:
            entry["aux"] = aux
        self.frames.append(entry)
        if len(self.frames) > self.max_frames:
            return self.frames.popleft()
        return None

    def snapshot(self) -> Gaussians4D | None:
        """All hot Gaussians as one renderable set (None while empty — first frames)."""
        if not self.frames:
            return None
        cat = {f: torch.cat([fr["fields"][f] for fr in self.frames]) for f in _G_FIELDS}
        return fields_to_gaussians(cat)


def micro_opt_map(manager: "GaussianSetManager", renderer, views: list[dict], iters: int,
                  lr: float, hw: tuple[int, int], means_lr: float = 0.0,
                  lambda_dssim: float = 0.2, track_grad: bool = False,
                  grad_decay: float = 0.5) -> dict:
    """Test-time map refinement: 3DGStream-style per-frame MICRO-OPTIMIZATION of the
    persistent map.

    3DGStream's evidence: warm-started per-frame optimization converges in O(100) iters;
    our warm start is a 1B feed-forward emission, so O(10) suffices. Their multi-camera
    rig becomes our HOT WINDOW: ``views`` = the buffered frames' observations
    ({image (3,H,W), c2w (4,4), intr_norm (1,3,3), t float}) — a pseudo multi-view rig
    along the trajectory, which is what makes MONOCULAR per-frame optimization
    well-posed. Loss (their recipe): (1-λ)·L1 + λ·(1-SSIM), one view per iter
    (round-robin), Adam eps 1e-15.

    Two deliberate departures:
    - Only {colors, opacities} optimize (logit space; geometry frozen unless
      ``means_lr`` > 0) — appearance is the main gap of the persistent map; monocular
      geometry moves are the risk.
    - The loss is MASKED to the map's own claim (render alpha > 0.5, via
      ``where(mask, pred, gt)`` so SSIM windows stay sane): the map is polished on
      content it represents, never pushed to absorb what the hot tier explains — the
      absorb-the-movers failure a naive photometric loss would cause.

    track_grad: accumulate per-Gaussian positional-gradient norms into the manager's
    ``grad_accum`` aux (EMA with ``grad_decay``) — 3DGStream's Stage-2 spawn signal
    ("the optimizer pulls existing Gaussians toward unexplained content; the gradient is
    the tell"), consumed by the age-out gate. Returns {"opt_loss", "opt_iters"}."""
    g = manager.g
    if g is None or manager.num_live == 0 or iters <= 0 or not views:
        return {}
    from memento.training.losses import (  # lazy: keeps inference imports light
        _gaussian_window,
        ssim,
    )
    dev = g["means"].device
    col_logit = torch.logit(g["colors"].clamp(1e-4, 1 - 1e-4)).detach().requires_grad_(True)
    op_logit = torch.logit(g["opacities"].clamp(1e-4, 1 - 1e-4)).detach().requires_grad_(True)
    means = g["means"].detach().clone()
    need_mean_grad = track_grad or means_lr > 0.0
    if need_mean_grad:
        means.requires_grad_(True)
    groups = [{"params": [col_logit, op_logit], "lr": lr}]
    if means_lr > 0.0:
        groups.append({"params": [means], "lr": means_lr})
    optim = torch.optim.Adam(groups, eps=1e-15)
    window = _gaussian_window(11, 1.5).to(dev) if lambda_dssim > 0 else None
    grad_accum = torch.zeros(manager.num_live, device=dev)
    last = 0.0
    with torch.enable_grad():
        for it in range(iters):
            vw = views[it % len(views)]
            gs = Gaussians4D(
                means=means[None], scales=g["scales"][None], rotations=g["rotations"][None],
                opacities=torch.sigmoid(op_logit)[None], colors=torch.sigmoid(col_logit)[None],
                t=g["t"][None], cov_t=g["cov_t"][None], ms3=g["ms3"][None],
                omega=g["omega"][None])
            out = renderer(gs, vw["c2w"][None, None], vw["intr_norm"],
                           torch.as_tensor([[vw["t"]]], device=dev, dtype=torch.float32), hw)
            pred = out["color"][0, 0].clamp(0, 1)
            alpha = out["alpha"][0, 0, 0]
            mask = (alpha > 0.5).detach()
            if not bool(mask.any()):
                continue
            gtv = vw["image"]
            pred_m = torch.where(mask[None], pred, gtv)
            loss = (1.0 - lambda_dssim) * (pred_m - gtv).abs().mean()
            if window is not None:
                loss = loss + lambda_dssim * (1.0 - ssim(pred_m[None], gtv[None], window))
            optim.zero_grad(set_to_none=True)
            loss.backward()
            if need_mean_grad and means.grad is not None:
                grad_accum += means.grad.detach().norm(dim=-1)
                if means_lr == 0.0:
                    means.grad = None      # tracked as a signal, never stepped
            optim.step()
            last = float(loss.detach())
    with torch.no_grad():
        g["colors"] = torch.sigmoid(col_logit).detach()
        g["opacities"] = torch.sigmoid(op_logit).detach()
        if means_lr > 0.0:
            g["means"] = means.detach()
        if track_grad and "grad_accum" in g:
            g["grad_accum"] = grad_decay * g["grad_accum"] + grad_accum
    return {"opt_loss": last, "opt_iters": iters}


@dataclass
class MergeStats:
    n_spawned: int = 0
    n_dropped_doa: int = 0
    n_refreshed: int = 0
    n_expired: int = 0
    n_budget_evicted: int = 0
    n_contradicted: int = 0
    n_demoted: int = 0
    n_superseded: int = 0
    n_demote_dropped: int = 0


class GaussianSetManager:
    """Persistent 4D Gaussian set with append / refresh / prune-archive merge semantics: the
    4D Gaussian memory under single-tier merging, its map tier under ``hybrid``."""

    def __init__(self, max_live: int = 4_000_000, opacity_floor: float = 1e-3,
                 refresh_err_thresh: float = 0.10, refresh_speed_thresh: float = 0.05,
                 expiry_sigma: float = 2.45, archive: bool = True,
                 renew_mult: float = 1.0, renew_cap: float = 600.0,
                 contradict_err_thresh: float = 0.0, contradict_warmup: int = 5,
                 renew_zero_motion: bool = True, refresh_disp_cap: float = 0.1,
                 occl_margin: float = 0.1, demote_floor: float = 0.3,
                 color_ema: float = 0.0, renew_probation: int = 0,
                 demote_drop: bool = False, supersede_err_thresh: float = 0.0) -> None:
        """expiry_sigma 2.45 == the renderer's 0.05 marginal threshold: a Gaussian older than
        2.45 sigma_t (and not refreshed) can never pass the temporal gate for future queries.
        ``max_live`` caps the live set (the strongest by opacity x temporal aliveness are
        kept), ``opacity_floor`` drops dead-on-arrival Gaussians at append, and
        ``archive=True`` moves expired/removed Gaussians to a CPU archive (still renderable
        for past-time queries) instead of dropping them.

        Refresh: a visible, unoccluded near-static Gaussian (deg-0 speed <
        ``refresh_speed_thresh``) whose 3x3-min render error is below ``refresh_err_thresh``
        is CONFIRMED and re-anchored to the current time (see ``refresh``, which also
        documents ``refresh_disp_cap`` and ``occl_margin``).

        Confirmation-based lifespan renewal: the trained sigma_t is ~0.2 s — the
        batch-sharpness optimum, too short to serve as a persistence horizon. Persistence is
        therefore owned HERE: every time the current frame CONFIRMS a near-static Gaussian,
        its sigma_t is multiplied by ``renew_mult`` (capped at ``renew_cap`` seconds) — trust
        compounds with confirmations (with renew_mult=2, 0.15 s grows past 60 s in ~9
        confirmed frames), so confirmed content survives look-aways and is ALIVE at
        revisits/past queries, while never-confirmed content keeps the short trained
        lifespan and expires. ``renew_mult=1`` (default) disables renewal;
        ``renew_zero_motion`` zeroes a renewed Gaussian's motion polynomial.

        Safety valves for renewed lifespans:
        - ``contradict_err_thresh > 0`` (after ``contradict_warmup`` gated frames) EXPIRES
          (archives) a currently-alive near-static Gaussian whose reprojection error exceeds
          the threshold — a renewed Gaussian that the scene now contradicts must not ghost
          for its extended lifetime;
        - trust demotion (active when ``renew_mult > 1`` and ``demote_floor > 0``): a
          visible near-static Gaussian that is NOT confirmed loses one renewal step
          (sigma_t / renew_mult, floored at ``demote_floor`` seconds).

        Set-cleanliness options (all off by default). Demotion alone cannot keep the set
        clean: a dying Gaussian still RENDERS as noise until it expires, stale appearance
        accumulates, and wrong-old + right-new content stack. Four independent mechanisms:
        - ``color_ema > 0``: a CONFIRMED static's color is EMA-blended toward the observed
          pixel (driver passes ``obs_img``, exposure-canonicalized) — the map TRACKS slow
          appearance drift instead of letting stale colors climb the error ladder into
          demotion/contradiction (a salt-and-pepper source);
        - ``renew_probation K``: renewal (sigma_t growth + motion zeroing) requires >= K
          cumulative confirmations — a mover that is instantaneously slow is not frozen
          mid-air into a long-lived ghost on its FIRST confirmation (re-anchoring still
          happens from the first confirm);
        - ``demote_drop``: a demoted Gaussian whose next step would hit ``demote_floor``
          is archived IMMEDIATELY (drop, not shrink) — it has lost every renewal it ever
          earned and re-earned none; letting it render while its floor lifespan runs out
          leaves residual noise;
        - ``supersede_err_thresh > 0``: REPLACE, don't stack — an alive, FRONT-SURFACE
          (depth-matched), unconfirmed Gaussian whose 3x3-min error exceeds this bar sits
          in a pixel the driver is re-spawning anyway; it is archived so the new emission
          replaces it, instead of wrong-old and right-new Gaussians stacking (torn/ghosted
          movers)."""
        self.max_live = max_live
        self.opacity_floor = opacity_floor
        self.refresh_err_thresh = refresh_err_thresh
        self.refresh_speed_thresh = refresh_speed_thresh
        self.expiry_sigma = expiry_sigma
        self.archive_enabled = archive
        self.renew_mult = renew_mult
        self.renew_cap = renew_cap
        self.contradict_err_thresh = contradict_err_thresh
        self.contradict_warmup = contradict_warmup
        self.renew_zero_motion = renew_zero_motion
        self.refresh_disp_cap = refresh_disp_cap
        self.occl_margin = occl_margin
        self.demote_floor = demote_floor
        self.color_ema = color_ema
        self.renew_probation = renew_probation
        self.demote_drop = demote_drop
        self.supersede_err_thresh = supersede_err_thresh
        self._gated_steps = 0
        self.g: dict[str, torch.Tensor] | None = None
        self.archive: list[dict[str, torch.Tensor]] = []

    @property
    def num_live(self) -> int:
        return 0 if self.g is None else self.g["means"].shape[0]

    @property
    def num_archived(self) -> int:
        return sum(a["means"].shape[0] for a in self.archive)

    def _select(self, keep: torch.Tensor) -> None:
        self.g = {f: t[keep] for f, t in self.g.items()}

    def snapshot(self, include_archive: bool = False) -> Gaussians4D:
        """Live set as renderable Gaussians4D. include_archive=True additionally merges the
        CPU-archived (temporally expired) Gaussians back in — required for PAST-time queries
        ("anytime" playback); expired entries are invisible at current/future times anyway."""
        assert self.g is not None and self.num_live > 0, "empty Gaussian set"
        if not (include_archive and self.archive):
            # _G_FIELDS only: self.g also carries aux per-Gaussian state (confirms).
            return Gaussians4D(**{f: self.g[f][None] for f in _G_FIELDS})
        dev = self.g["means"].device
        merged = {f: torch.cat([*(a[f].to(dev) for a in self.archive), self.g[f]])
                  for f in _G_FIELDS}
        return Gaussians4D(**{f: t[None] for f, t in merged.items()})

    def append(self, new_g: Gaussians4D, min_sigma: float = 0.0) -> int:
        """Append a predictor output (batch dim 1), dropping dead-on-arrival Gaussians
        (opacity <= floor — includes spawn-gated pixels whose logits were masked to -1e4).

        min_sigma (two-tier age-out entry): clamp the appended sigma_t up to this floor
        (seconds). Content merged at age-out is already ~K/fps old; with the trained
        sigma_t ~0.2 s it would be PAST expiry before its first confirmation chance. The
        floor is the entry trust that surviving K frames of hindsight earns ("the map
        demonstrably lacks this"); from there lifespan renewal grows it on confirmation and
        demotion/contradiction reclaim it if the scene disagrees. 0 = off."""
        new = {f: getattr(new_g, f)[0] for f in _G_FIELDS}
        alive = new["opacities"] > self.opacity_floor
        new = {f: t[alive] for f, t in new.items()}
        n = new["means"].shape[0]
        if n == 0:
            return 0
        if min_sigma > 0.0:
            new["cov_t"] = new["cov_t"].clamp_min(min_sigma ** 2)
        # aux state: cumulative confirmation count (drives renew_probation) + the
        # micro_opt_map positional-gradient accumulator (3DGStream's densification-stats
        # signal); both ride through _select / budget-eviction because those iterate
        # self.g generically. snapshot()/archive filter back to _G_FIELDS.
        new["confirms"] = torch.zeros(n, device=new["means"].device, dtype=torch.float32)
        new["grad_accum"] = torch.zeros(n, device=new["means"].device, dtype=torch.float32)
        self.g = new if self.g is None else {f: torch.cat([self.g[f], new[f]]) for f in self.g}
        return n

    def refresh(self, t_now: float, w2c: torch.Tensor, K_px: torch.Tensor,
                err_map: torch.Tensor, hw: tuple[int, int],
                depth_map: torch.Tensor | None = None,
                obs_img: torch.Tensor | None = None,
                stats: "MergeStats | None" = None) -> tuple[int, int, int]:
        """Re-anchor near-static Gaussians the current frame confirms: advect the position to
        t_now and set the temporal center there (seamless at t_now — the renderer would place
        them at exactly the advected position), extending their life past the trained
        duration_max without re-emission. Returns (n_refreshed, n_contradicted, n_demoted).

        The renewal package (all inference-side; see __init__):
        - ``renew_mult > 1``: each confirmation multiplies sigma_t (cap ``renew_cap``);
        - ``renew_zero_motion``: a RENEWED static's ms3/omega are ZEROED — load-bearing for
          look-away/anytime queries: the trained polynomial was fitted for |dt| <= ~66 ms,
          and a later query at dt of seconds would otherwise advect the position to garbage
          (long sigma_t with exploded advection is still invisible/wrong);
        - confirm/contradict read the 3x3 MIN of the error map (a 1-px reprojection miss on
          an edge must not read as evidence either way);
        - ``depth_map`` (expected depth of the CURRENT render): a Gaussian OCCLUDED by
          nearer content (depth at its pixel closer than its own z by ``occl_margin``,
          relative) is neither confirmed nor contradicted — the pixel isn't observing it;
        - ``refresh_disp_cap``: skip re-anchoring when the full-polynomial advection moved
          the Gaussian farther than this (world units) — the deg-0 speed gate cannot see
          high-order terms, and re-anchoring a teleported position corrupts the set;
        - ``contradict_err_thresh > 0`` (after ``contradict_warmup`` gated frames): an
          ALIVE, VISIBLE, unoccluded near-static whose whole 3x3 neighborhood disagrees
          (> thresh) is expired to the archive — the anti-ghost valve renewed lifespans
          require; archived entries remain available to past-time queries.

        Set-cleanliness options (see __init__): ``obs_img`` (3, H, W — the observation in the
        MAP's canonical exposure frame) feeds the confirmed-color EMA; supersession /
        demote-drop removals are archived together with contradictions and counted into
        ``stats`` (n_superseded / n_demote_dropped) when a MergeStats is passed."""
        if self.g is None or self.num_live == 0:
            return 0, 0, 0
        g = self.g
        h, w = hw
        dt = torch.full_like(g["t"], float(t_now)) - g["t"]
        mu = advect_means(g["means"], g["ms3"], dt)
        cam = mu @ w2c[:3, :3].T + w2c[:3, 3]
        z = cam[:, 2].clamp_min(1e-6)
        u = (cam[:, 0] * K_px[0, 0] / z + K_px[0, 2]).round().long()
        v = (cam[:, 1] * K_px[1, 1] / z + K_px[1, 2]).round().long()
        vis = (cam[:, 2] > 0.05) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        # 3x3 min-pooled error: robust to 1-px reprojection misses for BOTH verdicts.
        err_min = -torch.nn.functional.max_pool2d(-err_map[None, None], 3, 1, 1)[0, 0]
        err_at = torch.full_like(z, float("inf"))
        err_at[vis] = err_min[v[vis], u[vis]]
        # Occlusion: if the render shows nearer content at this pixel, the observation is
        # about THAT content, not this Gaussian — no evidence either way.
        unoccl = torch.ones_like(vis)
        d_at = None
        if depth_map is not None:
            d_at = torch.full_like(z, float("inf"))
            d_at[vis] = depth_map[v[vis], u[vis]]
            unoccl = ~(d_at < z * (1.0 - self.occl_margin))
        speed = g["ms3"][:, :3].norm(dim=-1)  # degree-0 (linear velocity) coefficient
        slow = speed < self.refresh_speed_thresh
        disp_ok = (mu - g["means"]).norm(dim=-1) <= self.refresh_disp_cap
        sel = (vis & unoccl & disp_ok & (err_at < self.refresh_err_thresh) & slow & (dt > 0))
        if sel.any():
            g["means"] = torch.where(sel[:, None], mu, g["means"])
            g["t"] = torch.where(sel, torch.full_like(g["t"], float(t_now)), g["t"])
            if "confirms" in g:
                g["confirms"] = g["confirms"] + sel.to(g["confirms"].dtype)
            # APPEARANCE TRACKING: the pixel just CONFIRMED this Gaussian (visible,
            # unoccluded, low error) — the safest possible evidence to also update its
            # color with, closing the stale-appearance -> demotion/contradiction loop.
            if self.color_ema > 0.0 and obs_img is not None:
                obs_px = obs_img[:, v[sel], u[sel]].T.to(g["colors"].dtype)
                g["colors"][sel] = ((1.0 - self.color_ema) * g["colors"][sel]
                                    + self.color_ema * obs_px)
            if self.renew_mult > 1.0:
                renew_sel = sel
                if self.renew_probation > 0 and "confirms" in g:
                    # PROBATION: trust (long life + frozen motion) must be EARNED over
                    # several confirmations — one instantaneously-slow observation of a
                    # mover is not enough to freeze it mid-air for minutes.
                    renew_sel = sel & (g["confirms"] >= float(self.renew_probation))
                renewed = (g["cov_t"] * (self.renew_mult ** 2)).clamp_max(self.renew_cap ** 2)
                g["cov_t"] = torch.where(renew_sel, renewed, g["cov_t"])
                if self.renew_zero_motion:
                    g["ms3"] = torch.where(renew_sel[:, None], torch.zeros_like(g["ms3"]),
                                           g["ms3"])
                    g["omega"] = torch.where(renew_sel[:, None], torch.zeros_like(g["omega"]),
                                             g["omega"])
        self._gated_steps += 1
        # SUPERSESSION (replace, don't stack): this Gaussian IS the front surface the
        # renderer shows at its pixel (depth-matched), it is alive, it failed confirmation,
        # and its whole 3x3 neighborhood exceeds the spawn-grade error bar — the driver is
        # re-emitting content for exactly this pixel, so archive the wrong old content
        # instead of stacking the new on top (stacking produces torn/ghosted movers).
        n_super = 0
        sup = torch.zeros_like(vis)
        if (self.supersede_err_thresh > 0.0 and d_at is not None
                and self._gated_steps > self.contradict_warmup):
            alive_sup = dt.abs() <= self.expiry_sigma * g["cov_t"].clamp_min(1e-12).sqrt()
            front = vis & unoccl & (d_at <= z * (1.0 + self.occl_margin))
            sup = (front & alive_sup & (dt > 0) & ~sel
                   & (err_at > self.supersede_err_thresh))
            n_super = int(sup.sum())
        # TRUST DEMOTION (un-renewal), the counterpart of renewal: a VISIBLE, unoccluded,
        # near-static Gaussian that is NOT confirmed this frame (err >= the refresh bar)
        # loses one renewal step (sigma_t / renew_mult, floored above the trained scale so
        # fresh emissions are untouched). Without it, gray-zone stale content (err between
        # the confirm bar and the contradiction bar) would keep its renewed lifespan
        # indefinitely and accumulate as mud; with demotion, trust that is not re-earned
        # decays in a few frames and the Gaussian expires naturally (archived — past
        # queries keep it).
        n_demoted = 0
        n_dropped = 0
        dropm = torch.zeros_like(vis)
        if self.renew_mult > 1.0 and self.demote_floor > 0:
            gray = (vis & unoccl & slow & (dt > 0)
                    & (err_at >= self.refresh_err_thresh)
                    & (g["cov_t"] > self.demote_floor ** 2) & ~sup)
            if self.demote_drop:
                # DROP AT THE FLOOR: a Gaussian whose demotion step lands on the floor has
                # lost every renewal it earned — letting it render out its floor lifespan
                # leaves residual speckle. Archive it now (past queries keep it).
                dropm = gray & (g["cov_t"] <= (self.demote_floor * self.renew_mult) ** 2
                                * (1.0 + 1e-6))
                gray = gray & ~dropm
                n_dropped = int(dropm.sum())
            if gray.any():
                n_demoted = int(gray.sum())
                demoted = (g["cov_t"] / (self.renew_mult ** 2)).clamp_min(
                    self.demote_floor ** 2)
                g["cov_t"] = torch.where(gray, demoted, g["cov_t"])
        n_contra = 0
        bad = torch.zeros_like(vis)
        if self.contradict_err_thresh > 0 and self._gated_steps > self.contradict_warmup:
            # post-demotion cov_t: demoted rows are judged on their already-shrunk
            # lifespan.
            alive_now = dt.abs() <= self.expiry_sigma * g["cov_t"].clamp_min(1e-12).sqrt()
            bad = (vis & unoccl & alive_now & slow & (dt > 0)
                   & (err_at > self.contradict_err_thresh) & ~sup)
            n_contra = int(bad.sum())
        remove = sup | dropm | bad
        if remove.any():
            if self.archive_enabled:
                self.archive.append({f: g[f][remove].cpu() for f in _G_FIELDS})
            self._select(~remove)
        if stats is not None:
            stats.n_superseded += n_super
            stats.n_demote_dropped += n_dropped
        return int(sel.sum()), n_contra, n_demoted

    def prune(self, t_now: float, stats: MergeStats) -> None:
        if self.g is None or self.num_live == 0:
            return
        g = self.g
        age = float(t_now) - g["t"]
        expired = age > self.expiry_sigma * g["cov_t"].clamp_min(1e-12).sqrt()
        if expired.any():
            stats.n_expired += int(expired.sum())
            if self.archive_enabled:
                self.archive.append({f: g[f][expired].cpu() for f in _G_FIELDS})
            self._select(~expired)
        if self.num_live > self.max_live:
            # Keep the strongest by opacity x temporal aliveness at now.
            g = self.g
            dt = float(t_now) - g["t"]
            score = g["opacities"] * torch.exp(-0.5 * dt * dt / g["cov_t"].clamp_min(1e-12))
            keep_idx = score.topk(self.max_live).indices
            stats.n_budget_evicted += self.num_live - self.max_live
            self.g = {f: t[keep_idx] for f, t in self.g.items()}

    def integrate(self, new_g: Gaussians4D, t_now: float, w2c: torch.Tensor | None = None,
                  K_px: torch.Tensor | None = None, err_map: torch.Tensor | None = None,
                  hw: tuple[int, int] | None = None,
                  depth_map: torch.Tensor | None = None,
                  obs_img: torch.Tensor | None = None) -> MergeStats:
        """One merge step: refresh confirmed statics (if an error map is given), append the
        new frame's Gaussians, prune/archive the expired, enforce the live budget."""
        stats = MergeStats()
        if err_map is not None and w2c is not None and K_px is not None and hw is not None:
            (stats.n_refreshed, stats.n_contradicted,
             stats.n_demoted) = self.refresh(t_now, w2c, K_px, err_map, hw,
                                             depth_map=depth_map, obs_img=obs_img,
                                             stats=stats)
        n_in = new_g.means.shape[1]
        stats.n_spawned = self.append(new_g)
        stats.n_dropped_doa = n_in - stats.n_spawned
        self.prune(t_now, stats)
        return stats
