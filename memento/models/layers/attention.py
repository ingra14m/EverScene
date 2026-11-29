# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

import math
from typing import List, Tuple

from torch import Tensor, nn
import torch
import torch.nn.functional as F
import torch.utils.checkpoint

from .utils import cat_keep_shapes, uncat_with_shapes


# RoPE-related functions:
def rope_rotate_half(x: Tensor) -> Tensor:
    # x:   [ x0  x1  x2  x3  x4  x5]
    # out: [-x3 -x4 -x5  x0  x1  x2]
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def rope_apply(x: Tensor, sin: Tensor, cos: Tensor) -> Tensor:
    # x:   [..., D], eg [x0,     x1,   x2,   x3,   x4,   x5]
    # sin: [..., D], eg [sin0, sin1, sin2, sin0, sin1, sin2]
    # cos: [..., D], eg [cos0, cos1, cos2, cos0, cos1, cos2]
    return (x * cos) + (rope_rotate_half(x) * sin)


class LinearKMaskedBias(nn.Linear):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        o = self.out_features
        assert o % 3 == 0
        if self.bias is not None:
            self.register_buffer("bias_mask", torch.full_like(self.bias, fill_value=math.nan))

    def forward(self, input: Tensor) -> Tensor:
        masked_bias = self.bias * self.bias_mask.to(self.bias.dtype) if self.bias is not None else None
        return F.linear(input, self.weight, masked_bias)


class SelfAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        proj_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        mask_k_bias: bool = False,
        use_qk_norm: bool = False,
        device=None,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim**-0.5
        # VGGT-Omega change: the aggregator checkpoint was trained with Q/K
        # normalization, while upstream DINOv3 attention does not expose it.
        self.use_qk_norm = use_qk_norm
        if self.use_qk_norm:
            self.q_norm = nn.LayerNorm(head_dim, eps=1e-5)
            self.k_norm = nn.LayerNorm(head_dim, eps=1e-5)
        else:
            self.q_norm = None
            self.k_norm = None

        linear_class = LinearKMaskedBias if mask_k_bias else nn.Linear
        self.qkv = linear_class(dim, dim * 3, bias=qkv_bias, device=device)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim, bias=proj_bias, device=device)
        self.proj_drop = nn.Dropout(proj_drop)

    def apply_rope(self, q: Tensor, k: Tensor, rope: Tensor | Tuple[Tensor, Tensor]) -> Tuple[Tensor, Tensor]:
        # All operations will use the dtype of rope, the output is cast back to the dtype of q and k
        q_dtype = q.dtype
        k_dtype = k.dtype
        sin, cos = rope
        rope_dtype = sin.dtype
        q = q.to(dtype=rope_dtype)
        k = k.to(dtype=rope_dtype)
        N = q.shape[-2]
        prefix = N - sin.shape[-2]
        assert prefix >= 0
        q_prefix = q[:, :, :prefix, :]
        q = rope_apply(q[:, :, prefix:, :], sin, cos)  # [B, head, hw, D//head]
        q = torch.cat((q_prefix, q), dim=-2)  # [B, head, N, D//head]
        k_prefix = k[:, :, :prefix, :]
        k = rope_apply(k[:, :, prefix:, :], sin, cos)  # [B, head, hw, D//head]
        k = torch.cat((k_prefix, k), dim=-2)  # [B, head, N, D//head]
        q = q.to(dtype=q_dtype)
        k = k.to(dtype=k_dtype)
        return q, k

    def forward(self, x: Tensor, attn_bias=None, rope: Tensor = None) -> Tensor:
        qkv = self.qkv(x)
        attn_v = self.compute_attention(qkv=qkv, attn_bias=attn_bias, rope=rope)
        x = self.proj(attn_v)
        x = self.proj_drop(x)
        return x

    def forward_list(self, x_list, attn_bias=None, rope_list=None) -> List[Tensor]:
        assert len(x_list) == len(rope_list)  # should be enforced by the Block
        x_flat, shapes, num_tokens = cat_keep_shapes(x_list)
        qkv_flat = self.qkv(x_flat)
        qkv_list = uncat_with_shapes(qkv_flat, shapes, num_tokens)
        att_out = []
        for _, (qkv, _, rope) in enumerate(zip(qkv_list, shapes, rope_list)):
            att_out.append(self.compute_attention(qkv, attn_bias=attn_bias, rope=rope))
        x_flat, shapes, num_tokens = cat_keep_shapes(att_out)
        x_flat = self.proj(x_flat)
        return uncat_with_shapes(x_flat, shapes, num_tokens)

    def compute_attention(self, qkv: Tensor, attn_bias=None, rope=None) -> Tensor:
        assert attn_bias is None
        B, N, _ = qkv.shape
        C = self.qkv.in_features

        qkv = qkv.reshape(B, N, 3, self.num_heads, C // self.num_heads)
        q, k, v = torch.unbind(qkv, 2)
        q, k, v = [t.transpose(1, 2) for t in [q, k, v]]
        if self.use_qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)
        if rope is not None:
            q, k = self.apply_rope(q, k, rope)
        x = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        x = x.transpose(1, 2)
        return x.reshape([B, N, C])

    # ---- frame-block-causal path (GCA-style streaming training; causal 4D NVS) ----

    def forward_causal(self, x: Tensor, frame_len: int, n_anchor: int, window: int,
                       keep_specials_pts: int = 0, scene_mem: dict | None = None,
                       mem_gate: Tensor | None = None,
                       mem_adapt: tuple[Tensor, Tensor] | None = None) -> Tensor:
        """Same modules as ``forward`` but with frame-block-causal attention (no rope).

        ``x`` is (B, S*frame_len, C), frames time-ordered and frame-major. Frames
        ``[0, n_anchor)`` form the anchor/init block: bidirectional among themselves.
        Every later frame ``t`` attends the anchor block plus the ``window`` most
        recent frames ``[t-window+1, t]`` (itself included, clipped to >= n_anchor).
        With ``n_anchor >= S`` this reduces to ONE full-sequence SDPA == the exact
        bidirectional ``forward(x, rope=None)`` (the equivalence check in
        tests/validate_causal_streaming.py).

        keep_specials_pts (evicted special-token retention): when > 0, every frame's key
        set gains a THIRD segment — the first ``keep_specials_pts`` tokens (the per-frame
        camera+register specials) of the frames EVICTED from the sliding window,
        ``[n_anchor, t+1-window)``. ~17 tokens/frame of cheap long-range memory so a
        revisit is recognized instead of re-hallucinated. 0 = plain anchor|window mask.

        scene_mem (bounded scene memory; layers/scene_memory.py): a dict
        ``{"tokens", "grid", "novelty", "pts", "grid_hw"}``. Evicted frames' PATCH KV is
        pooled+novelty-selected into a written stream; query ``t`` reads the last
        ``tokens`` of the stream written before it through a SEPARATE SDPA added as
        ``tanh(mem_gate)`` (per-head) times the read — zero-init gate = bit-exact base
        forward. Memory is non-empty exactly on the segmented (w0 > n_anchor) branch,
        so the contiguous-prefix fast path is untouched. Mutually exclusive with
        keep_specials_pts.
        """
        qkv = self.qkv(x)
        attn_v = self.compute_attention_causal(qkv, frame_len, n_anchor, window,
                                               keep_specials_pts=keep_specials_pts,
                                               scene_mem=scene_mem, mem_gate=mem_gate,
                                               mem_adapt=mem_adapt)
        x = self.proj(attn_v)
        x = self.proj_drop(x)
        return x

    def compute_attention_causal(self, qkv: Tensor, frame_len: int, n_anchor: int, window: int,
                                 keep_specials_pts: int = 0, scene_mem: dict | None = None,
                                 mem_gate: Tensor | None = None,
                                 mem_adapt: tuple[Tensor, Tensor] | None = None) -> Tensor:
        B, N, _ = qkv.shape
        C = self.qkv.in_features
        assert N % frame_len == 0, f"token count {N} not divisible by frame_len {frame_len}"
        S = N // frame_len
        assert n_anchor >= 1 and window >= 1
        assert 0 <= keep_specials_pts <= frame_len
        n_anchor = min(n_anchor, S)

        qkv = qkv.reshape(B, N, 3, self.num_heads, C // self.num_heads)
        q, k, v = torch.unbind(qkv, 2)
        q, k, v = [t.transpose(1, 2) for t in [q, k, v]]      # (B, H, N, hd)
        if self.use_qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)

        P = frame_len
        nA = n_anchor * P
        # keep_specials: one gathered copy of the SPECIALS sub-stream (frame-major, so the
        # evicted frames' specials are a CONTIGUOUS slice of it). Tiny: S*pts tokens.
        k_spec = v_spec = None
        if keep_specials_pts > 0 and S > n_anchor:
            pts = keep_specials_pts
            hd = C // self.num_heads
            k_spec = k.view(B, self.num_heads, S, P, hd)[:, :, :, :pts].reshape(
                B, self.num_heads, S * pts, hd)
            v_spec = v.view(B, self.num_heads, S, P, hd)[:, :, :, :pts].reshape(
                B, self.num_heads, S * pts, hd)
        # Bounded scene memory: the written stream over all eviction events (contiguous
        # per-query slices below — ring-FIFO over a variable-rate stream IS a sliding
        # slice of the concatenated stream, the same trick as the anchor|window views).
        k_mem = v_mem = None
        mem_cum: list[int] = [0]
        mem_cap = 0
        if scene_mem is not None:
            self._scene_mem_write_frac = None        # observability; set below if engaged
        if scene_mem is not None and S - window - n_anchor > 0:
            assert keep_specials_pts == 0, \
                "scene_mem and keep_specials are mutually exclusive third segments"
            assert mem_gate is not None, "scene_mem requires the per-head mem_gate"
            from .scene_memory import build_memory_stream
            mem_cap = int(scene_mem["tokens"])
            k_mem, v_mem, mem_cum, wf = build_memory_stream(
                k, v, S, P, n_anchor, window, scene_mem["pts"],
                scene_mem["grid_hw"], scene_mem["grid"], scene_mem["novelty"])
            self._scene_mem_write_frac = float(wf)
            if mem_adapt is not None and k_mem is not None:
                # Read-alignment adapters (identity-init = exact no-op): applied
                # ONCE to the written stream; every per-query slice below inherits it.
                k_mem = torch.matmul(k_mem, mem_adapt[0])
                v_mem = torch.matmul(v_mem, mem_adapt[1])
        # Anchor block: bidirectional among the first n_anchor frames (one SDPA call).
        outs = [F.scaled_dot_product_attention(q[:, :, :nA], k[:, :, :nA], v[:, :, :nA])]
        E = len(mem_cum) - 1
        for t in range(n_anchor, S):
            qt = q[:, :, t * P:(t + 1) * P]
            w0 = max(n_anchor, t + 1 - window)
            # memory written before query t: e eviction events; non-empty => segmented path
            e = min(max(0, t + 1 - window - n_anchor), E)
            m1 = mem_cum[e] if k_mem is not None else 0
            m0 = max(0, m1 - mem_cap)
            if w0 == n_anchor:
                # anchor + window form one contiguous prefix [0, t+1) -> pure views, no copies.
                outs.append(F.scaled_dot_product_attention(qt, k[:, :, :(t + 1) * P], v[:, :, :(t + 1) * P]))
            elif torch.is_grad_enabled():
                # Segments (anchor | [evicted specials] | window) must be concatenated;
                # checkpoint the cat+SDPA so backward holds ONE frame's concatenated KV at
                # a time instead of retaining every frame's copy (~10GB/block otherwise).
                # Inputs are the FULL k/v tensors (shared storage, no duplication).
                outs.append(torch.utils.checkpoint.checkpoint(
                    self._segmented_attention, qt, k, v, k_spec, v_spec,
                    nA, w0 * P, (t + 1) * P,
                    n_anchor * keep_specials_pts, w0 * keep_specials_pts,
                    k_mem, v_mem, m0, m1, mem_gate,
                    use_reentrant=False))
            else:
                outs.append(self._segmented_attention(
                    qt, k, v, k_spec, v_spec, nA, w0 * P, (t + 1) * P,
                    n_anchor * keep_specials_pts, w0 * keep_specials_pts,
                    k_mem, v_mem, m0, m1, mem_gate))
        x = torch.cat(outs, dim=2)                             # (B, H, N, hd)
        x = x.transpose(1, 2)
        return x.reshape([B, N, C])

    @staticmethod
    def _segmented_attention(qt: Tensor, k: Tensor, v: Tensor,
                             k_spec: Tensor | None, v_spec: Tensor | None,
                             n_anchor_tok: int, seg_start: int, seg_end: int,
                             spec_start: int = 0, spec_end: int = 0,
                             k_mem: Tensor | None = None, v_mem: Tensor | None = None,
                             mem_start: int = 0, mem_end: int = 0,
                             mem_gate: Tensor | None = None) -> Tensor:
        """Attend [anchor | evicted-frame specials (optional) | window] for one query frame.
        spec_start/spec_end index the SPECIALS sub-stream (frame-major, pts tokens/frame);
        with k_spec None or an empty range this is the plain two-segment path.

        k_mem/v_mem + [mem_start, mem_end): the scene-memory ring slice for this query.
        The read is a SEPARATE softmax added through tanh(mem_gate) — never mixed into
        the main segment's normalization, so a zero gate is a BIT-EXACT no-op (adding
        keys to one softmax could never be)."""
        ks = [k[:, :, :n_anchor_tok]]
        vs = [v[:, :, :n_anchor_tok]]
        if k_spec is not None and spec_end > spec_start:
            ks.append(k_spec[:, :, spec_start:spec_end])
            vs.append(v_spec[:, :, spec_start:spec_end])
        ks.append(k[:, :, seg_start:seg_end])
        vs.append(v[:, :, seg_start:seg_end])
        out = F.scaled_dot_product_attention(qt, torch.cat(ks, dim=2), torch.cat(vs, dim=2))
        if k_mem is not None and mem_end > mem_start:
            mem_out = F.scaled_dot_product_attention(
                qt, k_mem[:, :, mem_start:mem_end], v_mem[:, :, mem_start:mem_end])
            out = out + torch.tanh(mem_gate).to(out.dtype)[None, :, None, None] * mem_out
        return out

    def forward_streaming(self, x: Tensor, k_ctx: Tensor | None, v_ctx: Tensor | None,
                          k_mem: Tensor | None = None, v_mem: Tensor | None = None,
                          mem_gate: Tensor | None = None,
                          mem_adapt: tuple[Tensor, Tensor] | None = None
                          ) -> tuple[Tensor, Tensor, Tensor]:
        """Streaming-inference counterpart of ``forward_causal``: the current tokens
        ``x`` (B, P', C) attend a cached context PLUS themselves, and return their own
        (k, v) for the caller's KV cache. ``k_ctx`` is the cache of PAST frames' keys
        AFTER k_norm (exactly what the batch causal path feeds SDPA), ``v_ctx`` the raw
        values — so token-for-token this reproduces the batch computation. k_ctx=None ==
        no past context (the anchor-init call, bidirectional among its own tokens).

        k_mem/v_mem: the scene-memory ring (StreamingCache.memory) — read through a
        separate SDPA and added via tanh(mem_gate), exactly mirroring the batch path's
        ``_segmented_attention`` memory term. None/empty = no memory read."""
        B, P, C = x.shape
        qkv = self.qkv(x).reshape(B, P, 3, self.num_heads, C // self.num_heads)
        q, k, v = torch.unbind(qkv, 2)
        q, k, v = [t.transpose(1, 2) for t in [q, k, v]]      # (B, H, P, hd)
        if self.use_qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)
        if k_ctx is None:
            ks, vs = k, v
        else:
            # Align to the cache dtype (e.g. a bf16 cache vs the fresh post-LayerNorm fp32 k
            # under autocast) — SDPA would cast everything to the autocast dtype anyway.
            ks = torch.cat([k_ctx, k.to(k_ctx.dtype)], dim=2)
            vs = torch.cat([v_ctx, v.to(v_ctx.dtype)], dim=2)
        out = F.scaled_dot_product_attention(q, ks, vs)
        if k_mem is not None and k_mem.shape[2] > 0:
            assert mem_gate is not None, "scene-memory read requires mem_gate"
            if mem_adapt is not None:
                # Read-alignment adapters — the ring stores RAW summaries; the
                # adaptation happens at read time, matching the batch path exactly
                # (a linear map commutes with slicing).
                k_mem = torch.matmul(k_mem, mem_adapt[0].to(k_mem.dtype))
                v_mem = torch.matmul(v_mem, mem_adapt[1].to(v_mem.dtype))
            mem_out = F.scaled_dot_product_attention(q.to(k_mem.dtype), k_mem, v_mem)
            out = out + (torch.tanh(mem_gate).to(out.dtype)[None, :, None, None]
                         * mem_out.to(out.dtype))
        out = out.transpose(1, 2).reshape(B, P, C)
        out = self.proj_drop(self.proj(out))
        return out, k, v
