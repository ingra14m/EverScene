# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import torch
import torch.nn as nn

from memento.models.layers import Mlp, RopePositionEmbedding, SelfAttentionBlock
from memento.models.layers.vision_transformer import DinoVisionTransformer


_RESNET_MEAN = [0.485, 0.456, 0.406]
_RESNET_STD = [0.229, 0.224, 0.225]

# Render-feedback channel layout — the SINGLE source of truth for training AND inference:
# [render rgb (3), |render - image| mean over channels (1), render alpha (1)].
FEEDBACK_CHANNELS = 5


def empty_feedback(images: torch.Tensor, background: float = 1.0) -> torch.Tensor:
    """The NO-MAP feedback for frames with nothing rendered behind them (anchor frames,
    pre-ramp training steps, feedback-dropout frames): exactly what rendering an EMPTY
    Gaussian set would produce — rgb = background, alpha = 0, err = |background - image|.
    images (B, S, 3, H, W) in [0, 1] -> (B, S, 5, H, W). Keeping this semantically honest
    (rather than all-zeros) means "no feedback" and "empty map at inference init" are the
    SAME input, so the model never sees an out-of-distribution flag value."""
    rgb = torch.full_like(images, background)
    err = (images - background).abs().mean(dim=2, keepdim=True)
    alpha = torch.zeros_like(err)
    return torch.cat([rgb, err, alpha], dim=2)


def assemble_feedback(color: torch.Tensor, alpha: torch.Tensor,
                      images: torch.Tensor) -> torch.Tensor:
    """Pack a rendered map view into the feedback layout. color/images (..., 3, H, W) in
    [0, 1], alpha (..., 1, H, W) -> (..., 5, H, W). err is computed HERE so training and
    inference cannot drift on its definition (raw L1, channel-mean, no exposure fit)."""
    err = (color - images).abs().mean(dim=-3, keepdim=True)
    return torch.cat([color, err, alpha], dim=-3)


class FeedbackEmbed(nn.Module):
    """Render-feedback input adapter: patchify the 5-channel map-render feedback and
    project it into the token space with a ZERO-INITIALIZED linear — at init the module is
    an exact no-op (bit-identical forward), so a converged checkpoint warm-starts safely
    and learns to READ the map only as the fine-tune demands it."""

    def __init__(self, patch_size: int = 16, embed_dim: int = 1024, hidden: int = 256) -> None:
        super().__init__()
        self.conv = nn.Conv2d(FEEDBACK_CHANNELS, hidden, kernel_size=patch_size,
                              stride=patch_size)
        self.norm = nn.LayerNorm(hidden)
        self.act = nn.GELU()
        self.proj = nn.Linear(hidden, embed_dim)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, fb: torch.Tensor) -> torch.Tensor:
        """(N, 5, H, W) -> (N, H/p * W/p, embed_dim)."""
        x = self.conv(fb).flatten(2).transpose(1, 2)
        return self.proj(self.act(self.norm(x)))


class Aggregator(nn.Module):
    """Alternating-attention encoder over video frames."""

    def __init__(
        self,
        patch_size: int = 16,
        embed_dim: int = 1024,
        depth: int = 24,
        num_heads: int = 16,
        mlp_ratio: float = 4.0,
        num_register_tokens: int = 16,
        register_attention_block_indices: list[int] = [2, 6, 9, 14, 20],
        cached_layer_indices: tuple[int, ...] = (4, 11, 17, 23),
        use_checkpoint: bool = False,
        enable_feedback: bool = False,
        scene_mem_tokens: int = 0,
        scene_mem_grid: int = 4,
        scene_mem_novelty: float = 0.0,
        scene_mem_gate_init: float = 0.0,
        scene_mem_adapter: bool = False,
    ) -> None:
        super().__init__()

        # Gradient-checkpoint the (frame + inter-frame) block pairs in backward: ~15x less
        # activation memory (needed to fit full-backbone backprop at 32x512 in 80GB).
        self.use_checkpoint = use_checkpoint
        self.patch_embed = _build_patch_embed(patch_size=patch_size, embed_dim=embed_dim)
        self.rope_embed = RopePositionEmbedding(
            embed_dim=embed_dim,
            num_heads=num_heads,
            base=100,
            normalize_coords="max",
            dtype=torch.float32,
        )

        self.frame_blocks = nn.ModuleList(
            [
                SelfAttentionBlock(
                    dim=embed_dim,
                    num_heads=num_heads,
                    ffn_ratio=mlp_ratio,
                    qkv_bias=True,
                    proj_bias=True,
                    ffn_bias=True,
                    ffn_layer=Mlp,
                    init_values=1e-5,
                    use_qk_norm=True,
                    mask_k_bias=True,
                )
                for _ in range(depth)
            ]
        )
        self.inter_frame_blocks = nn.ModuleList(
            [
                SelfAttentionBlock(
                    dim=embed_dim,
                    num_heads=num_heads,
                    ffn_ratio=mlp_ratio,
                    qkv_bias=True,
                    proj_bias=True,
                    ffn_bias=True,
                    ffn_layer=Mlp,
                    init_values=1e-5,
                    use_qk_norm=True,
                    mask_k_bias=True,
                )
                for _ in range(depth)
            ]
        )

        self.depth = depth
        self.patch_size = patch_size
        self.cached_layer_indices = set(cached_layer_indices)
        self.camera_token = nn.Parameter(torch.empty(1, 2, 1, embed_dim))
        self.register_token = nn.Parameter(torch.empty(1, 2, num_register_tokens, embed_dim))
        self.patch_token_start = 1 + num_register_tokens

        self.inter_frame_attention_types = ["global"] * depth
        for idx in register_attention_block_indices:
            if idx < 0 or idx >= depth:
                raise ValueError(f"register_attention_block_indices contains invalid block index {idx}")
            self.inter_frame_attention_types[idx] = "register"

        for name, value in (("_resnet_mean", _RESNET_MEAN), ("_resnet_std", _RESNET_STD)):
            self.register_buffer(name, torch.FloatTensor(value).view(1, 1, 3, 1, 1), persistent=False)

        # Render feedback: the map's render of the incoming frame
        # [rgb(3), err(1), alpha(1)] embedded into per-patch tokens and ADDED (zero-init
        # projection => exact no-op at init, warm-start-safe) to the frame's patch tokens.
        # None when disabled — checkpoints without the module load unchanged.
        self.feedback_embed = FeedbackEmbed(patch_size, embed_dim) if enable_feedback else None

        # Bounded scene memory over evicted patch KV (layers/scene_memory.py): a per-block
        # per-head read gate, ZERO-INITIALIZED so a converged checkpoint warm-starts
        # bit-exactly and learns to read the memory only as the fine-tune demands it (the
        # feedback_embed precedent). Rows for register-type blocks exist but are never
        # read (memory lives in the patch-token stream only). None when disabled —
        # checkpoints without the parameter load unchanged.
        self.scene_mem_tokens = int(scene_mem_tokens)
        self.scene_mem_grid = int(scene_mem_grid)
        self.scene_mem_novelty = float(scene_mem_novelty)
        self.scene_mem_gate_init = float(scene_mem_gate_init)
        if self.scene_mem_tokens > 0:
            assert self.scene_mem_grid >= 1
            # gate_init > 0: a WARM gate — a read gate started at exactly zero barely moves
            # during a short fine-tune; tanh(init) ~ init is a small additive read the
            # fine-tune can shape from step one.
            self.scene_mem_gate = nn.Parameter(
                torch.full((depth, num_heads), self.scene_mem_gate_init))
            if scene_mem_adapter:
                # identity-init K/V adapters on the memory read: the learnable
                # ALIGNMENT between the frozen query space and the pooled-key space
                # that a scalar gate cannot provide — mathematically a learned
                # cross-attention read; identity => bit-exact no-op at init.
                hd = embed_dim // num_heads
                eye = torch.eye(hd).expand(depth, hd, hd).clone()
                self.scene_mem_adapt_k = nn.Parameter(eye.clone())
                self.scene_mem_adapt_v = nn.Parameter(eye.clone())
            else:
                self.scene_mem_adapt_k = None
                self.scene_mem_adapt_v = None
        else:
            self.scene_mem_gate = None
            self.scene_mem_adapt_k = None
            self.scene_mem_adapt_v = None

        self.init_weights()

    def init_weights(self) -> None:
        nn.init.normal_(self.camera_token, std=1e-3)
        nn.init.normal_(self.register_token, std=1e-3)
        # A fresh Aggregator must be FINITE out of the box: LayerScale allocates gamma via
        # torch.empty and relies on an explicit reset_parameters(), and LinearKMaskedBias
        # initializes bias_mask to NaN — both are provided by released checkpoints, but a
        # randomly-initialized forward would otherwise produce NaN (e.g. at
        # frame_blocks.0.norm2). init_weights_vit resets Linear/LayerNorm/LayerScale and sets
        # bias_mask to its real 1|0|1 (no-K-bias) pattern — the same routine the patch_embed
        # ViT applies to itself.
        from memento.models.layers.vision_transformer import init_weights_vit
        for blocks in (self.frame_blocks, self.inter_frame_blocks):
            for name, m in blocks.named_modules():
                init_weights_vit(m, name)
        if self.scene_mem_gate is not None:
            # gate_init == 0: bit-exact warm start (tanh(0) == 0 exactly);
            # gate_init > 0: a deliberately warm read from step one.
            with torch.no_grad():
                self.scene_mem_gate.fill_(self.scene_mem_gate_init)
        if self.scene_mem_adapt_k is not None:
            hd = self.scene_mem_adapt_k.shape[-1]
            with torch.no_grad():
                eye = torch.eye(hd, device=self.scene_mem_adapt_k.device)
                self.scene_mem_adapt_k.copy_(eye.expand_as(self.scene_mem_adapt_k))
                self.scene_mem_adapt_v.copy_(eye.expand_as(self.scene_mem_adapt_v))

    def scene_mem_write_frac(self) -> float | None:
        """Mean write keep-fraction across the global inter-frame blocks for the most
        recent causal forward. The quantile budget holds this at ~(1 - novelty) BY
        CONSTRUCTION; only duplicate-ceiling drops pull it lower.
        Healthy band [0.05, 1 - novelty]; ~0 on diverse content = the centered
        similarity space collapsed (report, do not tune). None = off / never engaged."""
        if self.scene_mem_gate is None:
            return None
        fr = [getattr(blk.attn, "_scene_mem_write_frac", None)
              for blk, t in zip(self.inter_frame_blocks, self.inter_frame_attention_types)
              if t == "global"]
        fr = [f for f in fr if f is not None]
        return (sum(fr) / len(fr)) if fr else None

    def forward(
        self,
        images: torch.Tensor,
        causal_ctx: dict | None = None,
        feedback: torch.Tensor | None = None,
    ) -> tuple[list[torch.Tensor | None], int]:
        """causal_ctx: None = bidirectional inter-frame attention. Otherwise a dict
        ``{"n_anchor": int, "window": int}`` switching the inter-frame (global + register)
        blocks to frame-block-causal attention: the first n_anchor frames attend
        bidirectionally among themselves (anchor/init block), every later frame attends the
        anchor block + the ``window`` most recent frames (GCA-style streaming training).
        Frame attention and all weights are unchanged; with n_anchor >= num_frames the
        causal path is numerically identical to the bidirectional one.

        feedback: (B, S, 5, H, W) per-frame map-render feedback [rgb, err, alpha]
        (see ``empty_feedback`` for the no-map convention), embedded and added to the patch
        tokens when ``enable_feedback``. None (or a disabled module) = no feedback path."""
        batch_size, num_frames, num_channels, height, width = images.shape
        if num_channels != 3:
            raise ValueError(f"Expected 3 input channels, got {num_channels}")

        images = (images - self._resnet_mean) / self._resnet_std
        images = images.view(batch_size * num_frames, num_channels, height, width)

        camera_token = slice_expand_and_flatten(self.camera_token, batch_size, num_frames)
        register_token = slice_expand_and_flatten(self.register_token, batch_size, num_frames)

        # patch_embed (DINO patch-embedding stem) is ALWAYS frozen (default: whole backbone frozen; train_backbone:
        # AnySplat freezes patch_embed). Run it under no_grad so its ~26GB of activations are not
        # retained — the single biggest VRAM saving, made EXPLICIT rather than relying on the
        # non-grad-leaf chain (a future input adapter must not silently re-materialize it).
        patch_embed_frozen = not next(self.patch_embed.parameters()).requires_grad
        if patch_embed_frozen:
            with torch.no_grad():
                patch_tokens = self.patch_embed(images)
        else:
            patch_tokens = self.patch_embed(images)
        if isinstance(patch_tokens, dict):
            patch_tokens = patch_tokens["x_norm_patchtokens"]

        if self.feedback_embed is not None and feedback is not None:
            fb = feedback.reshape(batch_size * num_frames, feedback.shape[2], height, width)
            patch_tokens = patch_tokens + self.feedback_embed(fb.to(patch_tokens.dtype))

        tokens = torch.cat([camera_token, register_token, patch_tokens], dim=1)
        _, num_tokens, embed_dim = tokens.shape

        patch_grid_size = (height // self.patch_size, width // self.patch_size)
        with torch.no_grad():
            rope_sin, rope_cos = self.rope_embed(H=patch_grid_size[0], W=patch_grid_size[1])
            frame_rope = (
                rope_sin.to(device=patch_tokens.device, dtype=torch.float32),
                rope_cos.to(device=patch_tokens.device, dtype=torch.float32),
            )

        if causal_ctx is not None and self.scene_mem_gate is not None:
            assert not causal_ctx.get("keep_specials", False), \
                "scene_mem and keep_specials are mutually exclusive third segments"
            # enrich a COPY (never mutate the caller's dict) with the patch grid the
            # pooling needs; consumed by the global inter-frame blocks below.
            causal_ctx = {**causal_ctx, "grid_hw": patch_grid_size}

        outputs = []
        for block_idx in range(self.depth):
            if self.use_checkpoint and torch.is_grad_enabled():
                # Checkpoint the PAIR returning BOTH (tokens, frame_tokens) so the cached-layer
                # concat below consumes recomputed outputs (frame_tokens must be a checkpoint
                # output, not a closure capture, or its activation is retained anyway).
                tokens, frame_tokens = torch.utils.checkpoint.checkpoint(
                    self._run_block_pair,
                    tokens, batch_size, num_frames, num_tokens, embed_dim, block_idx, frame_rope,
                    causal_ctx,
                    use_reentrant=False,
                )
            else:
                tokens, frame_tokens = self._run_block_pair(
                    tokens, batch_size, num_frames, num_tokens, embed_dim, block_idx, frame_rope,
                    causal_ctx,
                )
            if block_idx in self.cached_layer_indices:
                outputs.append(torch.cat([frame_tokens, tokens], dim=-1))
            else:
                outputs.append(None)

        return outputs, self.patch_token_start

    def _run_block_pair(
        self,
        tokens: torch.Tensor,
        batch_size: int,
        num_frames: int,
        num_tokens: int,
        embed_dim: int,
        block_idx: int,
        frame_rope: tuple[torch.Tensor, torch.Tensor],
        causal_ctx: dict | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        tokens, frame_tokens = self._run_frame_block(
            tokens, batch_size, num_frames, num_tokens, embed_dim, block_idx, frame_rope,
        )
        tokens = self._run_inter_frame_attention_block(
            tokens, batch_size, num_frames, num_tokens, embed_dim, block_idx,
            self.inter_frame_attention_types[block_idx],
            causal_ctx,
        )
        return tokens, frame_tokens

    def _run_frame_block(
        self,
        tokens: torch.Tensor,
        batch_size: int,
        num_frames: int,
        num_tokens: int,
        embed_dim: int,
        block_idx: int,
        rope_sincos: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        tokens = tokens.view(batch_size * num_frames, num_tokens, embed_dim)
        tokens = self.frame_blocks[block_idx](tokens, rope_sincos)
        return tokens, tokens.view(batch_size, num_frames, num_tokens, embed_dim)

    def _run_inter_frame_attention_block(
        self,
        tokens: torch.Tensor,
        batch_size: int,
        num_frames: int,
        num_tokens: int,
        embed_dim: int,
        block_idx: int,
        attention_type: str,
        causal_ctx: dict | None = None,
    ) -> torch.Tensor:
        tokens = tokens.view(batch_size, num_frames, num_tokens, embed_dim)

        if attention_type == "global":
            tokens = tokens.view(batch_size, num_frames * num_tokens, embed_dim)
            if causal_ctx is not None:
                # Frame-block-causal (anchor + sliding window); rope-free like the
                # bidirectional call below. Token layout is frame-major, as required.
                # keep_specials: evicted frames leave their camera+register tokens
                # behind as a third key segment (long-range memory).
                # scene_mem: evicted frames' PATCH KV pooled+novelty-selected into a
                # bounded ring, read through the zero-init per-head gate (global-type
                # blocks only — this stream is where patch evidence lives).
                scene_mem = None
                mem_gate = None
                mem_adapt = None
                if self.scene_mem_gate is not None:
                    scene_mem = {"tokens": self.scene_mem_tokens,
                                 "grid": self.scene_mem_grid,
                                 "novelty": self.scene_mem_novelty,
                                 "pts": self.patch_token_start,
                                 "grid_hw": causal_ctx["grid_hw"]}
                    mem_gate = self.scene_mem_gate[block_idx]
                    if self.scene_mem_adapt_k is not None:
                        mem_adapt = (self.scene_mem_adapt_k[block_idx],
                                     self.scene_mem_adapt_v[block_idx])
                tokens = self.inter_frame_blocks[block_idx].forward_causal(
                    tokens, frame_len=num_tokens,
                    n_anchor=causal_ctx["n_anchor"], window=causal_ctx["window"],
                    keep_specials_pts=(self.patch_token_start
                                       if causal_ctx.get("keep_specials", False) else 0),
                    scene_mem=scene_mem, mem_gate=mem_gate, mem_adapt=mem_adapt)
            else:
                tokens = self.inter_frame_blocks[block_idx](tokens, None)
            return tokens.view(batch_size, num_frames, num_tokens, embed_dim)

        if attention_type != "register":
            raise ValueError(f"Unknown inter-frame attention type: {attention_type}")

        patch_token_start = self.patch_token_start
        camera_and_register_tokens = tokens[:, :, :patch_token_start].reshape(
            batch_size,
            num_frames * patch_token_start,
            embed_dim,
        )
        patch_tokens = tokens[:, :, patch_token_start:].reshape(
            batch_size,
            num_frames * (num_tokens - patch_token_start),
            embed_dim,
        )

        if causal_ctx is not None:
            # The register blocks exchange information across frames through the per-frame
            # camera+register tokens only — same causal structure, frame_len = special count.
            # keep_specials: this stream IS all-specials, so "evicted specials stay
            # visible" degenerates to an unbounded window over the past (window = S).
            camera_and_register_tokens = self.inter_frame_blocks[block_idx].forward_causal(
                camera_and_register_tokens, frame_len=patch_token_start,
                n_anchor=causal_ctx["n_anchor"],
                window=(num_frames if causal_ctx.get("keep_specials", False)
                        else causal_ctx["window"]))
        else:
            camera_and_register_tokens = self.inter_frame_blocks[block_idx](camera_and_register_tokens, None)
        tokens = torch.cat([camera_and_register_tokens, patch_tokens], dim=1)

        camera_and_register_tokens = tokens[:, : num_frames * patch_token_start].view(
            batch_size,
            num_frames,
            patch_token_start,
            embed_dim,
        )
        patch_tokens = tokens[:, num_frames * patch_token_start :].view(
            batch_size,
            num_frames,
            num_tokens - patch_token_start,
            embed_dim,
        )
        return torch.cat([camera_and_register_tokens, patch_tokens], dim=2)


def _build_patch_embed(patch_size: int, embed_dim: int) -> DinoVisionTransformer:
    model = DinoVisionTransformer(
        img_size=224,
        patch_size=patch_size,
        in_chans=3,
        pos_embed_rope_base=100,
        pos_embed_rope_normalize_coords="max",
        pos_embed_rope_dtype="fp32",
        embed_dim=embed_dim,
        depth=24,
        num_heads=16,
        ffn_ratio=4,
        qkv_bias=True,
        drop_path_rate=0.0,
        layerscale_init=1.0e-5,
        norm_layer="layernormbf16",
        ffn_layer="mlp",
        ffn_bias=True,
        proj_bias=True,
        n_storage_tokens=4,
        mask_k_bias=True,
    )
    model.init_weights()
    return model


def slice_expand_and_flatten(token_tensor: torch.Tensor, batch_size: int, num_frames: int) -> torch.Tensor:
    first_frame_token = token_tensor[:, 0:1].expand(batch_size, 1, *token_tensor.shape[2:])
    other_frame_tokens = token_tensor[:, 1:].expand(batch_size, num_frames - 1, *token_tensor.shape[2:])
    tokens = torch.cat([first_frame_token, other_frame_tokens], dim=1)
    return tokens.view(batch_size * num_frames, *tokens.shape[2:])
