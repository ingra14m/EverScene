# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# Inspired by https://github.com/DepthAnything/Depth-Anything-V2

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

from .utils import create_uv_grid, position_grid_to_embed


class DenseHead(nn.Module):
    """Dense prediction head used by the released VGGT-Omega checkpoints."""

    def __init__(
        self,
        dim_in: int = 2048,
        patch_size: int = 16,
        features: int = 256,
        out_channels: list[int] = [256, 512, 1024, 1024],
        intermediate_layer_idx: list[int] = [4, 11, 17, 23],
        enable_gaussian: bool = False,
        gs_output_dim: int = 84,
        gs_fullres_decode: bool = False,
        use_checkpoint: bool = False,
    ) -> None:
        super().__init__()
        # Gradient-checkpoint the per-frame-chunk decode so the trainable student head's
        # full-res DPT activations (×many input frames) are recomputed in backward instead of
        # retained — peak VRAM scales with frames_chunk_size, not num_input (e.g. a 32-input
        # 512² student otherwise peaks near 80GB).
        self.use_checkpoint = use_checkpoint

        if patch_size % 4 != 0:
            raise ValueError(
                "DenseHead expects patch_size divisible by 4 because the fused feature is decoded "
                f"from 1/4 scale. Got patch_size={patch_size}."
            )

        self.patch_size = patch_size
        self.intermediate_layer_idx = intermediate_layer_idx
        self.final_shuffle_factor = patch_size // 4
        self.norm = nn.LayerNorm(dim_in, eps=1e-5)

        self.projects = nn.ModuleList(
            [nn.Conv2d(in_channels=dim_in, out_channels=oc, kernel_size=1, stride=1, padding=0) for oc in out_channels]
        )
        self.resize_layers = nn.ModuleList(
            [
                _make_dense_resize_layer(channels=out_channels[0], resize_scale=4.0),
                _make_dense_resize_layer(channels=out_channels[1], resize_scale=2.0),
                _make_dense_resize_layer(channels=out_channels[2], resize_scale=1.0),
                _make_dense_resize_layer(channels=out_channels[3], resize_scale=0.5),
            ]
        )

        self.scratch = _make_scratch(out_channels, features)
        self.scratch.stem_transpose = None
        self.scratch.refinenet1 = _make_fusion_block(features)
        self.scratch.refinenet2 = _make_fusion_block(features)
        self.scratch.refinenet3 = _make_fusion_block(features)
        self.scratch.refinenet4 = _make_fusion_block(features, has_residual=False)

        self.proj = _make_prediction_head(
            features,
            self.final_shuffle_factor**2,
        )
        self.proj_conf = _make_prediction_head(
            features,
            self.final_shuffle_factor**2,
        )
        _init_small_conf_prediction_head(self.proj_conf)

        # Optional sibling branch that predicts per-pixel 3D-Gaussian (NVS) params
        # from the same fused DPT feature. Disabled by default so the released
        # inference path is unchanged.
        self.enable_gaussian = enable_gaussian
        self.gs_output_dim = gs_output_dim
        self.gs_fullres_decode = gs_fullres_decode
        if enable_gaussian:
            if gs_fullres_decode:
                # AnySplat-fidelity full-resolution decode (raw-RGB conv + output_conv2).
                # Merger must match the fused feature width (`features`) so the residual
                # add `fused + merger(image)` broadcasts.
                self.gs_input_merger = nn.Sequential(
                    nn.Conv2d(3, features, kernel_size=7, stride=1, padding=3),
                    nn.ReLU(inplace=False),
                )
                self.proj_gs = nn.Sequential(
                    nn.Conv2d(features, 128, kernel_size=3, stride=1, padding=1),
                    nn.ReLU(inplace=False),
                    nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1),
                    nn.ReLU(inplace=False),
                    nn.Conv2d(128, gs_output_dim, kernel_size=1, stride=1, padding=0),
                )
            else:
                # Design-pure 1/4-res decode reusing DenseHead's pixel_shuffle scheme.
                self.gs_input_merger = nn.Sequential(
                    nn.Conv2d(3, features, kernel_size=3, stride=1, padding=1),
                    nn.ReLU(inplace=False),
                )
                self.proj_gs = _make_prediction_head(
                    features,
                    gs_output_dim * self.final_shuffle_factor**2,
                )

    def forward(
        self,
        aggregated_tokens_list: list[torch.Tensor | None],
        images: torch.Tensor,
        patch_token_start: int,
        frames_chunk_size: int | None = 8,
        return_fused: bool = False,
        # ALSO return the fused DPT trunk feature — (B, S, features, H/4, W/4),
        # pre-pos-embed, the tensor the gs branch decodes from — as the last tuple element.
        # The CausalFuse refine head pools these per-Gaussian (passing splat FEATURES, not
        # just params, follows SplatVoxel). Opt-in: the default return tuple is unchanged.
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if patch_token_start is None:
            raise ValueError("patch_token_start is required for DenseHead")
        if return_fused and not self.enable_gaussian:
            raise ValueError("return_fused is only supported on the gaussian head")

        _, num_frames, _, _, _ = images.shape

        if frames_chunk_size is None or frames_chunk_size >= num_frames:
            return self._forward_impl(aggregated_tokens_list, images, patch_token_start,
                                      None, None, return_fused)

        assert frames_chunk_size > 0

        depth_chunks = []
        depth_conf_chunks = []
        gs_chunks = []
        fused_chunks = []
        use_ckpt = self.use_checkpoint and torch.is_grad_enabled()
        for frames_start_idx in range(0, num_frames, frames_chunk_size):
            frames_end_idx = min(frames_start_idx + frames_chunk_size, num_frames)
            if use_ckpt:
                chunk_out = torch.utils.checkpoint.checkpoint(
                    self._forward_impl, aggregated_tokens_list, images, patch_token_start,
                    frames_start_idx, frames_end_idx, return_fused, use_reentrant=False,
                )
            else:
                chunk_out = self._forward_impl(
                    aggregated_tokens_list,
                    images,
                    patch_token_start,
                    frames_start_idx,
                    frames_end_idx,
                    return_fused,
                )
            depth_chunks.append(chunk_out[0])
            depth_conf_chunks.append(chunk_out[1])
            if self.enable_gaussian:
                gs_chunks.append(chunk_out[2])
            if return_fused:
                fused_chunks.append(chunk_out[3])

        depth = torch.cat(depth_chunks, dim=1)
        depth_conf = torch.cat(depth_conf_chunks, dim=1)
        if self.enable_gaussian:
            if return_fused:
                return depth, depth_conf, torch.cat(gs_chunks, dim=1), torch.cat(fused_chunks, dim=1)
            return depth, depth_conf, torch.cat(gs_chunks, dim=1)
        return depth, depth_conf

    def _forward_impl(
        self,
        aggregated_tokens_list: list[torch.Tensor | None],
        images: torch.Tensor,
        patch_token_start: int,
        frames_start_idx: int | None = None,
        frames_end_idx: int | None = None,
        return_fused: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if frames_start_idx is not None and frames_end_idx is not None:
            images = images[:, frames_start_idx:frames_end_idx].contiguous()

        batch_size, num_frames, _, height, width = images.shape
        patch_h, patch_w = height // self.patch_size, width // self.patch_size

        multi_scale_features = []
        for feature_idx, layer_idx in enumerate(self.intermediate_layer_idx):
            x = aggregated_tokens_list[layer_idx]
            if x is None:
                raise ValueError(f"Aggregator did not cache layer {layer_idx}, which DenseHead needs.")
            x = x[:, :, patch_token_start:]
            if frames_start_idx is not None and frames_end_idx is not None:
                x = x[:, frames_start_idx:frames_end_idx]
            if x.dtype != torch.float32:
                x = x.float()

            x = x.reshape(batch_size * num_frames, -1, x.shape[-1])
            x = self.norm(x)
            x = x.permute(0, 2, 1).reshape((x.shape[0], x.shape[-1], patch_h, patch_w))
            x = self.projects[feature_idx](x)
            x = self._apply_pos_embed(x, width, height)
            x = self.resize_layers[feature_idx](x)
            multi_scale_features.append(x)

        fused = self.scratch_forward(multi_scale_features)
        fused_depth = self._apply_pos_embed(fused, width, height)

        depth_logits = self.proj(fused_depth)
        depth_logits = F.pixel_shuffle(depth_logits, self.final_shuffle_factor)
        depth_logits = depth_logits.permute(0, 2, 3, 1)

        confidence_logits = self.proj_conf(fused_depth)
        confidence_logits = F.pixel_shuffle(confidence_logits, self.final_shuffle_factor)
        confidence_logits = confidence_logits.permute(0, 2, 3, 1).squeeze(-1)

        depth = torch.exp(depth_logits)
        depth_conf = 1.0 + torch.exp(confidence_logits)

        depth = depth.view(batch_size, num_frames, *depth.shape[1:])
        depth_conf = depth_conf.view(batch_size, num_frames, *depth_conf.shape[1:])

        if depth.dtype != torch.float32 or depth_conf.dtype != torch.float32:
            raise TypeError(f"DenseHead outputs must be fp32, got depth={depth.dtype}, conf={depth_conf.dtype}")

        if self.enable_gaussian:
            gs_params = self._forward_gaussian(fused, images, batch_size, num_frames, height, width)
            if return_fused:
                # The shared fused trunk (pre-pos-embed, the gs branch's decode
                # source) at its native H/4 resolution — cheap to keep for 64 frames
                # where the full-res gs_feat would be ~8.6 GB.
                fused_out = fused.view(batch_size, num_frames, *fused.shape[1:])
                return depth, depth_conf, gs_params, fused_out
            return depth, depth_conf, gs_params

        return depth, depth_conf

    def _apply_pos_embed(self, x: torch.Tensor, width: int, height: int, ratio: float = 0.1) -> torch.Tensor:
        patch_w = x.shape[-1]
        patch_h = x.shape[-2]
        pos_embed = create_uv_grid(patch_w, patch_h, aspect_ratio=width / height, dtype=x.dtype, device=x.device)
        pos_embed = position_grid_to_embed(pos_embed, x.shape[1])
        pos_embed = pos_embed * ratio
        pos_embed = pos_embed.permute(2, 0, 1)[None].expand(x.shape[0], -1, -1, -1)
        return x + pos_embed

    def _forward_gaussian(
        self,
        fused: torch.Tensor,
        images: torch.Tensor,
        batch_size: int,
        num_frames: int,
        height: int,
        width: int,
    ) -> torch.Tensor:
        """Predict per-pixel 3D-Gaussian params (B, S, H, W, gs_output_dim) from the
        shared fused DPT feature (pre-pos-embed) plus a raw-RGB direct branch."""
        images_flat = images.reshape(batch_size * num_frames, images.shape[-3], height, width)
        if self.gs_fullres_decode:
            gs_feat = custom_interpolate(fused, size=(height, width))
            gs_feat = gs_feat + self.gs_input_merger(images_flat)
            gs_feat = self._apply_pos_embed(gs_feat, width, height)
            gs_params = self.proj_gs(gs_feat)
        else:
            images_low = custom_interpolate(images_flat, size=tuple(fused.shape[-2:]))
            gs_feat = fused + self.gs_input_merger(images_low)
            gs_feat = self._apply_pos_embed(gs_feat, width, height)
            gs_params = self.proj_gs(gs_feat)
            gs_params = F.pixel_shuffle(gs_params, self.final_shuffle_factor)
        gs_params = gs_params.permute(0, 2, 3, 1)
        gs_params = gs_params.reshape(batch_size, num_frames, height, width, self.gs_output_dim)
        if gs_params.dtype != torch.float32:
            raise TypeError(f"DenseHead gaussian params must be fp32, got {gs_params.dtype}")
        return gs_params

    def scratch_forward(self, features: list[torch.Tensor]) -> torch.Tensor:
        layer_1, layer_2, layer_3, layer_4 = features

        layer_1_rn = self.scratch.layer1_rn(layer_1)
        layer_2_rn = self.scratch.layer2_rn(layer_2)
        layer_3_rn = self.scratch.layer3_rn(layer_3)
        layer_4_rn = self.scratch.layer4_rn(layer_4)

        out = self.scratch.refinenet4(layer_4_rn, size=layer_3_rn.shape[2:])
        out = self.scratch.refinenet3(out, layer_3_rn, size=layer_2_rn.shape[2:])
        out = self.scratch.refinenet2(out, layer_2_rn, size=layer_1_rn.shape[2:])
        return self.scratch.refinenet1(out, layer_1_rn, size=layer_1_rn.shape[2:])


def _make_dense_resize_layer(channels: int, resize_scale: float) -> nn.Module:
    if resize_scale == 1.0:
        return nn.Identity()

    if resize_scale == 0.5:
        return nn.Conv2d(
            in_channels=channels,
            out_channels=channels,
            kernel_size=3,
            stride=2,
            padding=1,
        )

    upsample_scale = int(resize_scale)
    return nn.ConvTranspose2d(
        in_channels=channels,
        out_channels=channels,
        kernel_size=upsample_scale,
        stride=upsample_scale,
        padding=0,
    )


def _make_prediction_head(in_channels: int, out_channels: int) -> nn.Module:
    return nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=True)


def _init_small_conf_prediction_head(proj: nn.Module) -> None:
    if not isinstance(proj, nn.Conv2d):
        raise TypeError(f"Unsupported confidence projection layer: {type(proj)}")

    nn.init.zeros_(proj.weight)
    if proj.bias is None:
        raise ValueError("Small confidence init requires a bias term for proj_conf")

    # With expp1 confidence activation this starts from conf ~= 1.05.
    nn.init.constant_(proj.bias, math.log(1.05 - 1.0))


def _make_fusion_block(features: int, has_residual: bool = True) -> nn.Module:
    return FeatureFusionBlock(
        features,
        nn.ReLU(inplace=False),
        has_residual=has_residual,
    )


def _make_scratch(in_shape: list[int], out_shape: int) -> nn.Module:
    scratch = nn.Module()
    scratch.layer1_rn = nn.Conv2d(in_shape[0], out_shape, kernel_size=3, stride=1, padding=1, bias=False)
    scratch.layer2_rn = nn.Conv2d(in_shape[1], out_shape, kernel_size=3, stride=1, padding=1, bias=False)
    scratch.layer3_rn = nn.Conv2d(in_shape[2], out_shape, kernel_size=3, stride=1, padding=1, bias=False)
    scratch.layer4_rn = nn.Conv2d(in_shape[3], out_shape, kernel_size=3, stride=1, padding=1, bias=False)
    return scratch


class ResidualConvUnit(nn.Module):
    def __init__(self, features: int, activation: nn.Module) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(features, features, kernel_size=3, stride=1, padding=1, bias=True)
        self.conv2 = nn.Conv2d(features, features, kernel_size=3, stride=1, padding=1, bias=True)
        self.activation = activation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.activation(x)
        out = self.conv1(out)
        out = self.activation(out)
        out = self.conv2(out)
        return out + x


class FeatureFusionBlock(nn.Module):
    def __init__(self, features: int, activation: nn.Module, has_residual: bool = True) -> None:
        super().__init__()
        self.out_conv = nn.Conv2d(features, features, kernel_size=1, stride=1, padding=0, bias=True)
        self.has_residual = has_residual
        if has_residual:
            self.resConfUnit1 = ResidualConvUnit(features, activation)
        self.resConfUnit2 = ResidualConvUnit(features, activation)

    def forward(self, x: torch.Tensor, residual: torch.Tensor | None = None, size: Tuple[int, int] | None = None) -> torch.Tensor:
        output = x
        if self.has_residual:
            if residual is None:
                raise ValueError("FeatureFusionBlock requires a residual tensor when has_residual=True")
            output = output + self.resConfUnit1(residual)

        output = self.resConfUnit2(output)
        output = custom_interpolate(output, size=size, mode="bilinear", align_corners=True)
        return self.out_conv(output)


def custom_interpolate(
    x: torch.Tensor,
    size: Tuple[int, int] | None = None,
    scale_factor: float | None = None,
    mode: str = "bilinear",
    align_corners: bool = True,
) -> torch.Tensor:
    if size is None:
        if scale_factor is None:
            raise ValueError("custom_interpolate requires either size or scale_factor")
        size = (
            int(x.shape[-2] * scale_factor),
            int(x.shape[-1] * scale_factor),
        )

    if tuple(x.shape[-2:]) == tuple(size):
        return x

    int_max = 1610612736
    input_elements = size[0] * size[1] * x.shape[0] * x.shape[1]
    if input_elements <= int_max:
        return F.interpolate(x, size=size, mode=mode, align_corners=align_corners)

    chunks = torch.chunk(x, chunks=(input_elements // int_max) + 1, dim=0)
    interpolated_chunks = [
        F.interpolate(
            chunk,
            size=size,
            mode=mode,
            align_corners=align_corners,
        )
        for chunk in chunks
    ]
    return torch.cat(interpolated_chunks, dim=0).contiguous()
