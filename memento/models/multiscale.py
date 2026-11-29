# Portions adapted from 4DGT (CC BY-NC 4.0).

"""TLoD-style multi-scale wrapper that makes 128-frame VGGT-Omega tractable.

The aggregator does ALL-TOKEN global inter-frame attention; at 128 frames x 512 res that is a
~133k-token O(N^2) attention that OOMs. 4DGT's tractability trick (``forward_global_local_detail``
in the temporal level-of-detail encoder of the released 4DGT code) is not a special
attention — it calls the SAME weight-shared encoder 3 times on strided frame-batches so the global
attention only ever spans ``T/local_split`` frames, at progressively coarser spatial resolution,
then CONCATENATES the three levels' per-pixel Gaussians:

    level    spatial         local_split   frames/aggregator-call (T=128)
    local    full-res        4             32   (full detail, few frames/attn)
    detail   1/2-res         2             64
    global   1/4-res         1             128  (all frames, 1/16 the pixels)

This wraps an existing warm-started aggregator + student-depth + gs heads — all WEIGHT-SHARED
across levels, so warm-start is trivial (no new transformer weights). Per level we build means by
unprojecting the level's student depth with the level's rescaled GT intrinsics, reduce density
with ``magic_filter`` (opacity-topk per 16x16 patch), then concat along the point dim and hand
the unified 4D Gaussian cloud to ``UnifiedGaussian4DAdapter`` -> ``GaussianRenderer4D``.

The frozen teacher runs ONCE (local level only) for the distill anchor + the metric depth-scale;
that ONE scale is shared to every level so the three clouds co-register; magic patch=16 (matches
the aggregator patch_size, divides 512/256/128 exactly).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as ckpt

from memento.models.gaussian.magic_filter import magic_filter
from memento.utils.geometry import (
    batchify_unproject_depth_map_to_point_map,
    closed_form_inverse_se3,
)

# (name, spatial_downsample, local_split). T must be divisible by every local_split.
LEVELS = (("local", 1, 4), ("detail", 2, 2), ("global", 4, 1))


def _split(x: torch.Tensor, ls: int) -> torch.Tensor:
    """(B, T, ...) -> (B*ls, T/ls, ...) contiguous temporal chunks (== 4DGT 'B (Ls Tx) -> (B Ls) Tx')."""
    b, t = x.shape[:2]
    return x.reshape(b, ls, t // ls, *x.shape[2:]).reshape(b * ls, t // ls, *x.shape[2:])


def _unsplit(x: torch.Tensor, b: int, ls: int) -> torch.Tensor:
    """(B*ls, T/ls, ...) -> (B, T, ...)."""
    tx = x.shape[1]
    return x.reshape(b, ls, tx, *x.shape[2:]).reshape(b, ls * tx, *x.shape[2:])


class MultiScale4D(nn.Module):
    """Multi-scale 4D Gaussian forward over a warm-started VGGTOmega (weight-shared aggregator+heads).

    Holds the model by reference (so its aggregator/heads stay the SAME warm-started weights) plus
    the 4D adapter. ``forward`` consumes the GT cameras+timestamps (like Gaussian4DPredictor) and
    returns the rendered-ready Gaussians4D + a predictions dict (depth/teacher_depth) for the loss.
    """

    def __init__(self, model: nn.Module, adapter: nn.Module, magic_num: int = 10, patch: int = 16,
                 level_checkpoint: bool = True) -> None:
        super().__init__()
        self.model = model            # VGGTOmega: aggregator, dense_head_student, gs_head, teacher_*
        self.adapter = adapter        # UnifiedGaussian4DAdapter (shared with the predictor)
        self.magic_num = magic_num
        self.patch = patch
        self.level_checkpoint = level_checkpoint

    # ---- one aggregator+heads pass at a given (already strided+split) input ----
    def _encode_level(self, images_lvl: torch.Tensor, patch_token_start_holder: list):
        """images_lvl: (B', Tx, 3, h, w) -> (student_depth (B',Tx,h,w,1), raw_gs (B',Tx,h,w,D4))."""
        amp = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        with torch.autocast(device_type="cuda", dtype=amp):
            tokens, pts = self.model.aggregator(images_lvl)
        with torch.autocast(device_type="cuda", enabled=False):
            s_out = self.model.dense_head_student(images=images_lvl, aggregated_tokens_list=tokens,
                                                  patch_token_start=pts, frames_chunk_size=4)
            gs_out = self.model.gs_head(images=images_lvl, aggregated_tokens_list=tokens,
                                        patch_token_start=pts, frames_chunk_size=4)
        return s_out[0].float(), gs_out[2].float()  # depth (B',Tx,h,w,1), raw (B',Tx,h,w,D4)

    def _level_means(self, depth: torch.Tensor, c2w_lvl: torch.Tensor, K_lvl: torch.Tensor,
                     scale) -> torch.Tensor:
        """Unproject a level's (B',Tx,h,w,1) depth with its rescaled GT cameras -> means (B',Tx,h,w,3)."""
        bp, tx = depth.shape[:2]
        d = depth * (scale if not torch.is_tensor(scale) else scale.reshape(-1, 1, 1, 1, 1))
        w2c = closed_form_inverse_se3(c2w_lvl.reshape(bp * tx, 4, 4))[:, :3, :].reshape(bp, tx, 3, 4)
        return batchify_unproject_depth_map_to_point_map(d, w2c, K_lvl)

    def forward(self, images, c2w, K_px, ts, image_shape, depth_scale=None):
        """images (B,T,3,H,W); c2w (B,T,4,4); K_px (B,T,3,3) pixels; ts (B,T). Returns
        (Gaussians4D, predictions{depth, teacher_depth, teacher_depth_conf, depth_conf})."""
        B, T, _, H, W = images.shape
        amp = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        preds: dict[str, torch.Tensor] = {}

        # ---- teacher ONCE, at the local level (full-res, split=4): distill anchor + metric scale ----
        local_split = LEVELS[0][2]
        if getattr(self.model, "teacher_aggregator", None) is not None:
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=amp):
                t_img = _split(images, local_split)
                t_tok, t_pts = self.model.teacher_aggregator(t_img)
                t_out = self.model.teacher_dense_head(images=t_img, aggregated_tokens_list=t_tok,
                                                      patch_token_start=t_pts, frames_chunk_size=4)
            preds["teacher_depth"] = _unsplit(t_out[0].float(), B, local_split)        # (B,T,H,W,1)
            preds["teacher_depth_conf"] = _unsplit(t_out[1].float(), B, local_split)

        # ---- depth_scale: computed ONCE (from teacher depth) and shared to ALL levels ----
        if depth_scale is None:
            with torch.no_grad():
                d_for = preds.get("teacher_depth")
                if d_for is None:
                    d_for = self._encode_level(_split(images, local_split), [])[0]
                d_med = d_for.reshape(B, -1).median(dim=1).values.clamp_min(1e-3)
                extent = (c2w[..., :3, 3].amax(1) - c2w[..., :3, 3].amin(1)).norm(dim=-1).clamp_min(0.5)
                scale = (extent / d_med)
        else:
            scale = depth_scale

        # ---- 3 levels: encode (split) -> unproject (level K) -> magic_filter -> collect ----
        means_all, raw_all, ts_all = [], [], []
        for name, down, ls in LEVELS:
            if down > 1:
                # Antialiased downsample (matches 4DGT's resize). Plain `[..., ::down, ::down]`
                # slicing aliases hard at 1/2 and 1/4 res, so the coarse levels' heads would see
                # (and bake into their Gaussians) high-frequency speckle.
                img_l = F.interpolate(images.flatten(0, 1), size=(H // down, W // down),
                                      mode="bilinear", align_corners=False, antialias=True)
                img_l = img_l.reshape(B, T, *img_l.shape[1:])
            else:
                img_l = images
            K_l = K_px.clone()
            if down > 1:
                K_l[..., 0, :] = K_px[..., 0, :] / down   # fx, cx
                K_l[..., 1, :] = K_px[..., 1, :] / down   # fy, cy
                # interpolate uses half-pixel-center resize semantics while our unproject puts
                # pixel centers at integer coords: cx' = (cx + 0.5)/down - 0.5. (Plain cx/down
                # is exact only for stride-slicing decimation.)
                K_l[..., 0, 2] = (K_px[..., 0, 2] + 0.5) / down - 0.5
                K_l[..., 1, 2] = (K_px[..., 1, 2] + 0.5) / down - 0.5
            img_s, c2w_s, K_s, ts_s = _split(img_l, ls), _split(c2w, ls), _split(K_l, ls), _split(ts, ls)
            # depth_scale is per-batch (B,); the split operates on (B*ls,...) so expand per group.
            scale_s = scale.repeat_interleave(ls) if torch.is_tensor(scale) else scale

            # NB: scale_s is passed as an explicit arg (NOT a closure capture) so checkpoint's
            # backward-recompute uses THIS level's scale — closing over the loop variable would
            # late-bind to the last level's scale and fail the recompute metadata check.
            def level_fn(img_s, c2w_s, K_s, scale_s):
                depth, raw = self._encode_level(img_s, [])
                means = self._level_means(depth, c2w_s, K_s, scale_s)
                return depth, means, raw

            if self.level_checkpoint and self.training and torch.is_grad_enabled():
                depth_s, means_s, raw_s = ckpt.checkpoint(level_fn, img_s, c2w_s, K_s, scale_s, use_reentrant=False)
            else:
                depth_s, means_s, raw_s = level_fn(img_s, c2w_s, K_s, scale_s)

            means = _unsplit(means_s, B, ls)                                  # (B,T,h,w,3)
            raw = _unsplit(raw_s, B, ls)                                      # (B,T,h,w,D4)
            ts_l = ts                                                         # (B,T) per-frame
            mk, rk, tk = magic_filter(means, raw, ts_l, patch=self.patch, magic_num=self.magic_num)
            means_all.append(mk); raw_all.append(rk); ts_all.append(tk)
            if name == "local":  # full-res student depth is the distill target (matches teacher_depth)
                preds["depth"] = _unsplit(depth_s, B, ls)
                preds["depth_conf"] = preds.get("teacher_depth_conf", preds["depth"][..., 0])

        means = torch.cat(means_all, dim=1)
        raw = torch.cat(raw_all, dim=1)
        frame_ts = torch.cat(ts_all, dim=1)
        gaussians = self.adapter(means, raw, frame_ts)
        return gaussians, preds
