import torch
import torch.nn as nn

from memento.utils.geometry import (
    batchify_unproject_depth_map_to_point_map,
    closed_form_inverse_se3,
)
from memento.utils.pose_enc import encoding_to_camera

from .adapter import UnifiedGaussian4DAdapter, UnifiedGaussianAdapter
from .gaussians import Gaussians, Gaussians4D
from .magic_filter import magic_filter


class GaussianPredictor(nn.Module):
    """Turn a VGGT-Omega ``predictions`` dict into a renderable ``Gaussians`` set.

    Means come exclusively from unprojecting the predicted depth with the predicted
    camera (VGGT-Omega has no point head). The per-pixel ``gaussian_params`` split as
    ``1 opacity | adapter.d_in (= 3 scale + 4 quat + 3*(sh+1)^2 SH)``.
    """

    def __init__(self, sh_degree: int = 4, detach_means: bool = True) -> None:
        super().__init__()
        self.adapter = UnifiedGaussianAdapter(sh_degree=sh_degree)
        self.detach_means = detach_means
        self.raw_gs_dim = 1 + self.adapter.d_in  # 1 opacity + 82 = 83 (for sh=4)

    @property
    def gs_output_dim(self) -> int:
        return self.raw_gs_dim

    def forward(
        self,
        predictions: dict[str, torch.Tensor],
        image_shape: tuple[int, int],
    ) -> tuple[Gaussians, dict[str, torch.Tensor]]:
        height, width = image_shape
        pose_enc = predictions["pose_enc"]            # (B, S, 9)
        depth = predictions["depth"]                  # (B, S, H, W, 1)
        gs = predictions["gaussian_params"]           # (B, S, H, W, 84)
        batch_size, num_views = pose_enc.shape[:2]

        # w2c (3x4, OpenCV) + pixel-unit intrinsics.
        extrinsics, intrinsics = encoding_to_camera(pose_enc, image_shape)

        means = batchify_unproject_depth_map_to_point_map(depth, extrinsics, intrinsics)  # (B,S,H,W,3)
        if self.detach_means:
            means = means.detach()

        opacity = torch.sigmoid(gs[..., 0])               # (B,S,H,W)
        raw = gs[..., 1 : self.raw_gs_dim]                # (B,S,H,W,adapter.d_in)

        # Merge all context-view pixels into one Gaussian set per batch element.
        num_gaussians = num_views * height * width
        means = means.reshape(batch_size, num_gaussians, 3)
        opacity = opacity.reshape(batch_size, num_gaussians)
        raw = raw.reshape(batch_size, num_gaussians, raw.shape[-1])

        gaussians = self.adapter(means, opacity, raw)

        # Cameras for the renderer: c2w (4x4) + intrinsics normalized by (W, H).
        c2w = closed_form_inverse_se3(extrinsics.reshape(batch_size * num_views, 3, 4))
        c2w = c2w.reshape(batch_size, num_views, 4, 4)
        intrinsics_norm = intrinsics.clone()
        intrinsics_norm[..., 0, :] = intrinsics[..., 0, :] / width
        intrinsics_norm[..., 1, :] = intrinsics[..., 1, :] / height

        cameras = {
            "extrinsics_c2w": c2w,
            "intrinsics_norm": intrinsics_norm,
        }
        return gaussians, cameras


class Gaussian4DPredictor(nn.Module):
    """Turn VGGT-Omega ``predictions`` + GT cameras + per-frame timestamps into a
    FreeTimeGS-style ``Gaussians4D`` set (GT-pose mode).

    Means are the depth-unprojected world points in the GT (metric) frame, scaled by
    ``depth_scale`` to reconcile VGGT-Omega's up-to-scale depth with the metric GT poses.
    The head's 16-channel output is activated by ``UnifiedGaussian4DAdapter``; the temporal
    center ``t`` is the per-frame timestamp plus a small predicted residual.
    """

    def __init__(self, gaussian_stride: int = 1, magic_num: int = 0, magic_patch: int = 16,
                 magic_coverage: int = 0, **adapter_kwargs) -> None:
        """magic_num > 0 enables per-frame opacity-top-k density reduction (the same
        magic_filter the TLoD multiscale path uses) INSTEAD of stride decimation: keep the
        magic_num most-opaque pixels per magic_patch x magic_patch block per frame. Output
        stays frame-major with an equal Gaussian count per frame, so causal prefix slicing
        (first c frames == first c*N_pf Gaussians) remains valid."""
        super().__init__()
        assert not (magic_num > 0 and gaussian_stride > 1), \
            "magic_num and gaussian_stride>1 are mutually exclusive density reducers"
        self.gaussian_stride = gaussian_stride
        self.magic_num = magic_num
        self.magic_patch = magic_patch
        self.magic_coverage = magic_coverage
        self.adapter = UnifiedGaussian4DAdapter(**adapter_kwargs)

    @staticmethod
    def _gather_pixel_rgb(images: torch.Tensor, src: torch.Tensor) -> torch.Tensor:
        """(B,S,3,H,W) images + (B,N,3) source ids -> (B,N,3) each Gaussian's own pixel.

        ``src`` rows are (frame, row, col) in EXACTLY the order the adapter consumes, so
        row n here is Gaussian n. Permuting to channel-last first keeps this pure basic
        advanced indexing; mixing a slice into the middle of an advanced index silently
        reorders the output dims.
        """
        b = torch.arange(src.shape[0], device=src.device).view(-1, 1).expand(src.shape[:2])
        chw_last = images.permute(0, 1, 3, 4, 2)          # (B,S,H,W,3)
        return chw_last[b, src[..., 0], src[..., 1], src[..., 2]].clamp(0.0, 1.0)

    @staticmethod
    def _source_ids(idx: torch.Tensor, patch: int) -> torch.Tensor:
        """magic_filter selection ``idx`` (B, T, Nh, Nw, k; patch-local pixel ids) ->
        per-Gaussian source ids (B, N, 3) long = (frame, pixel_row, pixel_col), flattened in
        EXACTLY magic_filter's reshape order (T, Nh, Nw, k) so row n here corresponds to
        Gaussian n in ``means_k``/the adapter output. Validated by the exactness test in
        tests/data/test_flow_priors.py (a wrong unravel yields valid-range ids and would fail
        SILENTLY otherwise)."""
        B, T, Nh, Nw, k = idx.shape
        dev = idx.device
        rows = torch.arange(Nh, device=dev).view(1, 1, Nh, 1, 1) * patch + idx // patch
        cols = torch.arange(Nw, device=dev).view(1, 1, 1, Nw, 1) * patch + idx % patch
        frames = torch.arange(T, device=dev).view(1, T, 1, 1, 1).expand(B, T, Nh, Nw, k)
        src = torch.stack([frames, rows.expand_as(frames), cols.expand_as(frames)], dim=-1)
        return src.reshape(B, T * Nh * Nw * k, 3)

    def forward(
        self,
        predictions: dict[str, torch.Tensor],
        extrinsics_c2w: torch.Tensor,    # (B, S, 4, 4) GT camera-to-world (input views)
        intrinsics_px: torch.Tensor,     # (B, S, 3, 3) GT intrinsics in PIXELS
        timestamps: torch.Tensor,        # (B, S) per-frame time, seconds from clip start
        image_shape: tuple[int, int],
        depth_scale: torch.Tensor | float | None = 1.0,
        return_source_ids: bool = False,
        pixel_colors: torch.Tensor | None = None,   # (B, S, 3, H, W) input images in
        #   [0,1]: decode colour as source pixel + predicted residual instead of an
        #   absolute sigmoid. None -> absolute colour decode.
        # return_source_ids: ALSO return per-Gaussian source ids (B, N, 3) long =
        # (input frame, pixel row, pixel col) — the provenance the flow-keyed covt gate
        # samples the loader's residual-flow maps at. Opt-in: the default return stays a
        # bare Gaussians4D, and Gaussians4D itself must NOT grow fields (it is the fixed
        # dataclass that streaming.py's _G_FIELDS mirrors).
    ) -> Gaussians4D:
        height, width = image_shape
        depth = predictions["depth"]                  # (B, S, H, W, 1)
        gs = predictions["gaussian_params"]           # (B, S, H, W, 16)
        batch_size, num_views = depth.shape[:2]

        # VGGT-Omega depth is up-to-scale; GT poses are metric. Align with a scene scale.
        # depth_scale=None -> per-sample auto-scale = (GT translation extent)/(median depth),
        # which self-aligns each sample and needs no learnable parameter (feed-forward).
        # Anchor the median to the FROZEN teacher depth (stationary) when available, so a
        # trainable student depth doesn't shift the metric scale every step (feedback loop ->
        # oscillation). Falls back to the (student) depth if there is no teacher.
        if depth_scale is None:
            with torch.no_grad():
                d_for_scale = predictions.get("teacher_depth", depth)
                d_med = d_for_scale.reshape(batch_size, -1).median(dim=1).values.clamp_min(1e-3)  # (B,)
                trans = extrinsics_c2w[..., :3, 3]                                           # (B,S,3)
                extent = (trans.amax(1) - trans.amin(1)).norm(dim=-1).clamp_min(0.5)         # (B,)
                scale = (extent / d_med)
        else:
            scale = depth_scale
        if torch.is_tensor(scale):
            scale = scale.reshape(batch_size, 1, 1, 1, 1)
        depth = depth * scale

        # Unproject in the GT frame: batchify_unproject wants w2c (3x4); GT poses are c2w.
        w2c = closed_form_inverse_se3(extrinsics_c2w.reshape(batch_size * num_views, 4, 4))
        w2c = w2c[:, :3, :].reshape(batch_size, num_views, 3, 4)
        means = batchify_unproject_depth_map_to_point_map(depth, w2c, intrinsics_px)  # (B,S,H,W,3)

        # Footprint-relative scales: each pixel's world footprint at its depth,
        # d/f, in the SAME (scaled) units as means — the adapter turns it into a
        # per-Gaussian adaptive scale band. None unless the adapter opts in.
        footprint_map = None
        if self.adapter.scale_footprint:
            fx = intrinsics_px[..., 0, 0].clamp_min(1e-6)            # (B, S)
            footprint_map = depth[..., 0] / fx[:, :, None, None]     # (B, S, H, W)

        # Opacity-aware density reduction (magic_num > 0): per-frame top-k on the opacity
        # logit (gs[..., 0], pre-sigmoid — monotone with the adapter's sigmoid). magic_filter
        # gathers means+raw by ONE index and broadcasts the per-frame timestamps, returning
        # frame-major flattened tensors ready for the adapter.
        if self.magic_num > 0:
            need_idx = return_source_ids or footprint_map is not None
            if need_idx:
                means_k, raw_k, ts_k, idx = magic_filter(
                    means, gs, timestamps, patch=self.magic_patch, magic_num=self.magic_num,
                    coverage=self.magic_coverage, return_idx=True)
                src = self._source_ids(idx, self.magic_patch)
                fp_k = None
                if footprint_map is not None:
                    b_idx = torch.arange(batch_size, device=src.device
                                         ).view(-1, 1).expand(src.shape[:2])
                    fp_k = footprint_map[b_idx, src[..., 0], src[..., 1], src[..., 2]]
                base = (self._gather_pixel_rgb(pixel_colors, src)
                        if pixel_colors is not None else None)
                out = self.adapter(means_k, raw_k, ts_k, footprint=fp_k, pixel_base=base)
                return (out, src) if return_source_ids else out
            if pixel_colors is not None:
                raise ValueError(
                    "pixel_colors needs per-Gaussian source ids, which this branch does "
                    "not compute; pixel_colors requires scale_footprint (or return_source_ids) "
                    "so the footprint path supplies them")
            means_k, raw_k, ts_k = magic_filter(
                means, gs, timestamps, patch=self.magic_patch, magic_num=self.magic_num,
                coverage=self.magic_coverage)
            return self.adapter(means_k, raw_k, ts_k)

        # Per-Gaussian frame timestamp (broadcast the per-frame time over pixels).
        frame_ts = timestamps[:, :, None, None].expand(batch_size, num_views, height, width)
        fp_flat = None

        # Spatial decimation: keep 1 Gaussian per (stride x stride) block so the total count
        # is num_views * (H/s) * (W/s) instead of num_views*H*W. This bounds render cost (gsplat
        # rasterizes ~all Gaussians per view) for many-input/high-res clips and yields a more
        # compact representation — analogous to 4DGT's per-patch "magic" sub-sample
        # (~1 of every ~16-20 pixels).
        s = self.gaussian_stride
        if s > 1:
            means = means[:, :, ::s, ::s, :]
            gs = gs[:, :, ::s, ::s, :]
            frame_ts = frame_ts[:, :, ::s, ::s]
            if footprint_map is not None:
                footprint_map = footprint_map[:, :, ::s, ::s]
        h_d, w_d = means.shape[2], means.shape[3]

        num_gaussians = num_views * h_d * w_d
        means = means.reshape(batch_size, num_gaussians, 3)
        raw = gs.reshape(batch_size, num_gaussians, gs.shape[-1])
        frame_ts = frame_ts.reshape(batch_size, num_gaussians)
        if footprint_map is not None:
            fp_flat = footprint_map.reshape(batch_size, num_gaussians)

        if return_source_ids:
            # Stride/dense path: source pixels are the strided grid, frame-major like the
            # reshape above (S, h_d, w_d).
            dev = means.device
            rr = torch.arange(0, height, s if s > 1 else 1, device=dev)[:h_d]
            cc = torch.arange(0, width, s if s > 1 else 1, device=dev)[:w_d]
            fr = torch.arange(num_views, device=dev).view(num_views, 1, 1)
            src = torch.stack([fr.expand(num_views, h_d, w_d),
                               rr.view(1, h_d, 1).expand(num_views, h_d, w_d),
                               cc.view(1, 1, w_d).expand(num_views, h_d, w_d)], dim=-1)
            src = src.reshape(1, num_gaussians, 3).expand(batch_size, num_gaussians, 3)
            base = (self._gather_pixel_rgb(pixel_colors, src)
                    if pixel_colors is not None else None)
            return self.adapter(means, raw, frame_ts, footprint=fp_flat,
                                pixel_base=base), src

        if pixel_colors is not None:
            raise ValueError("pixel_colors requires the source-id path; enable "
                             "scale_footprint or return_source_ids")
        return self.adapter(means, raw, frame_ts, footprint=fp_flat)
