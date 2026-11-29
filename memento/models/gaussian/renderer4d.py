# Portions adapted from 4DGT (CC BY-NC 4.0).

# 4D (FreeTimeGS-style) renderer. Ports the temporal core of the released 4DGT code
# (tlod/renderers/{gaussian_renderer_4D,tlod_renderer}.py): per query
# time, advect Gaussian means by a polynomial motion (ms3), rotate by a polynomial angular
# velocity (omega), gate opacity by a 1D temporal Gaussian, prune temporally-irrelevant
# Gaussians, then splat with gsplat. Flat per-Gaussian RGB (no SH).
#
# Each target view is rendered under torch.utils.checkpoint so that, during training, the
# render activations are recomputed in backward instead of retained -> peak memory scales
# with ONE render, not with the number of target views (same trick as 4DGT's
# auto_grad_checkpoint).

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from memento.utils.geometry import closed_form_inverse_se3
from memento.utils.rotation import axis_angle_to_quat, quat_mul

from .gaussians import Gaussians4D, build_covariance


class GaussianRenderer4D(nn.Module):
    """Render 4D Gaussians at per-target-view query timestamps."""

    def __init__(
        self,
        background_color: tuple[float, float, float] = (1.0, 1.0, 1.0),
        marginal_threshold: float = 0.05,
        opacity_threshold: float = 1e-4,
        use_checkpoint: bool = True,
        renderer: str = "3dgs",
    ) -> None:
        super().__init__()
        if renderer not in ("3dgs", "2dgs"):
            raise ValueError(f"renderer must be '3dgs' or '2dgs', got {renderer!r}")
        self.register_buffer(
            "background_color", torch.tensor(background_color, dtype=torch.float32), persistent=False
        )
        self.marginal_threshold = marginal_threshold
        self.opacity_threshold = opacity_threshold
        self.use_checkpoint = use_checkpoint
        self.renderer = renderer

    def _render_view(
        self,
        xyz, scale, rot, opac, color, t, cov_t, ms3, omega,  # per-Gaussian (N, ...)
        query_t, w2c_j, intr_px_j,                            # per-view
        width: int, height: int,
    ):
        """Render one target view at time ``query_t``. Returns (rgb, depth, alpha) as
        (1, C, H, W). Degrees are inferred from ms3/omega channel widths (like 4DGT)."""
        ms3_deg = ms3.shape[-1] // 3
        omega_deg = omega.shape[-1] // 3
        dt = query_t.float() - t                                  # (N,)
        dtc = dt[:, None]

        # Polynomial position motion: means_t = xyz + Σ_d ms3_d · dt^(d+1).
        means_t = xyz.clone()
        for d in range(ms3_deg):
            means_t = means_t + ms3[:, 3 * d : 3 * d + 3] * dtc ** (d + 1)

        # Polynomial angular velocity -> incremental rotation composed with the base quat.
        if omega_deg > 0:
            domega = torch.zeros_like(xyz)
            for d in range(omega_deg):
                domega = domega + omega[:, 3 * d : 3 * d + 3] * dtc ** (d + 1)
            dquat = axis_angle_to_quat(domega)                    # (N, 4) XYZW
            rot_t = quat_mul(rot, dquat)
            rot_t = rot_t / (rot_t.norm(dim=-1, keepdim=True) + 1e-8)
        else:
            rot_t = rot

        marginal = torch.exp(-0.5 * dt * dt / cov_t)              # temporal opacity
        opac_t = opac * marginal
        keep = (marginal > self.marginal_threshold) & (opac_t > self.opacity_threshold)
        if keep.sum() == 0:  # nothing alive at this time -> render background only
            keep = torch.zeros_like(keep)
            keep[0] = True

        if self.renderer == "3dgs":
            from gsplat import rasterization

            covars_t = build_covariance(scale[keep], rot_t[keep])
            rendering, alpha, _ = rasterization(
                means_t[keep],
                rot_t[keep],
                scale[keep],
                opac_t[keep],
                color[keep],
                w2c_j,
                intr_px_j,
                width,
                height,
                render_mode="RGB+D",
                packed=False,
                near_plane=1e-10,
                backgrounds=self.background_color.unsqueeze(0),
                radius_clip=0.1,
                covars=covars_t,
                rasterize_mode="classic",
            )
            rgb, depth = torch.split(rendering, [3, 1], dim=-1)
            rgb = rgb.clamp(0.0, 1.0)
            return (rgb.permute(0, 3, 1, 2), depth.permute(0, 3, 1, 2),
                    alpha.permute(0, 3, 1, 2))

        from gsplat.rendering import rasterization_2dgs

        # Gaussians4D stores quaternions as XYZW; gsplat's public 2DGS API expects WXYZ.
        rot_wxyz = rot_t[keep][..., [3, 0, 1, 2]]
        # RGB+D appends depth to the rasterized color channels, so gsplat requires a matching
        # four-channel background. The accumulated depth channel is ignored below in favor of
        # the native 2DGS median depth returned separately.
        background_rgbd = torch.cat((self.background_color, self.background_color.new_zeros(1)))
        rendering, alpha, normal, surface_normal, distort, median_depth, _ = rasterization_2dgs(
            means_t[keep],
            rot_wxyz,
            scale[keep],
            opac_t[keep],
            color[keep],
            w2c_j,
            intr_px_j,
            width,
            height,
            render_mode="RGB+D",
            packed=False,
            near_plane=1e-10,
            backgrounds=background_rgbd.unsqueeze(0),
            radius_clip=0.1,
            distloss=True,
            depth_mode="median",
        )
        rgb = rendering[..., :3].clamp(0.0, 1.0)
        # gsplat 1.4 squeezes the camera dimension from the depth-derived surface normal
        # while retaining it on every other return. This renderer always calls one view at a
        # time, so restore that dimension before the outer batch/view stack.
        if surface_normal is None:
            surface_normal = normal
        elif surface_normal.ndim == 3:
            surface_normal = surface_normal.unsqueeze(0)
        return (
            rgb.permute(0, 3, 1, 2),
            median_depth.permute(0, 3, 1, 2),
            alpha.permute(0, 3, 1, 2),
            normal.permute(0, 3, 1, 2),
            surface_normal.permute(0, 3, 1, 2),
            distort.permute(0, 3, 1, 2),
        )

    def forward(
        self,
        gaussians: Gaussians4D,
        extrinsics_c2w: torch.Tensor,    # (B, V, 4, 4) camera-to-world
        intrinsics_norm: torch.Tensor,   # (B, V, 3, 3) intrinsics normalized by (W, H)
        query_timestamps: torch.Tensor,  # (B, V) query time (seconds) for each target view
        image_shape: tuple[int, int],
        prefix_counts: torch.Tensor | None = None,  # (B, V) long: render view j with the FIRST
        # prefix_counts[i, j] Gaussians only (frame-major sets -> causal "only frames seen so
        # far" rendering). None = all Gaussians.
    ) -> dict[str, torch.Tensor]:
        from ._gsplat_shim import ensure_gsplat_loaded
        ensure_gsplat_loaded()  # load a prebuilt gsplat .so when no CUDA toolkit is present

        batch_size, num_views = intrinsics_norm.shape[:2]
        height, width = image_shape
        ckpt = self.use_checkpoint and torch.is_grad_enabled()
        # One sync up front instead of one per view.
        prefix_list = prefix_counts.tolist() if prefix_counts is not None else None

        imgs, depths, alphas = [], [], []
        normals, surface_normals, distorts = [], [], []
        for i in range(batch_size):
            xyz_i = gaussians.means[i].float()        # (N, 3)
            scale_i = gaussians.scales[i].float()
            rot_i = gaussians.rotations[i].float()
            opac_i = gaussians.opacities[i].reshape(-1).float()
            color_i = gaussians.colors[i].float()     # (N, 3) flat RGB
            t_i = gaussians.t[i].reshape(-1).float()
            cov_t_i = gaussians.cov_t[i].reshape(-1).float().clamp_min(1e-6)
            ms3_i = gaussians.ms3[i].float()          # (N, 3*ms3_deg)
            omega_i = gaussians.omega[i].float()      # (N, 3*omega_deg)  (may be (N, 0))
            n_total = xyz_i.shape[0]

            w2c_i = closed_form_inverse_se3(extrinsics_c2w[i].float())  # (V, 4, 4)
            intr_i = intrinsics_norm[i].float().clone()
            intr_i[:, 0] = intr_i[:, 0] * width
            intr_i[:, 1] = intr_i[:, 1] * height

            img_list, depth_list, alpha_list = [], [], []
            normal_list, surface_normal_list, distort_list = [], [], []
            for j in range(num_views):
                if prefix_list is not None:
                    n_j = max(1, min(int(prefix_list[i][j]), n_total))
                    gs_args = (xyz_i[:n_j], scale_i[:n_j], rot_i[:n_j], opac_i[:n_j],
                               color_i[:n_j], t_i[:n_j], cov_t_i[:n_j], ms3_i[:n_j], omega_i[:n_j])
                else:
                    gs_args = (xyz_i, scale_i, rot_i, opac_i, color_i, t_i, cov_t_i, ms3_i, omega_i)
                args = (*gs_args,
                        query_timestamps[i, j].float(), w2c_i[j : j + 1], intr_i[j : j + 1], width, height)
                if ckpt:
                    outputs = checkpoint(self._render_view, *args, use_reentrant=False)
                else:
                    outputs = self._render_view(*args)
                rgb, depth, alpha = outputs[:3]
                img_list.append(rgb)
                depth_list.append(depth)
                alpha_list.append(alpha)
                if self.renderer == "2dgs":
                    normal, surface_normal, distort = outputs[3:]
                    normal_list.append(normal)
                    surface_normal_list.append(surface_normal)
                    distort_list.append(distort)

            imgs.append(torch.cat(img_list, dim=0))
            depths.append(torch.cat(depth_list, dim=0))
            alphas.append(torch.cat(alpha_list, dim=0))
            if self.renderer == "2dgs":
                normals.append(torch.cat(normal_list, dim=0))
                surface_normals.append(torch.cat(surface_normal_list, dim=0))
                distorts.append(torch.cat(distort_list, dim=0))

        rendered = {
            "color": torch.stack(imgs),    # (B, V, 3, H, W)
            "depth": torch.stack(depths),  # (B, V, 1, H, W)
            "alpha": torch.stack(alphas),  # (B, V, 1, H, W)
        }
        if self.renderer == "2dgs":
            rendered.update({
                "normal": torch.stack(normals),
                "surface_normal": torch.stack(surface_normals),
                "distort": torch.stack(distorts),
            })
        return rendered
