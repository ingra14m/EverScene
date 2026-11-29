# Portions adapted from AnySplat (MIT, Copyright (c) 2025 Lihan Jiang and Yucheng Mao).

# Differentiable Gaussian renderer wrapping gsplat. Ported from AnySplat's
# DecoderSplattingCUDA (src/model/decoder/decoder_splatting_cuda.py).

from math import sqrt

import torch
import torch.nn as nn

from memento.utils.geometry import closed_form_inverse_se3

from .gaussians import Gaussians


class GaussianRenderer(nn.Module):
    """Render a ``Gaussians`` set into RGB + depth with the gsplat rasterizer."""

    def __init__(self, background_color: tuple[float, float, float] = (1.0, 1.0, 1.0)) -> None:
        super().__init__()
        self.register_buffer(
            "background_color",
            torch.tensor(background_color, dtype=torch.float32),
            persistent=False,
        )

    def forward(
        self,
        gaussians: Gaussians,
        extrinsics_c2w: torch.Tensor,    # (B, V, 4, 4) camera-to-world
        intrinsics_norm: torch.Tensor,   # (B, V, 3, 3) intrinsics normalized by (W, H)
        image_shape: tuple[int, int],
    ) -> dict[str, torch.Tensor]:
        # Imported lazily so the package is importable without gsplat installed.
        from gsplat import rasterization

        batch_size, num_views = intrinsics_norm.shape[:2]
        height, width = image_shape

        means = gaussians.means
        opacities = gaussians.opacities
        rotations = gaussians.rotations
        scales = gaussians.scales
        harmonics = gaussians.harmonics.permute(0, 1, 3, 2).contiguous()  # (B, N, d_sh, 3)
        covariances = gaussians.covariances

        imgs, depths, alphas = [], [], []
        for i in range(batch_size):
            xyz_i = means[i].float()
            feat_i = harmonics[i].float()
            covar_i = covariances[i].float()
            scale_i = scales[i].float()
            rot_i = rotations[i].float()
            opac_i = opacities[i].reshape(-1).float()

            w2c_i = closed_form_inverse_se3(extrinsics_c2w[i].float())  # (V, 4, 4); SE(3) transpose, NaN-safe
            intr_i = intrinsics_norm[i].float().clone()
            intr_i[:, 0] = intr_i[:, 0] * width
            intr_i[:, 1] = intr_i[:, 1] * height
            sh_degree = int(sqrt(feat_i.shape[-2])) - 1

            img_list, depth_list, alpha_list = [], [], []
            for j in range(num_views):
                rendering, alpha, _ = rasterization(
                    xyz_i,
                    rot_i,
                    scale_i,
                    opac_i,
                    feat_i,
                    w2c_i[j : j + 1],
                    intr_i[j : j + 1],
                    width,
                    height,
                    sh_degree=sh_degree,
                    render_mode="RGB+D",
                    packed=False,
                    near_plane=1e-10,
                    backgrounds=self.background_color.unsqueeze(0),
                    radius_clip=0.1,
                    covars=covar_i,
                    rasterize_mode="classic",
                )
                rgb, depth = torch.split(rendering, [3, 1], dim=-1)  # (1, H, W, 3/1)
                rgb = rgb.clamp(0.0, 1.0)
                img_list.append(rgb.permute(0, 3, 1, 2))       # (1, 3, H, W)
                depth_list.append(depth.permute(0, 3, 1, 2))   # (1, 1, H, W)
                alpha_list.append(alpha.permute(0, 3, 1, 2))   # (1, 1, H, W)

            imgs.append(torch.cat(img_list, dim=0))       # (V, 3, H, W)
            depths.append(torch.cat(depth_list, dim=0))   # (V, 1, H, W)
            alphas.append(torch.cat(alpha_list, dim=0))   # (V, 1, H, W)

        return {
            "color": torch.stack(imgs),    # (B, V, 3, H, W)
            "depth": torch.stack(depths),  # (B, V, 1, H, W)
            "alpha": torch.stack(alphas),  # (B, V, 1, H, W)
        }
