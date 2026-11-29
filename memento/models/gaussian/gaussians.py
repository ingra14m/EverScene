# Portions adapted from 4DGT (CC BY-NC 4.0).

from dataclasses import dataclass

import torch

from memento.utils.rotation import quat_to_mat


@dataclass
class Gaussians:
    """A set of 3D Gaussians.

    Leading dims are arbitrary (typically ``(B, N)`` where ``N`` is the number of
    Gaussians, i.e. ``S * H * W`` pixel-aligned Gaussians from ``S`` context views).
    """

    means: torch.Tensor        # (..., 3)
    covariances: torch.Tensor  # (..., 3, 3) world-space
    harmonics: torch.Tensor    # (..., 3, d_sh) spherical-harmonics colour
    opacities: torch.Tensor    # (...,)
    scales: torch.Tensor       # (..., 3)
    rotations: torch.Tensor    # (..., 4) quaternion, XYZW scalar-last


@dataclass
class Gaussians4D:
    """A set of FreeTimeGS-style 4D Gaussians (ported from 4DGT, arXiv 2506.08015).

    Each Gaussian additionally carries a temporal center ``t`` (seconds), a temporal
    extent ``cov_t`` (variance of the 1D temporal-opacity Gaussian), a polynomial motion
    ``ms3`` and an angular-velocity ``omega``. At a query time ``t_q`` (dt = t_q - t) the
    renderer advects the position by ``Σ_i ms3_i·dt^(i+1)`` and rotates by the quaternion
    of ``Σ_i omega_i·dt^(i+1)``, then scales opacity by ``exp(-0.5*dt^2 / cov_t)``. With
    ``ms3`` of width 3 and ``omega`` empty this degrades to linear velocity + no rotation.
    Colour is flat per-Gaussian RGB (no SH), as in 4DGT.
    """

    means: torch.Tensor        # (B, N, 3) world-space position at time t
    scales: torch.Tensor       # (B, N, 3)
    rotations: torch.Tensor    # (B, N, 4) quaternion, XYZW scalar-last
    opacities: torch.Tensor    # (B, N)
    colors: torch.Tensor       # (B, N, 3) flat RGB in [0, 1]
    t: torch.Tensor            # (B, N) temporal center (seconds)
    cov_t: torch.Tensor        # (B, N) temporal variance (lifespan)
    ms3: torch.Tensor          # (B, N, 3*ms3_deg) polynomial position-motion coeffs (m/s^i)
    omega: torch.Tensor        # (B, N, 3*omega_deg) polynomial angular-velocity coeffs (rad/s^i)


def build_covariance(scale: torch.Tensor, rotation_xyzw: torch.Tensor) -> torch.Tensor:
    """World-space 3x3 covariance from per-Gaussian scale and (XYZW) quaternion.

    cov = R diag(s)^2 R^T, computed as ``(R @ S) @ (R @ S)^T`` with ``S = diag(s)``.
    """
    scale = scale.diag_embed()             # (..., 3, 3)
    rotation = quat_to_mat(rotation_xyzw)  # (..., 3, 3)
    m = rotation @ scale
    return m @ m.transpose(-1, -2)
