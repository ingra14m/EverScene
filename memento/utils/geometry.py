# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import numpy as np
import torch


def closed_form_inverse_se3(se3, R=None, T=None):
    """Invert a batch of 3x4 or 4x4 SE(3) matrices."""
    is_numpy = isinstance(se3, np.ndarray)

    if se3.shape[-2:] != (4, 4) and se3.shape[-2:] != (3, 4):
        raise ValueError(f"se3 must have shape (N, 4, 4) or (N, 3, 4), got {se3.shape}")

    if R is None:
        R = se3[:, :3, :3]
    if T is None:
        T = se3[:, :3, 3:]

    if is_numpy:
        R_t = np.transpose(R, (0, 2, 1))
        top_right = -np.matmul(R_t, T)
        inverted = np.tile(np.eye(4), (len(R), 1, 1))
    else:
        R_t = R.transpose(1, 2)
        top_right = -torch.bmm(R_t, T)
        inverted = torch.eye(4, device=R.device, dtype=R.dtype)[None].repeat(len(R), 1, 1)

    inverted[:, :3, :3] = R_t
    inverted[:, :3, 3:] = top_right
    return inverted


def batchify_unproject_depth_map_to_point_map(
    depth_map: torch.Tensor,
    extrinsics_cam: torch.Tensor,
    intrinsics_cam: torch.Tensor,
) -> torch.Tensor:
    """Unproject a batch of depth maps to 3D world points.

    Args:
        depth_map: ``(B, S, H, W, 1)`` or ``(B, S, H, W)`` metric depth.
        extrinsics_cam: ``(B, S, 3, 4)`` camera-from-world (w2c), OpenCV convention.
        intrinsics_cam: ``(B, S, 3, 3)`` pixel-unit intrinsics.

    Returns:
        ``(B, S, H, W, 3)`` world-space points.
    """
    if depth_map.dim() == 5:
        depth_map = depth_map.squeeze(-1)  # (B, S, H, W)

    batch_size, num_views = depth_map.shape[0], depth_map.shape[1]
    height, width = depth_map.shape[2:]

    intrinsics_cam = intrinsics_cam.flatten(0, 1)  # (B*S, 3, 3)
    extrinsics_cam = extrinsics_cam.flatten(0, 1)  # (B*S, 3, 4)
    depth_map = depth_map.flatten(0, 1)            # (B*S, H, W)

    fu = intrinsics_cam[:, 0, 0]
    fv = intrinsics_cam[:, 1, 1]
    cu = intrinsics_cam[:, 0, 2]
    cv = intrinsics_cam[:, 1, 2]

    n = batch_size * num_views
    u = torch.arange(width, device=depth_map.device, dtype=depth_map.dtype)[None, None, :].expand(n, height, width)
    v = torch.arange(height, device=depth_map.device, dtype=depth_map.dtype)[None, :, None].expand(n, height, width)

    x_cam = (u - cu[:, None, None]) * depth_map / fu[:, None, None]
    y_cam = (v - cv[:, None, None]) * depth_map / fv[:, None, None]
    z_cam = depth_map
    cam_coords = torch.stack((x_cam, y_cam, z_cam), dim=-1)  # (B*S, H, W, 3)

    cam_to_world = closed_form_inverse_se3(extrinsics_cam)  # (B*S, 4, 4)
    homo_pts = torch.cat((cam_coords, torch.ones_like(cam_coords[..., :1])), dim=-1).flatten(1, 2)  # (B*S, H*W, 4)
    world_coords = torch.bmm(cam_to_world, homo_pts.transpose(1, 2)).transpose(1, 2)[:, :, :3]
    return world_coords.view(batch_size, num_views, height, width, 3)
