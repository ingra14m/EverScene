# Portions adapted from 4DGT (CC BY-NC 4.0).

"""Camera paths for causal 4D replay demo videos.

The replay path places a configurable number of novel target views uniformly between
adjacent input cameras.  A freeze path can replace one or more replay frames with short
closed spirals whose timestamps and causal Gaussian prefixes remain fixed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from memento.utils.rotation import mat_to_quat, quat_to_mat


@dataclass(frozen=True)
class FreezeEvent:
    """One fixed-time camera orbit inserted into a replay path."""

    fraction: float
    replay_index: int
    output_index: int
    timestamp: float


@dataclass(frozen=True)
class DemoPath:
    """One ordered render path in the source camera coordinate system."""

    c2w: torch.Tensor
    intrinsics_px: torch.Tensor
    timestamps: torch.Tensor
    visible_inputs: torch.Tensor
    replay_indices: torch.Tensor
    fps: float
    freeze_index: int | None = None
    freeze_timestamp: float | None = None
    freeze_events: tuple[FreezeEvent, ...] = ()


def _validate_track(c2w: torch.Tensor, intrinsics_px: torch.Tensor,
                    timestamps: torch.Tensor) -> None:
    if c2w.ndim != 3 or c2w.shape[-2:] != (4, 4):
        raise ValueError(f"c2w must be [S,4,4], got {tuple(c2w.shape)}")
    if intrinsics_px.shape != (len(c2w), 3, 3):
        raise ValueError(
            f"intrinsics_px must be [S,3,3], got {tuple(intrinsics_px.shape)}")
    if timestamps.shape != (len(c2w),):
        raise ValueError(f"timestamps must be [S], got {tuple(timestamps.shape)}")
    if len(c2w) < 2:
        raise ValueError("a demo camera track needs at least two input views")
    if not all(torch.isfinite(value).all()
               for value in (c2w, intrinsics_px, timestamps)):
        raise ValueError("camera track contains NaN or infinity")
    if bool((timestamps[1:] <= timestamps[:-1]).any()):
        raise ValueError("camera timestamps must be strictly increasing")


def _slerp_xyzw(q0: torch.Tensor, q1: torch.Tensor,
                alpha: torch.Tensor) -> torch.Tensor:
    """Shortest-arc quaternion SLERP for scalar-last XYZW quaternions."""

    q0 = F.normalize(q0, dim=-1)
    q1 = F.normalize(q1, dim=-1)
    dot = (q0 * q1).sum(dim=-1, keepdim=True)
    q1 = torch.where(dot < 0, -q1, q1)
    dot = dot.abs().clamp(max=1.0)
    near = dot > 0.9995
    linear = F.normalize(q0 + alpha * (q1 - q0), dim=-1)
    theta = torch.acos(dot)
    denominator = torch.sin(theta).clamp_min(1e-12)
    spherical = (
        torch.sin((1 - alpha) * theta) / denominator * q0
        + torch.sin(alpha * theta) / denominator * q1
    )
    return F.normalize(torch.where(near, linear, spherical), dim=-1)


def interpolate_camera_track(
    c2w: torch.Tensor,
    intrinsics_px: torch.Tensor,
    timestamps: torch.Tensor,
    query_timestamps: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Interpolate a C2W/K trajectory at arbitrary in-range timestamps."""

    _validate_track(c2w, intrinsics_px, timestamps)
    query = query_timestamps.to(dtype=timestamps.dtype, device=timestamps.device)
    if query.ndim != 1:
        raise ValueError(f"query_timestamps must be [V], got {tuple(query.shape)}")
    if len(query) and (float(query.min()) < float(timestamps[0])
                       or float(query.max()) > float(timestamps[-1])):
        raise ValueError("camera interpolation would extrapolate outside the input track")

    right = torch.searchsorted(timestamps.contiguous(), query.contiguous(), right=False)
    right = right.clamp(max=len(timestamps) - 1)
    exact = timestamps.index_select(0, right) == query
    left = torch.where(exact, right, (right - 1).clamp(min=0))
    t0 = timestamps.index_select(0, left)
    t1 = timestamps.index_select(0, right)
    alpha = torch.where(t1 > t0, (query - t0) / (t1 - t0), torch.zeros_like(query))

    c0, c1 = c2w.index_select(0, left), c2w.index_select(0, right)
    k0 = intrinsics_px.index_select(0, left)
    k1 = intrinsics_px.index_select(0, right)
    q0, q1 = mat_to_quat(c0[:, :3, :3]), mat_to_quat(c1[:, :3, :3])
    rotation = quat_to_mat(_slerp_xyzw(q0, q1, alpha[:, None]))
    weight = alpha[:, None]
    translation = (1 - weight) * c0[:, :3, 3] + weight * c1[:, :3, 3]

    result_c2w = torch.eye(4, dtype=c2w.dtype, device=c2w.device).repeat(len(query), 1, 1)
    result_c2w[:, :3, :3] = rotation
    result_c2w[:, :3, 3] = translation
    result_k = (1 - weight[:, None]) * k0 + weight[:, None] * k1
    endpoint = left == right
    if bool(endpoint.any()):
        result_c2w[endpoint] = c0[endpoint]
        result_k[endpoint] = k0[endpoint]
    return result_c2w, result_k


def causal_visible_inputs(input_timestamps: torch.Tensor,
                          query_timestamps: torch.Tensor,
                          anchor_frames: int) -> torch.Tensor:
    """Number of input emissions visible at each causal replay timestamp."""

    if anchor_frames <= 0 or anchor_frames > len(input_timestamps):
        raise ValueError(
            f"anchor_frames={anchor_frames} is invalid for {len(input_timestamps)} inputs")
    visible = torch.searchsorted(
        input_timestamps.contiguous(), query_timestamps.contiguous(), right=True)
    return visible.clamp(min=anchor_frames, max=len(input_timestamps)).long()


def build_replay_path(
    input_c2w: torch.Tensor,
    input_k: torch.Tensor,
    input_timestamps: torch.Tensor,
    *,
    targets_per_input_gap: int = 2,
    anchor_frames: int = 8,
    trailing_timestamp: float | None = None,
    trailing_c2w: torch.Tensor | None = None,
    trailing_intrinsics_px: torch.Tensor | None = None,
) -> DemoPath:
    """Build a uniform replay with novel target views between every pair of inputs.

    ``targets_per_input_gap=2`` produces ``input, target@1/3, target@2/3, input``,
    one more target per gap than the evaluation protocol's single midpoint.
    """

    _validate_track(input_c2w, input_k, input_timestamps)
    if targets_per_input_gap < 1:
        raise ValueError("targets_per_input_gap must be positive")
    subdivisions = targets_per_input_gap + 1
    query_parts = []
    for index in range(len(input_timestamps) - 1):
        start, stop = input_timestamps[index], input_timestamps[index + 1]
        fractions = torch.arange(
            subdivisions, dtype=input_timestamps.dtype, device=input_timestamps.device
        ) / subdivisions
        query_parts.append(start + fractions * (stop - start))
    query_parts.append(input_timestamps[-1:])
    query_t = torch.cat(query_parts)

    has_trailing = trailing_timestamp is not None
    if has_trailing:
        if trailing_c2w is None or trailing_intrinsics_px is None:
            raise ValueError("a trailing timestamp requires its camera and intrinsics")
        if trailing_c2w.shape != (4, 4) or trailing_intrinsics_px.shape != (3, 3):
            raise ValueError("trailing camera must be [4,4] and intrinsics must be [3,3]")
        trailing = input_timestamps.new_tensor([trailing_timestamp])
        if float(trailing[0]) > float(input_timestamps[-1]):
            query_t = torch.cat([query_t, trailing])
        else:
            has_trailing = False

    query_c2w, query_k = interpolate_camera_track(
        input_c2w, input_k, input_timestamps, query_t.clamp(max=input_timestamps[-1]))
    # The final evaluator target lies one native half-step after the last input. Preserve
    # its measured camera rather than extrapolating the even-input trajectory.
    if has_trailing:
        query_c2w[-1] = trailing_c2w.to(query_c2w)
        query_k[-1] = trailing_intrinsics_px.to(query_k)
    visible = causal_visible_inputs(input_timestamps, query_t, anchor_frames)
    duration = float(query_t[-1] - query_t[0])
    fps = ((len(query_t) - 1) / duration) if duration > 0 else 30.0
    replay_indices = torch.arange(len(query_t), dtype=torch.long, device=query_t.device)
    return DemoPath(
        c2w=query_c2w,
        intrinsics_px=query_k,
        timestamps=query_t,
        visible_inputs=visible,
        replay_indices=replay_indices,
        fps=float(fps),
    )


def _normalize(vector: torch.Tensor) -> torch.Tensor:
    return vector / vector.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def center_of_attention(c2w: torch.Tensor) -> torch.Tensor:
    """Weighted closest-point estimate used by 4DGT's spiral implementation."""

    origins = c2w[:, :3, 3].double()
    directions = _normalize(c2w[:, :3, 2].double())
    cross = torch.cross(directions[:, None], directions[None], dim=-1)
    weights = cross.square().sum(dim=-1)
    delta = origins[None] - origins[:, None]
    db = directions[None].expand_as(delta)
    da = directions[:, None].expand_as(delta)
    ta = torch.linalg.det(torch.stack([delta, db, cross], dim=-1)) / (weights + 1e-8)
    tb = torch.linalg.det(torch.stack([delta, da, cross], dim=-1)) / (weights + 1e-8)
    closest = (
        origins[:, None] + ta[..., None] * directions[:, None]
        + origins[None] + tb[..., None] * directions[None]
    ) * 0.5
    total_weight = weights.sum()
    if float(total_weight) < 1e-8:
        return origins.mean(dim=0).to(c2w)
    return ((closest * weights[..., None]).sum(dim=(0, 1))
            / total_weight).to(c2w)


def build_spiral_cameras(
    event_c2w: torch.Tensor,
    local_c2w: torch.Tensor,
    *,
    num_frames: int,
    radii: tuple[float, float, float] = (0.05, 0.05, 0.005),
    rotations: float = 1.0,
    zrate: float = 0.5,
    min_focal: float = 0.5,
    smooth_loop: bool = True,
) -> torch.Tensor:
    """Generate a small fixed-time orbit adapted from 4DGT's spiral camera path.

    The optional sine-squared envelope makes the path start and end exactly at the
    original camera, avoiding the radius-sized entry/exit jump of 4DGT's helper.
    """

    if event_c2w.shape != (4, 4):
        raise ValueError(f"event_c2w must be [4,4], got {tuple(event_c2w.shape)}")
    if local_c2w.ndim != 3 or local_c2w.shape[-2:] != (4, 4) or len(local_c2w) < 2:
        raise ValueError("local_c2w must contain at least two [4,4] cameras")
    if num_frames < 3:
        raise ValueError("spiral needs at least three frames")
    if rotations <= 0 or min(radii) < 0:
        raise ValueError("spiral rotations must be positive and radii non-negative")

    dtype, device = event_c2w.dtype, event_c2w.device
    event = event_c2w[:3, :4]
    center = event[:, 3]
    up = -_normalize(local_c2w[:, :3, 1].sum(dim=0))
    attention = center_of_attention(local_c2w)
    focal = max(min_focal, float(torch.linalg.vector_norm(attention - center)))
    lookat = center + event[:, 2] * focal
    radius = torch.tensor(radii, dtype=dtype, device=device)

    output = torch.eye(4, dtype=dtype, device=device).repeat(num_frames, 1, 1)
    for index in range(num_frames):
        u = index / (num_frames - 1)
        theta = 2.0 * math.pi * rotations * u
        envelope = math.sin(math.pi * u) ** 2 if smooth_loop else 1.0
        local_delta = radius * event_c2w.new_tensor(
            [math.cos(theta), math.sin(theta), math.sin(theta * zrate)]) * envelope
        orbit_center = center + event[:, :3] @ local_delta
        front = _normalize(lookat - orbit_center)
        right = torch.cross(front, up, dim=0)
        if float(right.norm()) < 1e-8:
            right = event[:, 0]
        right = _normalize(right)
        down = _normalize(torch.cross(front, right, dim=0))
        output[index, :3, 0] = right
        output[index, :3, 1] = down
        output[index, :3, 2] = front
        output[index, :3, 3] = orbit_center
    if smooth_loop:
        output[0] = event_c2w
        output[-1] = event_c2w
    return output


def build_freeze_spiral_path(
    replay: DemoPath,
    input_c2w: torch.Tensor,
    input_timestamps: torch.Tensor,
    *,
    freeze_fraction: float = 0.5,
    spiral_frames: int = 48,
    spiral_window: int = 32,
    radii: tuple[float, float, float] = (0.05, 0.05, 0.005),
    rotations: float = 1.0,
) -> DemoPath:
    """Replace one replay frame with a constant-time closed spiral."""

    return build_multi_freeze_spiral_path(
        replay,
        input_c2w,
        input_timestamps,
        freeze_fractions=(freeze_fraction,),
        spiral_frames=spiral_frames,
        spiral_window=spiral_window,
        radii=radii,
        rotations=rotations,
    )


def build_multi_freeze_spiral_path(
    replay: DemoPath,
    input_c2w: torch.Tensor,
    input_timestamps: torch.Tensor,
    *,
    freeze_fractions: tuple[float, ...],
    spiral_frames: int = 48,
    spiral_window: int = 32,
    radii: tuple[float, float, float] = (0.05, 0.05, 0.005),
    rotations: float = 1.0,
) -> DemoPath:
    """Insert one or more fixed-time closed spirals into an original replay."""

    if not freeze_fractions:
        raise ValueError("at least one freeze fraction is required")
    fractions = tuple(float(value) for value in freeze_fractions)
    if any(not 0.0 < value < 1.0 for value in fractions):
        raise ValueError("freeze fractions must lie strictly between zero and one")
    if any(right <= left for left, right in zip(fractions, fractions[1:])):
        raise ValueError("freeze fractions must be strictly increasing")
    if spiral_window < 2:
        raise ValueError("spiral_window must be at least two")
    replay_indices = [
        min(max(1, int(round(fraction * (len(replay.timestamps) - 1)))),
            len(replay.timestamps) - 2)
        for fraction in fractions
    ]
    if len(set(replay_indices)) != len(replay_indices):
        raise ValueError("freeze fractions quantize to duplicate replay frames")

    fields = {
        "c2w": replay.c2w,
        "intrinsics_px": replay.intrinsics_px,
        "timestamps": replay.timestamps,
        "visible_inputs": replay.visible_inputs,
        "replay_indices": replay.replay_indices,
    }
    pieces = {key: [] for key in fields}
    events = []
    cursor = 0
    for event_number, (fraction, replay_index) in enumerate(
            zip(fractions, replay_indices)):
        freeze_t = replay.timestamps[replay_index]
        center = int(torch.searchsorted(
            input_timestamps.contiguous(), freeze_t, right=False))
        center = min(max(center, 0), len(input_c2w) - 1)
        half = spiral_window // 2
        begin = max(0, center - half)
        end = min(len(input_c2w), center + half)
        if end - begin < 2:
            begin, end = 0, len(input_c2w)
        spiral = build_spiral_cameras(
            replay.c2w[replay_index], input_c2w[begin:end],
            num_frames=spiral_frames, radii=radii, rotations=rotations)
        repeat_k = replay.intrinsics_px[replay_index][None].repeat(
            spiral_frames, 1, 1)
        repeat_t = freeze_t[None].repeat(spiral_frames)
        repeat_visible = replay.visible_inputs[replay_index][None].repeat(spiral_frames)
        event_replay_indices = torch.full(
            (spiral_frames,), -1,
            dtype=torch.long, device=replay.replay_indices.device)
        event_replay_indices[0] = replay.replay_indices[replay_index]

        inserts = {
            "c2w": spiral,
            "intrinsics_px": repeat_k,
            "timestamps": repeat_t,
            "visible_inputs": repeat_visible,
            "replay_indices": event_replay_indices,
        }
        for key, source in fields.items():
            pieces[key].extend((source[cursor:replay_index], inserts[key]))
        output_index = replay_index + event_number * (spiral_frames - 1)
        events.append(FreezeEvent(
            fraction=fraction,
            replay_index=replay_index,
            output_index=output_index,
            timestamp=float(freeze_t),
        ))
        cursor = replay_index + 1

    for key, source in fields.items():
        pieces[key].append(source[cursor:])
    output = {key: torch.cat(value) for key, value in pieces.items()}
    first = events[0]
    return DemoPath(
        **output,
        fps=replay.fps,
        freeze_index=first.output_index,
        freeze_timestamp=first.timestamp,
        freeze_events=tuple(events),
    )
