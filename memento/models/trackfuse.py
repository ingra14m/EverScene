"""Trajectory-consistent track fusion: closed-form temporal state merging for streamed
4D Gaussians.

Per-frame feed-forward emissions of the SAME physical element at different times are two
STATES of one thing. This layer associates them (tracking-by-prediction with the model's
own motion polynomials + pixel-aligned projection gating, mutual-nearest 1:1) and merges
the states CLOSED-FORM — no test-time optimization on the critical path:

- **Trajectory refit** (smooth motion): incremental linear least-squares on per-track
  SUFFICIENT STATISTICS (constant per-track state -> bounded memory by construction).
  The deg-1 solution is the two-point velocity — measured, not regressed. A track whose
  fit residual stays small collapses into ONE Gaussian whose temporal window spans all
  its observations.
- **Temporal tiling** (residual veto / appearance change): merge nothing; re-tile the
  temporal windows so each segment owns its epoch (identity kept by ``track_id``). No
  parameter fusion on this branch, so it cannot create new ghosts; ghosting from
  out-of-epoch extrapolation dies because no segment's temporal weight leaks outside
  its span (plus a crossfade margin).

Lifespan renewal is the static degenerate case (v ~= 0, ever-extending sigma_t) and is
subsumed, without renewal's history-destroying mutation. Fresh (single-observation) tracks
keep their NATIVE decode (t, sigma_t, motion) untouched until a second observation arrives.
"""

from __future__ import annotations

import math

import torch

from memento.utils.rotation import axis_angle_to_quat, quat_mul

from .gaussian.gaussians import build_covariance
from .streaming import _G_FIELDS, advect_means, fields_to_gaussians


def _w2c(c2w: torch.Tensor) -> torch.Tensor:
    """Rigid inverse of a (4, 4) camera-to-world matrix."""
    R, t = c2w[:3, :3], c2w[:3, 3]
    out = torch.eye(4, device=c2w.device, dtype=c2w.dtype)
    out[:3, :3] = R.T
    out[:3, 3] = -R.T @ t
    return out


def _project(means: torch.Tensor, c2w: torch.Tensor, K_px: torch.Tensor,
             hw: tuple[int, int]) -> tuple[torch.Tensor, ...]:
    """Project (N, 3) world means with a pixel-unit pinhole. Returns (u, v, z, ok)."""
    h, w = hw
    w2c = _w2c(c2w)
    cam = means @ w2c[:3, :3].T + w2c[:3, 3]
    z = cam[:, 2]
    zs = z.clamp_min(1e-6)
    u = (cam[:, 0] * K_px[0, 0] / zs + K_px[0, 2]).round().long()
    v = (cam[:, 1] * K_px[1, 1] / zs + K_px[1, 2]).round().long()
    ok = (z > 0.05) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    return u, v, z, ok


def ls_from_stats(n: torch.Tensor, st: torch.Tensor, st2: torch.Tensor,
                  smu: torch.Tensor, smut: torch.Tensor, smu2: torch.Tensor
                  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batched closed-form deg-1 least squares mu(tau) ~= a + v*tau from sufficient
    statistics (tau is track-relative time). Returns (a (N,3), v (N,3), rms (N,)).

    n=1 degenerates to (a=mu, v=0, rms=0); a near-singular time spread keeps v=0. The
    RMS residual comes from the closed-form SSE — no per-observation storage anywhere.
    """
    n = n.to(smu.dtype)
    denom = n * st2 - st * st
    safe = denom > 1e-12
    v = torch.where(safe[:, None],
                    (n[:, None] * smut - st[:, None] * smu) / denom.clamp_min(1e-12)[:, None],
                    torch.zeros_like(smu))
    a = (smu - v * st[:, None]) / n[:, None]
    sse = (smu2
           - 2.0 * (a * smu).sum(-1) - 2.0 * (v * smut).sum(-1)
           + n * (a * a).sum(-1) + 2.0 * (a * v).sum(-1) * st
           + (v * v).sum(-1) * st2)
    rms = (sse.clamp_min(0.0) / n).sqrt()
    return a, v, rms


def shift_stats(n: torch.Tensor, st: torch.Tensor, st2: torch.Tensor,
                smu: torch.Tensor, smut: torch.Tensor, delta: torch.Tensor
                ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Shift the tau origin of deg-1 sufficient statistics by +delta, closed form
    (tau' = tau + delta). ``smu``/``smu2`` are origin-independent. Enables summing
    statistics of tracks with different first-observation times (consolidation).
    """
    st_new = st + n * delta
    st2_new = st2 + 2.0 * delta * st + n * delta * delta
    smut_new = smut + smu * delta[:, None]
    return st_new, st2_new, smut_new


def _quat_from_mat(R: torch.Tensor) -> torch.Tensor:
    """Batched rotation matrix (N, 3, 3) -> XYZW quaternion (N, 4), 4-case Shepperd."""
    m00, m01, m02 = R[:, 0, 0], R[:, 0, 1], R[:, 0, 2]
    m10, m11, m12 = R[:, 1, 0], R[:, 1, 1], R[:, 1, 2]
    m20, m21, m22 = R[:, 2, 0], R[:, 2, 1], R[:, 2, 2]
    tr = m00 + m11 + m22
    s0 = ((tr + 1.0).clamp_min(1e-12)).sqrt() * 2.0
    q0 = torch.stack([(m21 - m12) / s0, (m02 - m20) / s0, (m10 - m01) / s0,
                      0.25 * s0], -1)
    s1 = ((1.0 + m00 - m11 - m22).clamp_min(1e-12)).sqrt() * 2.0
    q1 = torch.stack([0.25 * s1, (m01 + m10) / s1, (m02 + m20) / s1,
                      (m21 - m12) / s1], -1)
    s2 = ((1.0 + m11 - m00 - m22).clamp_min(1e-12)).sqrt() * 2.0
    q2 = torch.stack([(m01 + m10) / s2, 0.25 * s2, (m12 + m21) / s2,
                      (m02 - m20) / s2], -1)
    s3 = ((1.0 + m22 - m00 - m11).clamp_min(1e-12)).sqrt() * 2.0
    q3 = torch.stack([(m02 + m20) / s3, (m12 + m21) / s3, 0.25 * s3,
                      (m10 - m01) / s3], -1)
    c0 = tr > 0
    c1 = (~c0) & (m00 >= m11) & (m00 >= m22)
    c2 = (~c0) & (~c1) & (m11 >= m22)
    q = torch.where(c0[:, None], q0,
                    torch.where(c1[:, None], q1,
                                torch.where(c2[:, None], q2, q3)))
    return q / q.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def tile_window(t0: torch.Tensor, t1: torch.Tensor, margin: float
                ) -> tuple[torch.Tensor, torch.Tensor]:
    """Segment [t0, t1] -> (t_center, cov_t) with a crossfade margin: the temporal
    Gaussian is centered on the segment and reaches ~exp(-0.5) one margin beyond it."""
    t_c = (t0 + t1) / 2.0
    sigma = (t1 - t0) / 2.0 + margin
    return t_c, sigma * sigma


def rebase_polynomial(coeffs: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    """Re-express ``sum_k c_k * dt**(k+1)`` around an origin shifted by delta.

    The returned tensor contains only non-constant coefficients; callers absorb the
    polynomial's value at ``delta`` into the base position or rotation.
    """
    degree = coeffs.shape[-1] // 3
    if degree == 0:
        return coeffs.clone()
    src = coeffs.reshape(-1, degree, 3)
    d = delta.reshape(-1, 1)
    out = torch.zeros_like(src)
    for j in range(1, degree + 1):
        for k in range(j, degree + 1):
            out[:, j - 1] += (src[:, k - 1] * math.comb(k, j)
                               * d ** (k - j))
    return out.reshape_as(coeffs)


def rebase_motion(means: torch.Tensor, ms3: torch.Tensor, old_t: torch.Tensor,
                  new_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Change the temporal origin without changing the represented position curve."""
    delta = new_t.reshape(-1) - old_t.reshape(-1)
    return advect_means(means, ms3, delta), rebase_polynomial(ms3, delta)


def _poly_displacement(coeffs: torch.Tensor, dt: torch.Tensor) -> torch.Tensor:
    out = torch.zeros(coeffs.shape[0], 3, device=coeffs.device, dtype=coeffs.dtype)
    d = dt.reshape(-1, 1)
    for k in range(coeffs.shape[-1] // 3):
        out += coeffs[:, 3 * k:3 * k + 3] * d ** (k + 1)
    return out


def rebase_rotation(rotations: torch.Tensor, omega: torch.Tensor,
                    old_t: torch.Tensor, new_t: torch.Tensor
                    ) -> tuple[torch.Tensor, torch.Tensor]:
    """Rebase angular motion, preserving orientation exactly at the new center.

    The coefficient shift is exact in the axis-angle vector polynomial. Quaternion
    composition makes the full curve an approximation when rotation axes do not commute,
    but it is exact for fixed-axis motion and keeps the temporal origin consistent.
    """
    if omega.shape[-1] == 0:
        return rotations.clone(), omega.clone()
    delta = new_t.reshape(-1) - old_t.reshape(-1)
    dquat = axis_angle_to_quat(_poly_displacement(omega, delta))
    rot = quat_mul(rotations, dquat)
    rot = rot / rot.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    return rot, rebase_polynomial(omega, delta)


class TrackFuseManager:
    """Track-fusion map tier: a track-structured persistent Gaussian set.

    All state lives in flat per-row tensors: ``fields`` (the renderable _G_FIELDS
    contract, ``snapshot()`` -> Gaussians4D) plus ``aux`` (track ids, segment spans,
    LS sufficient statistics, appearance accumulators). Only the ACTIVE row of a track
    (its latest segment) participates in association; closed segments render their
    epoch and are otherwise inert.
    """

    def __init__(self, pos_thresh: float = 0.05, color_thresh: float = 0.15,
                 depth_thresh: float = 0.1, fit_resid: float = 0.02,
                 margin: float = 0.15, max_live: int = 4_000_000,
                 spawn_err_thresh: float = 0.08, spawn_alpha_thresh: float = 0.5,
                 opacity_floor: float = 1e-3,
                 min_obs_fuse: int = 3, veto_decay: float = 0.25,
                 curv_span_max: float = 1.0, px_radius: int = 1,
                 scale_thresh: float = 1.0,
                 consolidate_cell: float = 0.0, consolidate_color: float = 0.1,
                 consolidate_vmax: float = 0.02,
                 consolidate_scale_max: float = 0.1,
                 association_enabled: bool = True) -> None:
        self.association_enabled = association_enabled
        self.pos_thresh = pos_thresh
        self.color_thresh = color_thresh
        self.depth_thresh = depth_thresh
        self.fit_resid = fit_resid
        self.margin = margin
        self.max_live = max_live
        self.spawn_err_thresh = spawn_err_thresh
        self.spawn_alpha_thresh = spawn_alpha_thresh
        self.opacity_floor = opacity_floor
        # - min_obs_fuse: a 2-point line fit has ZERO residual by construction, so it
        #   cannot reject a fusion. Fusion requires >= min_obs_fuse observations;
        #   earlier matches tile PROVISIONALLY with inherited track statistics, so the
        #   first real fuse decision sees a non-degenerate residual. Provisional segments
        #   collapse into the fused row.
        # - veto_decay: a rejected (vetoed) fuse decays the inherited sufficient
        #   statistics (recursive-LS forgetting), so an erratic phase does not poison
        #   the fit forever and a later smooth phase can still fuse. Recovery horizon
        #   after one hard jump (consistent observations needed to re-fuse):
        #   0.0 -> 1 (full reset), 0.25 -> 5, 0.5 -> 10. Default 0.25: a 64-frame clip
        #   only offers ~56 age-outs per track, so a 10-observation horizon wastes a
        #   large share of the stream while still confirming the settle.
        # - curv_span_max: short-span fuses retain the latest native deg>=2 translation
        #   and angular motion, rebased to the new center; spans longer than this horizon
        #   zero them (local curvature does not extrapolate across long windows).
        # - px_radius / scale_thresh: neighborhood association + log-scale gate.
        self.min_obs_fuse = max(2, int(min_obs_fuse))
        self.veto_decay = veto_decay
        self.curv_span_max = curv_span_max
        self.px_radius = max(0, int(px_radius))
        self.scale_thresh = scale_thresh
        # Moment-matching consolidation ("the same SURFACE across samples", N:1;
        # orthogonal to tracks = "the same POINT across time"). Track fusion never
        # merges the many Gaussians covering one surface element (within-frame magic_num
        # redundancy + cross-frame sampling misalignment), which limits compression.
        # Consolidation clusters quasi-static, temporally-present rows by spatial cell +
        # color bin and merges each cluster by Gaussian-mixture moment matching: the
        # merged covariance GROWS to cover the members' spread.
        # consolidate_cell <= 0 disables (default).
        self.consolidate_cell = consolidate_cell
        self.consolidate_color = consolidate_color
        self.consolidate_vmax = consolidate_vmax
        self.consolidate_scale_max = consolidate_scale_max
        self.fields: dict[str, torch.Tensor] | None = None
        self.aux: dict[str, torch.Tensor] = {}
        self._next_track = 0
        self._next_chain = 0

    # ------------------------------------------------------------------ state basics

    @property
    def num_live(self) -> int:
        return 0 if self.fields is None else self.fields["means"].shape[0]

    @property
    def num_tracks(self) -> int:
        return self._next_track

    def snapshot(self):
        assert self.fields is not None and self.num_live > 0, "empty track-fuse map"
        return fields_to_gaussians(self.fields)

    @torch.no_grad()
    def sync_optimized_appearance(self) -> None:
        """Keep closed-form color statistics consistent after an optimizer changes fields.

        ``sw`` remains the accumulated observation confidence. Re-centering ``swc`` on
        the optimized color makes the next closed-form merge use that color as the
        track's current aggregate instead of reverting to its pre-optimization history.
        """
        if self.fields is None or self.num_live == 0:
            return
        self.aux["swc"] = self.fields["colors"] * self.aux["sw"][:, None]

    def seed_native(self, new_g, observation_times: torch.Tensor | None = None) -> int:
        """Seed a multi-frame emission block (e.g. the anchor) as fresh tracks, each row
        keeping its own native render fields. ``observation_times`` may contain one
        timestamp per row or one per equal-size frame block."""
        return self._seed({f: getattr(new_g, f)[0] for f in _G_FIELDS},
                          observation_times)

    def _seed(self, new: dict[str, torch.Tensor], observation_time:
              float | torch.Tensor | None) -> int:
        """Fresh tracks: NATIVE decode kept untouched (t, sigma_t, motion as emitted)
        until a second observation arrives — the model's output is not second-guessed
        on one observation. Sufficient statistics record the rendered position at the
        actual observation time; ``None`` uses each row's native temporal center."""
        n = new["means"].shape[0]
        if n == 0:
            return 0
        dev = new["means"].device
        if observation_time is None:
            tvec = new["t"].reshape(-1).clone()
        elif torch.is_tensor(observation_time):
            obs = observation_time.to(device=dev, dtype=new["t"].dtype).reshape(-1)
            if obs.numel() == n:
                tvec = obs
            else:
                if obs.numel() == 0 or n % obs.numel() != 0:
                    raise ValueError(
                        f"{obs.numel()} observation times cannot partition {n} rows")
                tvec = obs.repeat_interleave(n // obs.numel())
        else:
            tvec = torch.full((n,), float(observation_time), device=dev,
                              dtype=new["t"].dtype)
        keep = new["opacities"].reshape(-1) >= self.opacity_floor
        new = {f: new[f][keep] for f in _G_FIELDS}
        tvec = tvec[keep]
        n = new["means"].shape[0]
        if n == 0:
            return 0
        mu_obs = advect_means(new["means"], new["ms3"],
                              tvec - new["t"].reshape(-1)).double()
        ids = torch.arange(self._next_track, self._next_track + n, device=dev)
        self._next_track += n
        chains = torch.arange(self._next_chain, self._next_chain + n, device=dev)
        self._next_chain += n
        aux = {
            "track_id": ids,
            "chain": chains,          # probation chain: fuse collapses within a chain
            "prov": torch.ones(n, dtype=torch.bool, device=dev),  # unconfirmed
            "active": torch.ones(n, dtype=torch.bool, device=dev),
            "t0": tvec,                                   # track first-observation time
            "span_t0": tvec.clone(),                      # chain's earliest owned time
            "seg_t0": tvec.clone(),
            "seg_t1": tvec.clone(),
            "n_obs": torch.ones(n, device=dev),
            # LS sufficient statistics in float64 (repeated decay/rebase in fp32
            # accumulates drift)
            "st": torch.zeros(n, dtype=torch.float64, device=dev),
            "st2": torch.zeros(n, dtype=torch.float64, device=dev),
            "smu": mu_obs,
            "smut": torch.zeros(n, 3, dtype=torch.float64, device=dev),
            "smu2": (mu_obs ** 2).sum(-1),
            "sw": new["opacities"].reshape(-1).clone(),
            "swc": new["colors"] * new["opacities"].reshape(-1, 1),
            "slogs": new["scales"].clamp_min(1e-6).log(),
            "n_merged": torch.ones(n, device=dev),
        }
        if self.fields is None:
            self.fields = {f: new[f].clone() for f in _G_FIELDS}
            self.aux = aux
        else:
            self.fields = {f: torch.cat([self.fields[f], new[f]]) for f in _G_FIELDS}
            self.aux = {k: torch.cat([self.aux[k], aux[k]]) for k in self.aux}
        return n

    # ---------------------------------------------------------------- consolidation

    @torch.no_grad()
    def consolidate(self, t_ref: float) -> int:
        """Merge Gaussians representing the SAME surface element (N:1) by
        Gaussian-mixture moment matching. Candidates are quasi-static rows temporally
        present at ``t_ref``; clusters = same spatial cell + same color bin (fully
        vectorized via ``torch.unique``). The merged covariance grows to cover the
        members' spread (four small surfels become one larger surfel); the time axis
        is moment-matched the same way; opacity composes by transmittance. Alpha
        compositing is order-dependent, so merging stays restricted to these tight
        same-color clusters. Returns the number of rows removed by merging."""
        if self.consolidate_cell <= 0 or self.fields is None or self.num_live < 2:
            return 0
        f, aux = self.fields, self.aux
        dev = f["means"].device
        present = (t_ref - f["t"]) ** 2 <= f["cov_t"]
        # Closed tiled segments preserve history but must never re-enter the live
        # association state through consolidation. Provisional rows retain inherited
        # probation-chain statistics; merging them would bypass min_obs_fuse and orphan
        # predecessors that a later confirmed fuse must collapse.
        idx = (aux["active"] & ~aux["prov"] & present).nonzero(as_tuple=True)[0]
        if idx.numel() < 2:
            return 0
        dt_ref = torch.full_like(f["t"][idx], float(t_ref)) - f["t"][idx]
        means_ref = advect_means(f["means"][idx], f["ms3"][idx], dt_ref)
        ms3_ref = rebase_polynomial(f["ms3"][idx], dt_ref)
        speed = ms3_ref[:, :3].norm(dim=-1)
        curved = (ms3_ref[:, 3:].abs().amax(-1) if ms3_ref.shape[-1] > 3
                  else torch.zeros_like(speed))
        motion_ok = (speed <= self.consolidate_vmax) & (curved <= 1e-4)
        idx = idx[motion_ok]
        means_ref = means_ref[motion_ok]
        if idx.numel() < 2:
            return 0
        # Spatial identity is evaluated at one physical time. Hashing native-center
        # means can split the same moving surface or join trajectories that have already
        # diverged by t_ref.
        cell = torch.floor(means_ref / self.consolidate_cell).long()
        cbin = torch.floor(f["colors"][idx].clamp(0, 1)
                           / self.consolidate_color).long()
        key = torch.cat([cell, cbin], dim=-1)
        _, inv, counts = torch.unique(key, dim=0, return_inverse=True,
                                      return_counts=True)
        # Never merge two temporal states from the same identity or probation chain:
        # their inherited sufficient statistics overlap and would be double-counted.
        track_key = torch.cat([key, aux["track_id"][idx, None]], dim=-1)
        _, track_inv, track_counts = torch.unique(
            track_key, dim=0, return_inverse=True, return_counts=True)
        chain_key = torch.cat([key, aux["chain"][idx, None]], dim=-1)
        _, chain_inv, chain_counts = torch.unique(
            chain_key, dim=0, return_inverse=True, return_counts=True)
        duplicate = ((track_counts[track_inv] > 1)
                     | (chain_counts[chain_inv] > 1))
        bad_group = torch.zeros_like(counts)
        bad_group.index_add_(0, inv, duplicate.to(counts.dtype))
        in_multi = (counts[inv] >= 2) & (bad_group[inv] == 0)
        if not bool(in_multi.any()):
            return 0
        rows = idx[in_multi]
        _, seg = torch.unique(inv[in_multi], return_inverse=True)
        k = int(seg.max()) + 1
        w = f["opacities"][rows].reshape(-1).clamp_min(1e-6)

        def ssum(x: torch.Tensor) -> torch.Tensor:
            shape = (k,) if x.dim() == 1 else (k, *x.shape[1:])
            out = torch.zeros(shape, device=dev, dtype=x.dtype)
            out.index_add_(0, seg, x)
            return out

        def smin(x: torch.Tensor) -> torch.Tensor:
            out = torch.full((k,), float("inf"), device=dev, dtype=x.dtype)
            out.scatter_reduce_(0, seg, x, reduce="amin", include_self=True)
            return out

        def smax(x: torch.Tensor) -> torch.Tensor:
            out = torch.full((k,), float("-inf"), device=dev, dtype=x.dtype)
            out.scatter_reduce_(0, seg, x, reduce="amax", include_self=True)
            return out

        W = ssum(w)
        tc = ssum(f["t"][rows] * w) / W
        # Store every merged field at the merged temporal center. This makes the
        # spatial moments and motion coefficients commensurate and preserves each
        # member's represented trajectory under the origin change.
        means_tc, ms3_tc = rebase_motion(
            f["means"][rows], f["ms3"][rows], f["t"][rows], tc[seg])
        rotations_tc, omega_tc = rebase_rotation(
            f["rotations"][rows], f["omega"][rows], f["t"][rows], tc[seg])
        mu = ssum(means_tc * w[:, None]) / W[:, None]
        cov_i = build_covariance(f["scales"][rows], rotations_tc)
        dmu = means_tc - mu[seg]
        cov = ssum(w[:, None, None]
                   * (cov_i + dmu[:, :, None] * dmu[:, None, :])) / W[:, None, None]
        evals, evecs = torch.linalg.eigh(cov.float())
        scales = evals.clamp_min(1e-10).sqrt().clamp(1e-4, self.consolidate_scale_max)
        flip = torch.where(torch.linalg.det(evecs) < 0, -1.0, 1.0)
        evecs = evecs.clone()
        evecs[:, :, 2] = evecs[:, :, 2] * flip[:, None]
        quats = _quat_from_mat(evecs)
        covt = ssum((f["cov_t"][rows] + (f["t"][rows] - tc[seg]) ** 2) * w) / W
        colors = ssum(f["colors"][rows] * w[:, None]) / W[:, None]
        log_trans = ssum(torch.log1p(-f["opacities"][rows].reshape(-1)
                                     .clamp(0.0, 0.995)))
        opac = (1.0 - torch.exp(log_trans)).clamp(0.0, 0.995)
        ms3 = ssum(ms3_tc * w[:, None]) / W[:, None]
        omega = ssum(omega_tc * w[:, None]) / W[:, None]
        merged_fields = {"means": mu, "scales": scales, "rotations": quats,
                         "opacities": opac, "colors": colors, "t": tc,
                         "cov_t": covt, "ms3": ms3, "omega": omega}

        # merged track statistics: shift every member to the cluster-min tau origin
        t0m = smin(aux["t0"][rows])
        delta = (aux["t0"][rows] - t0m[seg]).double()
        n_m = aux["n_obs"][rows].double()
        st_s, st2_s, smut_s = shift_stats(n_m, aux["st"][rows], aux["st2"][rows],
                                          aux["smu"][rows], aux["smut"][rows], delta)
        n_obs_m = ssum(aux["n_obs"][rows])
        new_tracks = torch.arange(self._next_track, self._next_track + k, device=dev)
        self._next_track += k
        new_chains = torch.arange(self._next_chain, self._next_chain + k, device=dev)
        self._next_chain += k
        merged_aux = {
            "track_id": new_tracks,
            "chain": new_chains,
            "prov": torch.zeros(k, dtype=torch.bool, device=dev),
            "active": torch.ones(k, dtype=torch.bool, device=dev),
            "t0": t0m,
            "span_t0": smin(aux["span_t0"][rows]),
            "seg_t0": smin(aux["seg_t0"][rows]),
            "seg_t1": smax(aux["seg_t1"][rows]),
            "n_obs": n_obs_m,
            "st": ssum(st_s),
            "st2": ssum(st2_s),
            "smu": ssum(aux["smu"][rows]),
            "smut": ssum(smut_s),
            "smu2": ssum(aux["smu2"][rows]),
            "sw": ssum(aux["sw"][rows]),
            # re-center appearance statistics on the moment-matched values so the next
            # closed-form fuse does not revert them (sync_optimized_appearance pattern)
            "swc": colors * ssum(aux["sw"][rows])[:, None],
            "slogs": scales.clamp_min(1e-6).log() * n_obs_m[:, None],
            "n_merged": ssum(aux["n_merged"][rows]),
        }
        keep = torch.ones(self.num_live, dtype=torch.bool, device=dev)
        keep[rows] = False
        self.fields = {fk: torch.cat([f[fk][keep], merged_fields[fk]])
                       for fk in _G_FIELDS}
        self.aux = {ak: torch.cat([aux[ak][keep], merged_aux[ak]])
                    for ak in self.aux}
        return int(rows.numel() - k)

    # ------------------------------------------------------------------- integration

    @torch.no_grad()
    def integrate(self, new_g, image: torch.Tensor, c2w: torch.Tensor,
                  K_px: torch.Tensor, intr_norm: torch.Tensor, t: float,
                  renderer, hw: tuple[int, int], exposure_fit=None) -> dict[str, int]:
        """One aged frame enters the map: associate -> merge (fuse | tile) -> spawn.

        ``new_g``: the frame's FULL original emission (Gaussians4D, batch 1).
        ``intr_norm``: (1, 1, 3, 3) renderer-normalized intrinsics for the spawn gate
        render; ``K_px``: raw pixel intrinsics for projection association.
        """
        h, w = hw
        dev = image.device
        new = {f: getattr(new_g, f)[0] for f in _G_FIELDS}
        n_new = new["means"].shape[0]
        stats = {"n_matched": 0, "n_fused": 0, "n_tiled": 0, "n_vetoed": 0,
                 "n_collapsed": 0, "n_consolidated": 0, "n_spawned": 0,
                 "n_evicted": 0}
        if self.fields is None or self.num_live == 0:
            stats["n_spawned"] = self._seed(new, t)
            return stats

        if not self.association_enabled:
            # Pruning-only control: preserve native rows and the same hindsight
            # admission gate and budget; disable association, tiling, and fusion.
            t_new = torch.full_like(new["t"].reshape(-1), float(t))
            mu_new = advect_means(new["means"], new["ms3"],
                                 t_new - new["t"].reshape(-1))
            u_n, v_n, _, ok_n = _project(mu_new, c2w, K_px, hw)
            lin_n = (v_n * w + u_n).clamp(0, h * w - 1)
            matched = torch.zeros(n_new, dtype=torch.bool, device=dev)

            stats["n_spawned"] = self._admit_unmatched(
                new, matched, lin_n, ok_n, image, c2w, intr_norm, t, renderer, hw, exposure_fit)
            stats["n_evicted"] = self.prune_budget()
            return stats

        # -- 1. advect ACTIVE rows to t with their own motion, build the pixel->row map
        act = self.aux["active"].nonzero(as_tuple=True)[0]
        mu_hat = advect_means(self.fields["means"][act], self.fields["ms3"][act],
                              t - self.fields["t"][act])
        u_a, v_a, z_a, ok_a = _project(mu_hat, c2w, K_px, hw)
        pix_row = torch.full((h * w,), -1, dtype=torch.long, device=dev)
        pix_z = torch.full((h * w,), float("inf"), device=dev)
        lin_a = (v_a * w + u_a)[ok_a]
        # nearest-depth track wins each pixel (scatter-min via sorted assignment)
        z_valid = z_a[ok_a]
        row_valid = act[ok_a]
        pix_z.scatter_reduce_(0, lin_a, z_valid, reduce="amin", include_self=True)
        nearest = z_valid == pix_z[lin_a]
        sentinel = self.num_live
        pix_row.fill_(sentinel)
        pix_row.scatter_reduce_(0, lin_a[nearest], row_valid[nearest],
                                reduce="amin", include_self=True)
        pix_row[pix_row == sentinel] = -1

        # -- 2. gate the new emissions against tracks in a (2r+1)^2 pixel neighborhood
        # of their source pixel (r=px_radius; an exact-pixel lookup is brittle to
        # rounding), picking the 3D-nearest candidate, then applying the depth /
        # color / log-scale gates.
        t_new = torch.full_like(new["t"].reshape(-1), float(t))
        mu_new = advect_means(new["means"], new["ms3"],
                              t_new - new["t"].reshape(-1))
        u_n, v_n, z_n, ok_n = _project(mu_new, c2w, K_px, hw)
        lin_n = (v_n * w + u_n).clamp(0, h * w - 1)
        best_d = torch.full((n_new,), float("inf"), device=dev)
        cand = torch.full((n_new,), -1, dtype=torch.long, device=dev)
        r_px = self.px_radius
        for dy in range(-r_px, r_px + 1):
            for dx in range(-r_px, r_px + 1):
                lin_o = ((v_n + dy).clamp(0, h - 1) * w
                         + (u_n + dx).clamp(0, w - 1))
                row_o = pix_row[lin_o]
                valid = ok_n & (row_o >= 0)
                if not bool(valid.any()):
                    continue
                row_safe = row_o.clamp_min(0)
                d_o = (advect_means(self.fields["means"][row_safe],
                                    self.fields["ms3"][row_safe],
                                    t - self.fields["t"][row_safe])
                       - mu_new).norm(dim=-1)
                better = valid & (d_o < best_d)
                best_d = torch.where(better, d_o, best_d)
                cand = torch.where(better, row_o, cand)
        has = cand >= 0
        cand_safe = cand.clamp_min(0)
        d3 = best_d
        # depth gate against the chosen candidate's own camera depth (not the pixel
        # buffer, which may hold a different neighborhood row)
        mu_cand = advect_means(self.fields["means"][cand_safe],
                               self.fields["ms3"][cand_safe],
                               t - self.fields["t"][cand_safe])
        w2c_m = _w2c(c2w)
        z_cand = (mu_cand @ w2c_m[:3, :3].T + w2c_m[:3, 3])[:, 2]
        dz = (z_cand - z_n).abs() / z_n.clamp_min(1e-6)
        dc = (self.fields["colors"][cand_safe] - new["colors"]).abs().mean(-1)
        ds = (self.fields["scales"][cand_safe].clamp_min(1e-6).log()
              - new["scales"].clamp_min(1e-6).log()).abs().mean(-1)
        matched = (has & (d3 <= self.pos_thresh) & (dz <= self.depth_thresh)
                   & (dc <= self.color_thresh) & (ds <= self.scale_thresh))
        # mutual 1:1 — the closest new observation claims the track
        if bool(matched.any()):
            m_idx = matched.nonzero(as_tuple=True)[0]
            best_d = torch.full((self.num_live,), float("inf"), device=dev)
            best_d.scatter_reduce_(0, cand[m_idx], d3[m_idx],
                                   reduce="amin", include_self=True)
            closest = d3[m_idx] == best_d[cand[m_idx]]
            # Exact-distance ties choose the lowest emission row. Two reductions avoid
            # duplicate-index writes, whose winner is undefined on CUDA.
            claim = torch.full((self.num_live,), n_new, dtype=torch.long, device=dev)
            claim.scatter_reduce_(0, cand[m_idx][closest], m_idx[closest],
                                  reduce="amin", include_self=True)
            winner = torch.zeros_like(matched)
            got = claim[cand_safe] == torch.arange(n_new, device=dev)
            winner = matched & got
            matched = winner
        stats["n_matched"] = int(matched.sum())

        # -- 3. merge matched pairs. Probation: with fewer than min_obs_fuse
        # observations a 2-point fit cannot reject a fuse, so the match TILES provisionally
        # with fully inherited track statistics; from min_obs_fuse on, the residual is
        # non-degenerate and decides fuse vs veto. A veto inherits DECAYED statistics
        # (recursive-LS forgetting) under a fresh chain id.
        fused_chains = None
        if bool(matched.any()):
            rows = cand[matched]
            tau = (t - self.aux["t0"][rows]).double()
            mu_m = mu_new[matched].double()
            n1 = self.aux["n_obs"][rows].double() + 1.0
            st = self.aux["st"][rows] + tau
            st2 = self.aux["st2"][rows] + tau * tau
            smu = self.aux["smu"][rows] + mu_m
            smut = self.aux["smut"][rows] + mu_m * tau[:, None]
            smu2 = self.aux["smu2"][rows] + (mu_m ** 2).sum(-1)
            a, vel, rms = ls_from_stats(n1, st, st2, smu, smut, smu2)
            a, vel = a.float(), vel.float()
            mature = n1 >= float(self.min_obs_fuse)
            fuse = mature & (rms.float() <= self.fit_resid)
            veto = mature & ~fuse
            stats["n_fused"] = int(fuse.sum())
            stats["n_tiled"] = int((~fuse).sum())
            stats["n_vetoed"] = int(veto.sum())

            if bool(fuse.any()):
                r = rows[fuse]
                nm = matched.nonzero(as_tuple=True)[0][fuse]
                self.aux["n_obs"][r] = n1[fuse].float()
                self.aux["st"][r] = st[fuse]
                self.aux["st2"][r] = st2[fuse]
                self.aux["smu"][r] = smu[fuse]
                self.aux["smut"][r] = smut[fuse]
                self.aux["smu2"][r] = smu2[fuse]
                self.aux["sw"][r] = self.aux["sw"][r] + new["opacities"].reshape(-1)[nm]
                self.aux["swc"][r] = (self.aux["swc"][r]
                                      + new["colors"][nm]
                                      * new["opacities"].reshape(-1)[nm][:, None])
                self.aux["slogs"][r] = (self.aux["slogs"][r]
                                        + new["scales"][nm].clamp_min(1e-6).log())
                self.aux["seg_t1"][r] = t
                # the fused window spans the whole probation CHAIN (its provisional
                # segments collapse below), not just the active segment
                self.aux["seg_t0"][r] = self.aux["span_t0"][r]
                t_c, cov = tile_window(self.aux["span_t0"][r], self.aux["seg_t1"][r],
                                       self.margin)
                tau_c = (t_c - self.aux["t0"][r]).double()
                self.fields["t"][r] = t_c
                self.fields["cov_t"][r] = cov
                self.fields["means"][r] = (a[fuse]
                                           + vel[fuse] * tau_c.float()[:, None])
                # measured global trend (fit velocity) + the model's LOCAL curvature:
                # the latest native deg>=2 terms rebased to the new center, kept only
                # while the fused span stays within the curvature horizon
                delta_nm = t_c - new["t"][nm].reshape(-1)
                ms3_reb = rebase_polynomial(new["ms3"][nm], delta_nm)
                ms3_reb[:, :3] = vel[fuse]
                keep_curv = ((t - self.aux["span_t0"][r])
                             <= self.curv_span_max)[:, None]
                if ms3_reb.shape[-1] > 3:
                    ms3_reb[:, 3:] = torch.where(
                        keep_curv, ms3_reb[:, 3:],
                        torch.zeros_like(ms3_reb[:, 3:]))
                self.fields["ms3"][r] = ms3_reb
                rot_c, om_reb = rebase_rotation(
                    new["rotations"][nm], new["omega"][nm],
                    new["t"][nm].reshape(-1), t_c)
                self.fields["rotations"][r] = rot_c
                self.fields["omega"][r] = torch.where(
                    keep_curv, om_reb, torch.zeros_like(om_reb))
                self.fields["colors"][r] = (self.aux["swc"][r]
                                            / self.aux["sw"][r][:, None].clamp_min(1e-6))
                self.fields["opacities"][r] = torch.maximum(
                    self.fields["opacities"][r], new["opacities"].reshape(-1)[nm])
                self.fields["scales"][r] = (self.aux["slogs"][r]
                                            / self.aux["n_obs"][r][:, None]).exp()
                self.aux["prov"][r] = False               # confirmed by real residual
                fused_chains = self.aux["chain"][r]

            if bool((~fuse).any()):
                # tiling — probation (inherit stats fully, same chain) OR veto
                # (decayed inherit, NEW chain): close the previous segment at the
                # midpoint, open a new segment carrying the NATIVE new emission.
                sel = ~fuse
                r = rows[sel]
                nm = matched.nonzero(as_tuple=True)[0][sel]
                is_veto = veto[sel]
                mid = (self.aux["seg_t1"][r] + t) / 2.0
                t_c, cov = tile_window(self.aux["seg_t0"][r], mid, self.margin)
                means_c, ms3_c = rebase_motion(
                    self.fields["means"][r], self.fields["ms3"][r],
                    self.fields["t"][r], t_c)
                rot_c, omega_c = rebase_rotation(
                    self.fields["rotations"][r], self.fields["omega"][r],
                    self.fields["t"][r], t_c)
                self.fields["means"][r] = means_c
                self.fields["ms3"][r] = ms3_c
                self.fields["rotations"][r] = rot_c
                self.fields["omega"][r] = omega_c
                self.fields["t"][r] = t_c
                self.fields["cov_t"][r] = cov
                self.aux["seg_t1"][r] = mid
                self.aux["active"][r] = False

                seg = {f: new[f][nm] for f in _G_FIELDS}
                t_cn, covn = tile_window(mid, torch.full_like(mid, t), self.margin)
                seg["means"], seg["ms3"] = rebase_motion(
                    seg["means"], seg["ms3"], seg["t"].reshape(-1), t_cn)
                seg["rotations"], seg["omega"] = rebase_rotation(
                    seg["rotations"], seg["omega"], seg["t"].reshape(-1), t_cn)
                seg["t"] = t_cn
                seg["cov_t"] = covn
                n_seg = seg["means"].shape[0]
                # inherited sufficient statistics: gamma = 1 (probation) keeps the full
                # history so the first mature residual sees every observation; gamma =
                # veto_decay forgets the vetoed history at a controlled rate
                gam = torch.where(is_veto,
                                  torch.full_like(mid, self.veto_decay),
                                  torch.ones_like(mid)).double()
                tau_s = tau[sel]
                mu_s = mu_m[sel]
                new_chains = torch.arange(
                    self._next_chain, self._next_chain + n_seg, device=dev)
                self._next_chain += n_seg
                aux = {
                    "track_id": self.aux["track_id"][r].clone(),
                    "chain": torch.where(is_veto, new_chains,
                                         self.aux["chain"][r]),
                    "prov": torch.ones(n_seg, dtype=torch.bool, device=dev),
                    "active": torch.ones(n_seg, dtype=torch.bool, device=dev),
                    "t0": self.aux["t0"][r].clone(),      # keep the tau origin
                    "span_t0": torch.where(is_veto, mid, self.aux["span_t0"][r]),
                    "seg_t0": mid.clone(),
                    "seg_t1": torch.full((n_seg,), t, device=dev),
                    "n_obs": (self.aux["n_obs"][r].double() * gam + 1.0).float(),
                    "st": self.aux["st"][r] * gam + tau_s,
                    "st2": self.aux["st2"][r] * gam + tau_s * tau_s,
                    "smu": self.aux["smu"][r] * gam[:, None] + mu_s,
                    "smut": (self.aux["smut"][r] * gam[:, None]
                             + mu_s * tau_s[:, None]),
                    "smu2": self.aux["smu2"][r] * gam + (mu_s ** 2).sum(-1),
                    "sw": (self.aux["sw"][r] * gam.float()
                           + new["opacities"].reshape(-1)[nm]),
                    "swc": (self.aux["swc"][r] * gam.float()[:, None]
                            + new["colors"][nm]
                            * new["opacities"].reshape(-1)[nm][:, None]),
                    "slogs": (self.aux["slogs"][r] * gam.float()[:, None]
                              + new["scales"][nm].clamp_min(1e-6).log()),
                    "n_merged": self.aux["n_merged"][r].clone(),
                }
                self.fields = {f: torch.cat([self.fields[f], seg[f]])
                               for f in _G_FIELDS}
                self.aux = {k: torch.cat([self.aux[k], aux[k]]) for k in self.aux}

        # -- 3b. collapse: a confirmed fuse absorbs its chain's provisional inactive
        # segments (their epochs are now covered by the fused row's chain-wide window)
        if fused_chains is not None and fused_chains.numel() > 0:
            drop = (torch.isin(self.aux["chain"], fused_chains)
                    & self.aux["prov"] & ~self.aux["active"])
            n_drop = int(drop.sum())
            if n_drop:
                keep_rows = ~drop
                self.fields = {f: self.fields[f][keep_rows] for f in _G_FIELDS}
                self.aux = {k: self.aux[k][keep_rows] for k in self.aux}
            stats["n_collapsed"] = n_drop

        # Same hindsight admission gate for fusion and pruning-only controls.
        stats["n_spawned"] = self._admit_unmatched(
            new, matched, lin_n, ok_n, image, c2w, intr_norm, t, renderer, hw, exposure_fit)

        # -- 4b. moment-matching consolidation (same-surface N:1 merge)
        stats["n_consolidated"] = self.consolidate(t)

        stats["n_evicted"] = self.prune_budget()
        return stats

    def _admit_unmatched(self, new, matched, lin_n, ok_n, image, c2w,
                         intr_norm, t, renderer, hw, exposure_fit):
        """Shared opacity/admission policy; never associates or mutates existing rows."""
        rest = ~matched
        if not bool(rest.any()):
            return 0
        dev = image.device
        out = renderer(self.snapshot(), c2w[None, None], intr_norm,
                       torch.tensor([[t]], device=dev, dtype=torch.float32), hw)
        src = out["color"][0, 0].clamp(0, 1)
        alpha = out["alpha"][0, 0, 0]
        if exposure_fit is not None:
            aa, bb = exposure_fit(src, image, alpha > 0.5)
            if aa != 1.0 or bb != 0.0:
                src = (aa * src + bb).clamp(0, 1)
        err = (src - image).abs().mean(0)
        keep_map = (err > self.spawn_err_thresh) | (alpha < self.spawn_alpha_thresh)
        lin_r = lin_n[rest]
        keep = torch.zeros(new["means"].shape[0], dtype=torch.bool, device=dev)
        keep[rest] = keep_map.reshape(-1)[lin_r] & ok_n[rest]
        return self._seed({f: new[f][keep] for f in _G_FIELDS}, t)

    def prune_budget(self) -> int:
        """The native opacity budget shared by the track-fusion and pruning-only modes."""
        over = self.num_live - self.max_live
        if over <= 0:
            return 0
        evict = torch.argsort(self.fields["opacities"].reshape(-1))[:over]
        keep = torch.ones(self.num_live, dtype=torch.bool, device=evict.device)
        keep[evict] = False
        self.fields = {f: self.fields[f][keep] for f in _G_FIELDS}
        self.aux = {k: self.aux[k][keep] for k in self.aux}
        return int(over)
