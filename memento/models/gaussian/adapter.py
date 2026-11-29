# Portions adapted from AnySplat (MIT, Copyright (c) 2025 Lihan Jiang and Yucheng Mao) and 4DGT
# (CC BY-NC 4.0).

# Ported from AnySplat's UnifiedGaussianAdapter (src/model/encoder/common/gaussian_adapter.py).

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .gaussians import Gaussians, Gaussians4D, build_covariance


class UnifiedGaussianAdapter(nn.Module):
    """Parameter-free adapter turning raw per-pixel head outputs into Gaussians.

    Means are supplied externally (unprojected from predicted depth); this module
    only activates scale / rotation / spherical-harmonics colour and builds the
    world-space covariance. The only state is a non-persistent ``sh_mask`` buffer
    that biases initialization toward a large DC SH component.
    """

    def __init__(self, sh_degree: int = 4) -> None:
        super().__init__()
        self.sh_degree = sh_degree

        sh_mask = torch.ones((self.d_sh,), dtype=torch.float32)
        for degree in range(1, sh_degree + 1):
            sh_mask[degree**2 : (degree + 1) ** 2] = 0.1 * 0.25**degree
        self.register_buffer("sh_mask", sh_mask, persistent=False)

    @property
    def d_sh(self) -> int:
        return (self.sh_degree + 1) ** 2

    @property
    def d_in(self) -> int:
        # 3 scale + 4 quaternion + 3 * d_sh spherical-harmonics
        return 7 + 3 * self.d_sh

    def forward(
        self,
        means: torch.Tensor,         # (..., 3) world points
        opacities: torch.Tensor,     # (...,)
        raw_gaussians: torch.Tensor,  # (..., d_in): [3 scale | 4 quat | 3*d_sh sh]
        eps: float = 1e-8,
    ) -> Gaussians:
        scales, rotations, sh = raw_gaussians.split((3, 4, 3 * self.d_sh), dim=-1)

        scales = 0.001 * F.softplus(scales)
        scales = scales.clamp_max(0.3)

        rotations = rotations / (rotations.norm(dim=-1, keepdim=True) + eps)

        sh = sh.reshape(*sh.shape[:-1], 3, self.d_sh)
        sh = sh.broadcast_to((*opacities.shape, 3, self.d_sh)) * self.sh_mask

        covariances = build_covariance(scales, rotations)

        return Gaussians(
            means=means.float(),
            covariances=covariances.float(),
            harmonics=sh.float(),
            opacities=opacities.float(),
            scales=scales.float(),
            rotations=rotations.float(),
        )


class UnifiedGaussian4DAdapter(nn.Module):
    """Parameter-free adapter for FreeTimeGS-style 4D Gaussians (ported from 4DGT).

    Raw per-pixel head output (``D4`` channels) is laid out as:
    ``[opacity(1) | scale(3) | quat(4) | rgb(3) | t_residual(1) | cov_t(1)
       | ms3(3*ms3_deg) | omega(3*omega_deg)]``
    = ``13 + 3*ms3_deg + 3*omega_deg`` channels. ``ms3``/``omega`` are the polynomial
    position/angular-velocity coefficients (4DGT's TLoD motion model). The default
    ``ms3_deg=1, omega_deg=0`` gives ``D4=16`` = linear velocity, no rotation.
    Means are supplied externally (depth-unprojected with GT camera); ``t`` is the
    per-frame timestamp plus a small predicted residual.
    """

    def __init__(
        self,
        t_residual_max: float = 0.1,    # s
        duration_min: float = 0.02,     # s (σ_t floor 0.01s — short enough to prune)
        duration_max: float = 4.0,      # s (σ_t ceiling 2.0s — long enough for static persistence)
        duration_bias: float = -1.0,    # init bias: sigmoid(-1)=0.27 -> init duration ~1.1s (σ_t~0.55s)
        # Log-space duration decode: sigmoid interpolates log(min)..log(max) instead of min..max.
        # Raise duration_max to ~4e3 s with it (4DGT's "relaxed for static scenes" regime): a
        # linear cap raise would multiply every warm-started duration ~1000x (instant ghosting);
        # log-space keeps warm-started raws in their short decade while the motion-gated covt
        # regularizer pushes near-STATIC Gaussians toward the ceiling, so static content
        # stays alive when a stream revisits it.
        duration_log_space: bool = False,
        # Post-decode duration floor (seconds; 0 = off). The renderer prunes at marginal<=0.05
        # (death radius 2.448*sigma_t); with fps-15 novel targets 0.067s from the nearest input,
        # any sigma_t < 0.0272s (duration < 0.054s) is INVISIBLE at every novel time (a
        # temporal death zone). A floor of ~0.09s (sigma_t 0.045) keeps every Gaussian alive
        # at novel midpoints (marginal 0.33) while staying below a typical sharp-regime median
        # duration (~0.136s). Pure clamp on the decoded value: warm-start safe, but EVAL TOOLS
        # MUST PASS THE SAME FLOOR.
        duration_floor: float = 0.0,
        scale_min: float = 0.001,       # world units; bounded sigmoid scale instead of 0.001*softplus
        scale_max: float = 0.03,        # ~30mm cap; at stride-2/512 a cell is ~6-16mm so this covers it
        scale_bias: float = -1.0,       # sigmoid(-1)*0.029+0.001 -> init ~8.5mm (NOT a smearing 0.1)
        velocity_max: float = 3.0,      # m/s (scale of the deg-0 ms3 coeff)
        omega_max: float = 2.0,         # rad/s (scale of the deg-0 omega coeff)
        ms3_deg: int = 1,               # position-motion polynomial degree (1 = linear)
        omega_deg: int = 0,             # angular-velocity polynomial degree (0 = no rotation)
        ms3_downmax_mult: float = 4.0,  # per-degree decay: coeff d scaled by max/mult**d (4DGT-style)
        omega_downmax_mult: float = 4.0,
        # Options matching the released 4DGT decode: a small-coefficient DEADZONE
        # (ms3_clamp=omega_clamp=1e-4) — near-static Gaussians become EXACTLY static instead
        # of micro-jittering into motion smear — and per-Gaussian footprint-relative scales.
        # Both default OFF.
        ms3_clamp: float = 0.0,         # |coeff| < clamp -> 0 (after the tanh bound)
        omega_clamp: float = 0.0,
        scale_footprint: bool = False,  # scale = pixel footprint (depth/f) x bounded
        # multiplier instead of one global [scale_min, scale_max] band for all depths
        # (near content blobs, far content speckles — a per-point pathology that a GLOBAL
        # w_scale regulariser cannot fix).
        footprint_mult_min: float = 0.25,
        footprint_mult_max: float = 8.0,
        footprint_cap: float = 0.12,    # absolute world-unit ceiling (4x the default scale_max)
        # STATIC BIT: one extra raw channel (appended LAST, so every existing channel index
        # is unchanged) decoded as a static-vs-dynamic gate. A static Gaussian bypasses
        # temporal death BY REPRESENTATION: cov_t is overridden to the duration ceiling
        # (sigma_t = duration_max/2, e.g. 2000 s at the log-decode ceiling 4000) and its
        # motion polynomial is ZEROED (a "static" Gaussian advected by a 66 ms-fitted
        # polynomial over minutes would teleport on refresh). "Persistent" thus becomes a
        # CLASSIFICATION (supervised by the flow residual, loss.w_static), not a magnitude
        # fighting the batch-sharpness optimum. The gate is a hard >0.5 threshold for the
        # override (render side); the SIGMOID value is attached to the returned Gaussians as
        # `.static_gate` for the BCE loss. Decode shift −0.5: a zero-init head channel gives
        # gate = sigmoid(−0.5) = 0.38 < 0.5 → the RENDER path (hard >0.5 override) is a
        # warm-start no-op, but the gate sits just below the decision boundary so the head
        # lr (5e-5) can move it within a short fine-tune. A deep shift (e.g. −6) would keep
        # it frozen off, since Adam moves this exclusive channel only ~lr/step. Only the
        # render override governs warm-start safety, not the raw gate value.
        # False = plain D4 layout.
        static_bit: bool = False,
    ) -> None:
        super().__init__()
        assert ms3_deg >= 1 and omega_deg >= 0
        assert not duration_log_space or duration_min > 0, "log-space duration needs duration_min > 0"
        self.static_bit = static_bit
        self.t_residual_max = t_residual_max
        self.duration_min = duration_min
        self.duration_max = duration_max
        self.duration_bias = duration_bias
        self.duration_log_space = duration_log_space
        self.duration_floor = duration_floor
        self.scale_min = scale_min
        self.scale_max = scale_max
        self.scale_bias = scale_bias
        self.velocity_max = velocity_max
        self.omega_max = omega_max
        self.ms3_deg = ms3_deg
        self.omega_deg = omega_deg
        self.ms3_downmax_mult = ms3_downmax_mult
        self.omega_downmax_mult = omega_downmax_mult
        self.ms3_clamp = ms3_clamp
        self.omega_clamp = omega_clamp
        self.scale_footprint = scale_footprint
        self.footprint_mult_min = footprint_mult_min
        self.footprint_mult_max = footprint_mult_max
        self.footprint_cap = footprint_cap
        if scale_footprint and not (0 < footprint_mult_min < footprint_mult_max):
            raise ValueError(f"footprint multiplier band invalid: "
                             f"[{footprint_mult_min}, {footprint_mult_max}]")

    _STATIC_LOGIT_SHIFT = 0.5   # gate = sigmoid(raw − 0.5): zero-init ⇒ 0.38 (<0.5 render no-op),
                                # shallow enough for the head lr to move it in a short fine-tune

    @property
    def D4(self) -> int:
        return 13 + 3 * self.ms3_deg + 3 * self.omega_deg + (1 if self.static_bit else 0)

    def forward(
        self,
        means: torch.Tensor,           # (B, N, 3) world points at time t
        raw: torch.Tensor,             # (B, N, D4)
        frame_timestamps: torch.Tensor,  # (B, N) per-Gaussian frame time (seconds)
        eps: float = 1e-8,
        footprint: torch.Tensor | None = None,  # (B, N) pixel footprint depth/f in
        #                                         world units (scale_footprint)
        pixel_base: torch.Tensor | None = None,  # (B, N, 3) each Gaussian's own
        #   source-pixel RGB in [0,1] for the residual colour decode. None -> absolute
        #   sigmoid colour decode.
    ) -> Gaussians4D:
        opacity = torch.sigmoid(raw[..., 0])
        if self.scale_footprint and footprint is not None:
            # Per-Gaussian adaptive band — the raw channels choose a MULTIPLE of
            # this Gaussian's own pixel footprint at its depth, so near and far content
            # both land at sensible screen-space sizes (one global band cannot).
            mult = (torch.sigmoid(raw[..., 1:4] + self.scale_bias)
                    * (self.footprint_mult_max - self.footprint_mult_min)
                    + self.footprint_mult_min)
            scales = (footprint.unsqueeze(-1) * mult).clamp(self.scale_min,
                                                            self.footprint_cap)
        else:
            # Bounded scale: sigmoid in [scale_min, scale_max]. A 0.001*softplus decode
            # (as in the 3D adapter) floors splats microscopic, which suits stride-1
            # per-pixel tiling but leaves gaps at stride-2.
            scales = torch.sigmoid(raw[..., 1:4] + self.scale_bias) * (self.scale_max - self.scale_min) + self.scale_min
        rotations = raw[..., 4:8]
        rotations = rotations / (rotations.norm(dim=-1, keepdim=True) + eps)
        if pixel_base is None:
            colors = torch.sigmoid(raw[..., 8:11])
        else:
            # Colour as a RESIDUAL on the Gaussian's own source pixel, the construction
            # WorldMirror/NeoVerse uses (their rasterizer sets the SH DC term to
            # RGB2SH(input pixel) and adds a zero-initialized predicted residual). We carry
            # flat RGB rather than SH, so the analogue is additive in colour space. The
            # point is the OPTIMISATION PROBLEM, not the parameterisation: "how much does
            # this pixel change" starts at the identity, whereas sigmoid(raw) has to regress
            # absolute RGB out of a 1024-d feature with no path back to the pixel it came
            # from.
            # Same sigmoid the absolute decode uses, re-centred and doubled so the
            # residual spans [-1, 1]: symmetric (colour must be able to DARKEN, not only
            # brighten) and full-range (a black pixel must still be able to reach white,
            # which a [-0.5, 0.5] residual cannot). sigmoid(0)-0.5 = 0, so a zeroed
            # channel reproduces the source pixel exactly.
            colors = (pixel_base + 2.0 * (torch.sigmoid(raw[..., 8:11]) - 0.5)
                      ).clamp(0.0, 1.0)
        t = frame_timestamps + torch.tanh(raw[..., 11]) * self.t_residual_max
        if self.duration_log_space:
            log_min, log_max = math.log(self.duration_min), math.log(self.duration_max)
            duration = torch.exp(torch.sigmoid(raw[..., 12] + self.duration_bias)
                                 * (log_max - log_min) + log_min)
        else:
            duration = (torch.sigmoid(raw[..., 12] + self.duration_bias)
                        * (self.duration_max - self.duration_min) + self.duration_min)
        if self.duration_floor > 0:
            duration = duration.clamp_min(self.duration_floor)
        cov_t = (0.5 * duration) ** 2  # variance s.t. ±duration ≈ ±2σ

        m0 = 13
        m1 = m0 + 3 * self.ms3_deg
        # Per-degree coefficient scaling (4DGT-style): coeff for dt^(d+1) is bounded by
        # velocity_max / mult**d. The renderer multiplies coeff d by dt^(d+1) (dt up to ~half the
        # clip window), so without this decay a flat velocity_max on a deg>=2 term diverges. For
        # ms3_deg=1 this reduces to a flat `* velocity_max`.
        ms3_scale = torch.tensor(
            [self.velocity_max / (self.ms3_downmax_mult ** d) for d in range(self.ms3_deg) for _ in range(3)],
            device=raw.device, dtype=raw.dtype,
        )
        ms3 = torch.tanh(raw[..., m0:m1]) * ms3_scale
        if self.ms3_clamp > 0:
            # 4DGT-style deadzone: near-zero coefficients become EXACTLY zero, so
            # near-static content is static instead of micro-jittering into smear.
            ms3 = torch.where(ms3.abs() < self.ms3_clamp, torch.zeros_like(ms3), ms3)
        if self.omega_deg > 0:
            omega_scale = torch.tensor(
                [self.omega_max / (self.omega_downmax_mult ** d) for d in range(self.omega_deg) for _ in range(3)],
                device=raw.device, dtype=raw.dtype,
            )
            omega = torch.tanh(raw[..., m1:m1 + 3 * self.omega_deg]) * omega_scale
            if self.omega_clamp > 0:
                omega = torch.where(omega.abs() < self.omega_clamp,
                                    torch.zeros_like(omega), omega)
        else:
            omega = raw[..., m1:m1]  # (..., 0) empty tensor

        static_gate = None
        if self.static_bit:
            # Static bit: hard override for the render path (cov_t to the
            # ceiling, motion zeroed); the sigmoid gate itself carries the BCE gradient.
            static_gate = torch.sigmoid(raw[..., -1] - self._STATIC_LOGIT_SHIFT)
            is_static = static_gate > 0.5
            cov_t = torch.where(is_static,
                                torch.full_like(cov_t, (0.5 * self.duration_max) ** 2),
                                cov_t)
            ms3 = torch.where(is_static[..., None], torch.zeros_like(ms3), ms3)
            if self.omega_deg > 0:
                omega = torch.where(is_static[..., None], torch.zeros_like(omega), omega)

        out = Gaussians4D(
            means=means.float(),
            scales=scales.float(),
            rotations=rotations.float(),
            opacities=opacity.float(),
            colors=colors.float(),
            t=t.float(),
            cov_t=cov_t.float(),
            ms3=ms3.float(),
            omega=omega.float(),
        )
        if static_gate is not None:
            # Attribute (NOT a dataclass field — Gaussians4D must stay the fixed _G_FIELDS
            # contract): the loss reads it; merge/render machinery never sees it.
            out.static_gate = static_gate.float()
        return out
