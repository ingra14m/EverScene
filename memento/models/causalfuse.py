"""CausalFuse: a learned streaming fuse-and-refine head over a frozen 4D emission model
(experimental; reference: SplatVoxel, arXiv 2503.14698).

Each pass (``CausalFuseHead.fuse``) takes the new pixel-aligned emissions — raw FreeTimeGS
fields plus per-Gaussian backbone features sampled from the gs head's fused DPT trunk —
and, optionally, the current refined map (fields + the head's own d_model features). It
returns refined Gaussians (full FreeTimeGS fields), their d_model features and the mask of
consumed map entries. The mechanism, in deposit -> attend -> residual-decode order:

1.  DEPOSIT (fixed op): every participant is advected to a common reference time
    ``t_ref`` by its OWN motion polynomial (correspondence without a point tracker), then
    splatted into a sparse fine voxel grid with the cloud-in-cell trilinear kernel
    (8 neighbors, differentiable weights). Per voxel we pool, opacity-weighted, the
    concatenation [22-dim raw Gaussian attributes ; d_model feature ; source flag] —
    passing splat FEATURES, not just params, as in SplatVoxel.
2.  COARSE ATTEND (learned): fine voxels pool into coarse cells (isotropic
    ``coarse_factor``), the top ``max_tokens`` coarse cells by accumulated weight run a
    small transformer (6 layers / 128 dim / 8 heads, SplatVoxel's config), and each fine
    voxel reads back its coarse context. Dropped coarse cells decode with zero context.
3.  RESIDUAL DECODE (learned): one refined Gaussian per ACTIVE fine voxel = pooled
    attributes + predicted residuals, with the head emitting FULL FreeTimeGS params —
    including sigma_t and the motion polynomial. The head sees fused cross-frame
    evidence, so it can own persistence: the residual after pooling is PREDICTED under
    photometric loss.

ZERO-INIT CONTRACT: the attribute/feature-residual output layers are zero-initialized,
so an untrained head is a closed-form merge — advect-to-t_ref, opacity-weighted pool,
velocity REBASED to t_ref as the deg-0 coefficient, higher motion degrees zeroed,
temporal center re-anchored at t_ref. Training moves away from this known merge.

CONSUMED-REPLACE SEMANTICS: the active voxel set = fine cells opened by the new
emissions (opacity above ``weight_floor``); map entries whose containing cell is active
are CONSUMED (removed, their evidence pooled); map entries elsewhere pass through
untouched. The refined output replaces the consumed entries, so map size is bounded by
visited surface cells, not by frames.

GRIDS: the persistent map uses ``WorldGrid``, a sparse HASH of world-space integer cells
(anchor-scaled units) — no dense extent, no sliding window, no re-anchoring, so unbounded
ego scenes need nothing special. World-uniform cells are non-adaptive over depth
(near-camera cells over-merge, far cells under-merge). The transient online fuse
(``build_online_set``) uses the depth-adaptive ``FrustumGrid``.

CHECKPOINT PAYLOAD (``checkpoint_payload`` / ``from_checkpoint``):
``{"causalfuse": asdict(CausalFuseConfig), "head": state_dict}``. Training checkpoints add
the trainer state plus ``emission_checkpoint`` / ``emission_step`` identifying the frozen
emission model.
"""

from __future__ import annotations

import math
import traceback as _traceback
from dataclasses import asdict, dataclass

import gc

import torch
import torch.utils.checkpoint
import torch.nn as nn
import torch.nn.functional as F

from memento.models.gaussian.gaussians import Gaussians4D
from memento.models.streaming import _G_FIELDS, advect_means
from memento.utils.rotation import axis_angle_to_quat, quat_mul

# ---------------------------------------------------------------------------- constants

# Raw pooled-attribute layout (P_RAW dims). This is BOTH the residual-decode base and,
# normalized, part of the fine-voxel embedding input.
#   [pos 0:3 | log_scales 3:6 | quat(XYZW, w>=0) 6:10 | color 10:13 | opacity 13 |
#    log_sigma_t 14 | t_off 15 | velocity@t_ref 16:19 | angvel@t_ref 19:22]
P_RAW = 22

_KEY_OFF = 1 << 20          # cell-coordinate offset -> non-negative 21-bit fields
_KEY_MAX = (1 << 20) - 2    # |cell| clamp; at fine_cell=0.01 this is +-10k world units


def checkpoint_frame_clean(fn, *args, **kwargs):
    """``torch.utils.checkpoint.checkpoint(..., use_reentrant=False)`` whose exceptions
    cannot leave a suspended generator behind.

    On some torch versions, an exception escaping a checkpoint region leaves that region's
    generator parked inside ``with _checkpoint_hook(...)``, kept alive by the exception's
    traceback. Whenever it is finally collected, its deferred hook pop can hit
    ``is_initialized && !tls.stack.empty() INTERNAL ASSERT`` and the rank can neither train
    nor exit, which hangs distributed training.

    Dropping the traceback HERE finalises this region's generator immediately, while its own
    hook entry is top-of-stack, so the pop is clean. Every nesting level must do this: the
    trainer wraps ``head.fuse`` in a checkpoint region and ``fuse`` wraps its per-voxel decode
    in another, so an OOM in the decode leaves TWO suspended generators. Relying on
    ``gc.collect()`` to finalise them would be relying on collection ORDER — if the outer one
    ran first it would pop the inner one's entry and corrupt the stack. With each level
    cleaning up its own frame the unwind is LIFO by construction.
    """
    try:
        return torch.utils.checkpoint.checkpoint(fn, *args, use_reentrant=False, **kwargs)
    except RuntimeError as err:           # torch.OutOfMemoryError subclasses RuntimeError
        is_oom = isinstance(err, torch.OutOfMemoryError)
        if not is_oom:
            # A real bug's traceback is evidence — print it BEFORE dropping the frames
            # (an OOM's traceback is noise; its message already carries the sizes).
            # Without this clean-up a forward-side RuntimeError can hang the rank just
            # like an OOM; with it, the exception reaches the step loop frame-clean,
            # where causalfuse.skip_exc_patterns decides skip-vs-die (e.g. CUDA indexing
            # INTERNAL ASSERTs).
            print("[checkpoint_frame_clean] non-OOM exception in a checkpoint region "
                  "(full traceback below; re-raised frame-clean):", flush=True)
            print("".join(_traceback.format_exception(type(err), err,
                                                      err.__traceback__)), flush=True)
        msg = str(err)
        err.__traceback__ = None
        del err
        gc.collect()
        torch.cuda.empty_cache()          # internally a no-op when CUDA is not up
        if is_oom:
            raise torch.OutOfMemoryError(msg) from None
        raise RuntimeError(msg) from None


@dataclass
class CausalFuseConfig:
    d_model: int = 128
    n_layers: int = 6
    n_heads: int = 8
    fine_cell: float = 0.01          # world units (anchor-scaled; ~1/3 of gs_scale_max)
    coarse_factor: int = 8           # coarse cell = coarse_factor * fine_cell
    max_tokens: int = 8192           # transformer token budget (top-K coarse by weight)
    backbone_feat_dim: int = 256     # DenseHead fused-DPT channel width
    ms3_deg: int = 4                 # MUST match the emission checkpoint contract
    omega_deg: int = 2
    pe_freqs: int = 6                # sinusoidal position-encoding octaves
    pos_scale: float = 1.0           # PE normalization (world unit = anchor median depth)
    # residual ranges (all tanh-bounded around the pooled base; zero raw == pooled)
    pos_residual_cells: float = 2.0  # +- this many fine cells
    scale_logres: float = 1.5        # log-space scale residual (x/÷ ~4.5)
    scale_max: float = 0.1           # refined splat cap (merged surfaces may exceed 0.03)
    sigma_min: float = 0.03          # sigma_t floor (s) — the renderer death line is 0.027
    sigma_max: float = 2000.0        # sigma_t ceiling (s) — the log-space duration decode regime
    sigma_logres: float = 4.0        # log-sigma residual reach per pass (x/÷ ~55)
    t_shift_max: float = 2.0         # refined t_c = t_ref + tanh(.)*this (s)
    vel_residual: float = 1.0        # deg-0 ms3 residual around the rebased velocity
    velocity_max: float = 3.0        # fresh higher-degree ms3 cap (adapter convention)
    vel_downmax_mult: float = 4.0    # per-degree decay (adapter convention)
    omega_residual: float = 0.5      # deg-0 omega residual around the rebased ang. vel.
    omega_max: float = 2.0
    omega_downmax_mult: float = 4.0
    weight_floor: float = 1e-3       # emissions below this opacity neither open nor feed cells
    decode_hidden: int = 256
    # --- fused online render (grid-aware head) ------------------------------------
    # grid_channels: extra embed inputs [log relative cell size, grid-type flag].
    # 0 = no grid channels (world-grid-only heads);
    # 2 = grid-aware, REQUIRED for the fused online render. Changes the embed weight
    # shape, so it is part of the checkpoint architecture config.
    grid_channels: int = 0
    # Frustum-grid geometry of the transient online fuse. Recorded IN THE HEAD CONFIG
    # so serving cannot silently diverge from training: the evaluator reads these from
    # the checkpoint, never from its own defaults.
    online_px: float = 2.0           # transverse cell size, in reference-camera pixels
    online_disp_bins: int = 64       # disparity resolution over the observed depth range
    online_margin: float = 0.2       # frustum margin (fraction of W/H) still fusable
    online_raw_recent: int = 2       # newest k frames stay RAW in front (k_raw)

    @property
    def n_res(self) -> int:
        # dpos 3 | dlogscale 3 | dquat 4 | dcolor 3 | dopa 1 | dt 1 | dlogsig 1
        # | ms3 3*deg | omega 3*deg
        return 16 + 3 * self.ms3_deg + 3 * self.omega_deg


# ---------------------------------------------------------------------- pure helpers


def pack_cells(cells: torch.Tensor) -> torch.Tensor:
    """(..., 3) int64 cell coords -> packed int64 key (bijective within +-_KEY_MAX)."""
    c = cells.clamp(-_KEY_MAX, _KEY_MAX) + _KEY_OFF
    return (c[..., 0] << 42) | (c[..., 1] << 21) | c[..., 2]


def unpack_cells(keys: torch.Tensor) -> torch.Tensor:
    """Packed int64 key -> (..., 3) int64 cell coords (inverse of pack_cells)."""
    mask = (1 << 21) - 1
    x = (keys >> 42) - _KEY_OFF
    y = ((keys >> 21) & mask) - _KEY_OFF
    z = (keys & mask) - _KEY_OFF
    return torch.stack([x, y, z], dim=-1)


def velocity_at(ms3: torch.Tensor, dt: torch.Tensor) -> torch.Tensor:
    """Instantaneous velocity of the ms3 polynomial at offset dt:
    d/dt [sum_d ms3_d dt^(d+1)] = sum_d (d+1) ms3_d dt^d. ms3 (N, 3*deg), dt (N,)."""
    v = torch.zeros_like(ms3[:, :3])
    dtc = dt[:, None]
    for d in range(ms3.shape[-1] // 3):
        v = v + (d + 1) * ms3[:, 3 * d:3 * d + 3] * dtc ** d
    return v


def angvel_at(omega: torch.Tensor, dt: torch.Tensor) -> torch.Tensor:
    """Instantaneous angular velocity of the omega polynomial at dt ((N,3); zeros when
    the checkpoint has no omega channels)."""
    if omega.shape[-1] == 0:
        return omega.new_zeros(omega.shape[0], 3)
    return velocity_at(omega, dt)


def advect_rotation(rot: torch.Tensor, omega: torch.Tensor, dt: torch.Tensor,
                    eps: float = 1e-8) -> torch.Tensor:
    """Compose the base XYZW quat with the omega polynomial's rotation over dt —
    mirrors GaussianRenderer4D._render_view."""
    if omega.shape[-1] == 0:
        return rot
    domega = torch.zeros_like(rot[:, :3])
    dtc = dt[:, None]
    for d in range(omega.shape[-1] // 3):
        domega = domega + omega[:, 3 * d:3 * d + 3] * dtc ** (d + 1)
    rot_t = quat_mul(rot, axis_angle_to_quat(domega))
    return rot_t / (rot_t.norm(dim=-1, keepdim=True) + eps)


def quat_align(q: torch.Tensor) -> torch.Tensor:
    """Fix the antipodal double cover before pooling: flip so w (XYZW index 3) >= 0."""
    return torch.where(q[..., 3:4] < 0, -q, q)


def attrs_at_time(fields: dict[str, torch.Tensor], t_ref: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Advect a field dict to t_ref and build the P_RAW attribute rows.

    Returns (pos (N,3) at t_ref, raw (N,P_RAW)). The velocity/angvel slots are REBASED
    to t_ref (instantaneous derivative of the polynomial), which is exactly the deg-0
    coefficient a t_ref-centered refined Gaussian needs — the zero-init decode therefore
    reproduces the closed-form "rebase deg-0, zero the curvature" merge."""
    dt = torch.full_like(fields["t"], float(t_ref)) - fields["t"]
    pos = advect_means(fields["means"], fields["ms3"], dt)
    rot = quat_align(advect_rotation(fields["rotations"], fields["omega"], dt))
    vel = velocity_at(fields["ms3"], dt)
    av = angvel_at(fields["omega"], dt)
    raw = torch.cat([
        pos,
        fields["scales"].clamp_min(1e-6).log(),
        rot,
        fields["colors"],
        fields["opacities"][:, None],
        0.5 * fields["cov_t"].clamp_min(1e-12).log()[:, None],   # log sigma_t
        (-dt)[:, None],                                          # t_off = t_c - t_ref
        vel,
        av,
    ], dim=-1)
    return pos, raw


def diffuse_floor(color: torch.Tensor, alpha: torch.Tensor,
                  scales: tuple[int, ...] = (8, 32), conf: float = 0.05) -> torch.Tensor:
    """FAIL-GRACEFULLY floor for online renders (training-free). Where coverage is
    thin, the baked white background bleeds through as
    high-contrast holes — cheap in PSNR, expensive in LPIPS; 4DGT's always-present TLoD
    coarse level is the learned version of this fix, ours is closed-form and causal
    (it uses only the render's own covered content).

    color (T,3,H,W) with the white bg baked in (renderer convention), alpha (T,H,W).
    Recover the premultiplied content C_pre = color - (1-a); build an alpha-weighted
    low-frequency fill per pyramid scale (coarse first, finer overrides where it has
    coverage); holes larger than the coarsest scale stay white (honest failure)."""
    a = alpha[:, None].clamp(0, 1)
    c_pre = (color - (1.0 - a)).clamp(0, 1)
    height, width = color.shape[-2:]
    base = torch.ones_like(color)                     # the white bg, outermost fallback
    for s in sorted(scales, reverse=True):            # coarse -> fine
        if height % s or width % s:
            continue
        # Interpolate PREMULTIPLIED quantities, divide after — dividing per-cell first
        # would let empty-cell values (0/eps = black) contaminate the bilinear blend.
        up_c = F.interpolate(F.avg_pool2d(c_pre, s), scale_factor=s,
                             mode="bilinear", align_corners=False)
        up_a = F.interpolate(F.avg_pool2d(a, s), scale_factor=s,
                             mode="bilinear", align_corners=False)
        fill = (up_c / up_a.clamp_min(1e-4)).clamp(0, 1)
        w = (up_a / conf).clamp(0, 1)
        base = w * fill + (1.0 - w) * base
    return (c_pre + (1.0 - a) * base).clamp(0, 1)


def composite_hot_over_map(hot_img: torch.Tensor, hot_alpha: torch.Tensor,
                           map_img: torch.Tensor) -> torch.Tensor:
    """Premultiplied hot-over-map composite with the white background baked into both
    renders (same algebra as the two-tier streaming composite):
    out = hot + (1-alpha)*(map - 1)."""
    return (hot_img + (1.0 - hot_alpha[:, None]) * (map_img - 1.0)).clamp(0, 1)


def gather_frame_features(fused: torch.Tensor, src_rc: torch.Tensor,
                          hw: tuple[int, int]) -> torch.Tensor:
    """Bilinearly sample one frame's fused DPT feature map at full-res source pixels.
    fused (C, h', w') at any sub-resolution of hw; src_rc (N, 2) = (row, col) in
    full-res pixels (the predictor's provenance ids). Returns (N, C)."""
    height, width = hw
    x = (src_rc[:, 1].float() + 0.5) / width * 2.0 - 1.0
    y = (src_rc[:, 0].float() + 0.5) / height * 2.0 - 1.0
    grid = torch.stack([x, y], dim=-1).view(1, 1, -1, 2)
    out = F.grid_sample(fused[None].float(), grid, mode="bilinear", align_corners=False)
    return out[0, :, 0].transpose(0, 1)


def merge_state(state_fields: dict | None, state_feat: torch.Tensor | None,
                refined: dict, refined_feat: torch.Tensor, consumed: torch.Tensor | None,
                opacity_floor: float) -> tuple[dict, torch.Tensor, int]:
    """Replace consumed map entries with the refined output (shared by RefineMap and the
    trainer's grad passes — pure tensor ops, keeps autograd when inputs require grad).
    Returns (fields, feat, n_dropped_floor)."""
    alive = refined["opacities"] > opacity_floor
    n_dropped = int((~alive).sum())
    ref_f = {f: t[alive] for f, t in refined.items()}
    ref_feat = refined_feat[alive]
    if state_fields is None:
        return ref_f, ref_feat, n_dropped
    keep = ~consumed
    fields = {f: torch.cat([state_fields[f][keep], ref_f[f]]) for f in _G_FIELDS}
    feat = torch.cat([state_feat[keep], ref_feat])
    return fields, feat, n_dropped


def _cic_from_cc(cc: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Cloud-in-cell in CONTINUOUS CELL COORDINATES (grid-agnostic): each point deposits
    into the 8 cells whose centers surround it. cc (N, 3) with containing cell =
    floor(cc). Returns (cells (N,8,3) int64, w3 (N,8) trilinear weights summing to 1).
    The weights are differentiable in cc (the discrete assignment is not — same regime
    as grid_sample)."""
    pc = cc - 0.5
    base = torch.floor(pc)
    frac = pc - base
    base = base.long()
    offs = torch.tensor(
        [[0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1],
         [1, 0, 0], [1, 0, 1], [1, 1, 0], [1, 1, 1]],
        device=cc.device, dtype=torch.long)
    cells = base[:, None, :] + offs[None]
    offs_f = offs.to(cc.dtype)
    w3 = torch.where(offs_f[None].bool(), frac[:, None, :], 1.0 - frac[:, None, :]).prod(-1)
    return cells, w3


def _cic_corners(pos: torch.Tensor, fine_cell: float) -> tuple[torch.Tensor, torch.Tensor]:
    """World-grid CIC: ``_cic_from_cc`` on world positions divided by ``fine_cell``."""
    return _cic_from_cc(pos / fine_cell)


class WorldGrid:
    """World-space uniform hash — the PERSISTENT-MAP grid. Voxel identity is stable
    across passes, which consumed-replace requires. kind flag 0."""

    kind = 0.0

    def __init__(self, fine_cell: float) -> None:
        self.h = float(fine_cell)

    def in_domain(self, pos: torch.Tensor) -> torch.Tensor:
        return torch.ones(pos.shape[0], dtype=torch.bool, device=pos.device)

    def cell_coords(self, pos: torch.Tensor) -> torch.Tensor:
        return pos / self.h

    def center_of(self, cc: torch.Tensor) -> torch.Tensor:
        """CONTINUOUS cell coords -> world position (int cell i center = center_of(i+0.5))."""
        return cc * self.h

    def extent_of(self, cells: torch.Tensor) -> torch.Tensor:
        """(V,) transverse metric cell size — constant for the world grid."""
        return torch.full((cells.shape[0],), self.h,
                          device=cells.device, dtype=torch.float32)


class FrustumGrid:
    """Camera-frustum (u, v, disparity) grid — the TRANSIENT online-fuse grid.

    Depth-adaptive by construction: a cell is ``px_cell`` pixels transverse at EVERY
    depth — raw-emission density parity near the camera (no detail loss) AND cross-
    frame association far away (emissions from different frames actually share cells).
    A single world cell size cannot serve both regimes: at fine_cell=0.01 a cell is
    ~7 px at depth 0.5 (12x under raw density -> detail loss) while adjacent-frame
    emissions at depth 5 sit ~15 mm apart (> cell -> fusion never fires).

    Voxel identity is per-call only — fine, the transient set is rebuilt every frame;
    the persistent map stays on WorldGrid. All three axes are OPEN uniform quantizations
    (scale/offset); the frustum bound is the ``in_domain`` participation test, not a
    grid extent. kind flag 1."""

    kind = 1.0

    def __init__(self, w2c: torch.Tensor, K_px: torch.Tensor, hw: tuple[int, int],
                 px_cell: float, d_lo: float, d_step: float, margin: float,
                 z_min: float = 0.05) -> None:
        w2c = w2c.float()
        self.R = w2c[:3, :3]
        self.t = w2c[:3, 3]
        self.Rc = self.R.T                       # c2w rotation
        self.tc = -self.R.T @ self.t             # camera center in world
        self.fx = float(K_px[0, 0])
        self.fy = float(K_px[1, 1])
        self.cx = float(K_px[0, 2])
        self.cy = float(K_px[1, 2])
        self.hw = hw
        self.px = float(px_cell)
        self.d_lo = float(d_lo)
        self.d_step = float(d_step)
        self.margin = float(margin)
        self.z_min = float(z_min)

    @classmethod
    def from_camera(cls, w2c: torch.Tensor, K_px: torch.Tensor, hw: tuple[int, int],
                    pos_ref: torch.Tensor, cfg: "CausalFuseConfig") -> "FrustumGrid":
        """Robust disparity range from the fuse participants' camera depths (both
        trainer and evaluator construct the grid through THIS factory from the same
        inputs, so the two sides cannot drift)."""
        w2c = w2c.float()
        cam = pos_ref.float() @ w2c[:3, :3].T + w2c[:3, 3]
        z = cam[:, 2]
        ok = torch.isfinite(z) & (z > 0.05)
        if bool(ok.any()):
            d = 1.0 / z[ok]
            d_lo = float(torch.quantile(d, 0.02))
            d_hi = float(torch.quantile(d, 0.98))
        else:                                    # degenerate: nothing in front
            d_lo, d_hi = 0.1, 10.0
        d_step = max((d_hi - d_lo) / max(cfg.online_disp_bins, 1), 1e-6)
        return cls(w2c, K_px, hw, cfg.online_px, d_lo, d_step, cfg.online_margin)

    def _cam(self, pos: torch.Tensor) -> torch.Tensor:
        return pos @ self.R.T + self.t

    def in_domain(self, pos: torch.Tensor) -> torch.Tensor:
        height, width = self.hw
        cam = self._cam(pos)
        z = cam[:, 2]
        zs = z.clamp_min(self.z_min)
        u = self.fx * cam[:, 0] / zs + self.cx
        v = self.fy * cam[:, 1] / zs + self.cy
        m_u, m_v = self.margin * width, self.margin * height
        return (torch.isfinite(cam).all(-1) & (z > self.z_min)
                & (u >= -m_u) & (u <= width + m_u)
                & (v >= -m_v) & (v <= height + m_v))

    def cell_coords(self, pos: torch.Tensor) -> torch.Tensor:
        cam = self._cam(pos)
        z = cam[:, 2].clamp_min(self.z_min)
        u = self.fx * cam[:, 0] / z + self.cx
        v = self.fy * cam[:, 1] / z + self.cy
        d = 1.0 / z
        return torch.stack([u / self.px, v / self.px,
                            (d - self.d_lo) / self.d_step], dim=-1)

    def center_of(self, cc: torch.Tensor) -> torch.Tensor:
        u = cc[:, 0] * self.px
        v = cc[:, 1] * self.px
        d = (self.d_lo + cc[:, 2] * self.d_step).clamp_min(1e-4)
        z = 1.0 / d
        x = (u - self.cx) * z / self.fx
        y = (v - self.cy) * z / self.fy
        cam = torch.stack([x, y, z], dim=-1)
        return cam @ self.Rc.T + self.tc

    def extent_of(self, cells: torch.Tensor) -> torch.Tensor:
        d = (self.d_lo + (cells[:, 2].float() + 0.5) * self.d_step).clamp_min(1e-4)
        return (1.0 / d) * self.px / self.fx


# ------------------------------------------------------------------------ the head


class _Block(nn.Module):
    """Pre-norm transformer block (SDPA attention + 4x MLP)."""

    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.n1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.n2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))
        self.heads = heads

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.qkv(self.n1(x)).chunk(3, dim=-1)

        def _h(t):
            return t.view(B, T, self.heads, C // self.heads).transpose(1, 2)

        a = F.scaled_dot_product_attention(_h(q), _h(k), _h(v))
        x = x + self.proj(a.transpose(1, 2).reshape(B, T, C))
        return x + self.mlp(self.n2(x))


class CausalFuseHead(nn.Module):
    """~5M-param fuse-and-refine head. See the module docstring for the mechanism."""

    def __init__(self, cfg: CausalFuseConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        if cfg.grid_channels not in (0, 2):
            raise ValueError(f"grid_channels must be 0 or 2, got {cfg.grid_channels}")
        self.feat_in = nn.Linear(cfg.backbone_feat_dim, d)
        # fine-voxel embedding: [normalized P_RAW | pooled feature | source frac | logW
        # | logn (| log rel cell size | grid kind, when grid_channels=2)]
        self.embed = nn.Linear(P_RAW + d + 3 + cfg.grid_channels, d)
        pe_dim = 3 + 6 * cfg.pe_freqs
        self.pe = nn.Linear(pe_dim, d)
        self.coarse_mlp = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        self.blocks = nn.ModuleList([_Block(d, cfg.n_heads) for _ in range(cfg.n_layers)])
        self.norm = nn.LayerNorm(d)
        self.dec = nn.Sequential(
            nn.Linear(2 * d, cfg.decode_hidden), nn.GELU(),
            nn.Linear(cfg.decode_hidden, cfg.decode_hidden), nn.GELU(),
        )
        self.out_res = nn.Linear(cfg.decode_hidden, cfg.n_res)
        self.out_feat = nn.Linear(cfg.decode_hidden, d)
        # ZERO-INIT CONTRACT: refined == pooled closed form at init (module docstring).
        nn.init.zeros_(self.out_res.weight)
        nn.init.zeros_(self.out_res.bias)
        nn.init.zeros_(self.out_feat.weight)
        nn.init.zeros_(self.out_feat.bias)
        freqs = 2.0 ** torch.arange(cfg.pe_freqs, dtype=torch.float32)
        self.register_buffer("pe_freq", freqs, persistent=False)

    # ---- checkpoint contract -------------------------------------------------------

    def checkpoint_payload(self) -> dict:
        return {"causalfuse": asdict(self.cfg), "head": self.state_dict()}

    @classmethod
    def from_checkpoint(cls, path: str, map_location: str = "cpu") -> "CausalFuseHead":
        ck = torch.load(path, map_location=map_location)
        if "causalfuse" not in ck:
            raise ValueError(f"{path}: not a CausalFuse head checkpoint "
                             f"(missing 'causalfuse' config block)")
        head = cls(CausalFuseConfig(**ck["causalfuse"]))
        head.load_state_dict(ck["head"])
        return head

    # ---- internals -----------------------------------------------------------------

    def _posenc(self, x: torch.Tensor) -> torch.Tensor:
        """Sinusoidal PE of positions relative to the current camera (V, 3) -> (V, d)."""
        xn = (x / self.cfg.pos_scale).clamp(-10.0, 10.0)
        ang = xn[:, :, None] * self.pe_freq[None, None, :]           # (V, 3, L)
        enc = torch.cat([xn, ang.sin().flatten(1), ang.cos().flatten(1)], dim=-1)
        return self.pe(enc)

    def _normalize_raw(self, A: torch.Tensor, center: torch.Tensor,
                       cell_extent: torch.Tensor) -> torch.Tensor:
        c = self.cfg
        return torch.cat([
            (A[:, 0:3] - center) / cell_extent[:, None],
            (A[:, 3:6] - math.log(0.01)) / 2.0,
            A[:, 6:10],
            A[:, 10:13] * 2.0 - 1.0,
            A[:, 13:14] * 2.0 - 1.0,
            (A[:, 14:15] - math.log(0.5)) / 4.0,
            A[:, 15:16].clamp(-4.0, 4.0) / 4.0,
            A[:, 16:19] / c.velocity_max,
            A[:, 19:22] / c.omega_max,
        ], dim=-1)

    def _decode(self, A: torch.Tensor, res: torch.Tensor, t_ref: float,
                cell_extent: torch.Tensor) -> dict:
        """Pooled attributes + residuals -> full FreeTimeGS fields (see layout notes).
        Position residual reach scales with the LOCAL cell size (depth-adaptive on the
        frustum grid; == fine_cell on the world grid)."""
        c = self.cfg
        eps = 1e-4
        pos_ref = A[:, 0:3] + (torch.tanh(res[:, 0:3])
                               * (c.pos_residual_cells * cell_extent[:, None]))
        scales = torch.exp(A[:, 3:6] + torch.tanh(res[:, 3:6]) * c.scale_logres)
        scales = scales.clamp(1e-5, c.scale_max)
        q = A[:, 6:10]
        q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        q = q + res[:, 6:10]
        q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        colors = torch.sigmoid(torch.logit(A[:, 10:13].clamp(eps, 1 - eps)) + res[:, 10:13])
        opac = torch.sigmoid(torch.logit(A[:, 13].clamp(eps, 1 - eps)) + res[:, 13])
        t_c = float(t_ref) + torch.tanh(res[:, 14]) * c.t_shift_max
        log_sig = (A[:, 14] + c.sigma_logres * torch.tanh(res[:, 15])).clamp(
            math.log(c.sigma_min), math.log(c.sigma_max))
        cov_t = torch.exp(log_sig) ** 2
        m0 = 16
        ms3_parts = [A[:, 16:19] + torch.tanh(res[:, m0:m0 + 3]) * c.vel_residual]
        for d in range(1, c.ms3_deg):
            lo = m0 + 3 * d
            ms3_parts.append(torch.tanh(res[:, lo:lo + 3])
                             * (c.velocity_max / c.vel_downmax_mult ** d))
        ms3 = torch.cat(ms3_parts, dim=-1)
        o0 = m0 + 3 * c.ms3_deg
        om_parts = [A[:, 19:22] + torch.tanh(res[:, o0:o0 + 3]) * c.omega_residual]
        for d in range(1, c.omega_deg):
            lo = o0 + 3 * d
            om_parts.append(torch.tanh(res[:, lo:lo + 3])
                            * (c.omega_max / c.omega_downmax_mult ** d))
        omega = (torch.cat(om_parts, dim=-1) if c.omega_deg > 0
                 else A.new_zeros(A.shape[0], 0))
        # Gaussians4D contract: `means` is the position AT t (the temporal center).
        # pos_ref lives at t_ref; advect by the refined polynomial over the shift.
        shift = t_c - float(t_ref)
        means = advect_means(pos_ref, ms3, shift)
        return {"means": means, "scales": scales, "rotations": q, "opacities": opac,
                "colors": colors, "t": t_c, "cov_t": cov_t, "ms3": ms3, "omega": omega}

    # ---- the fuse step ---------------------------------------------------------------

    def fuse(self, new_fields: dict, new_feat: torch.Tensor,
             map_fields: dict | None = None, map_feat: torch.Tensor | None = None,
             map_gate: torch.Tensor | None = None, *, t_ref: float,
             cam_pos: torch.Tensor,
             quantizer: "WorldGrid | FrustumGrid | None" = None,
             ) -> tuple[dict, torch.Tensor, torch.Tensor | None, dict]:
        """One refine pass. All field dicts are batch-free (N, ...) fp32 tensors.

        new_fields/new_feat: the aged frame's (or anchor block's) raw emissions + their
        backbone features (N_new, backbone_feat_dim). map_fields/map_feat: the current
        refined map (feat is d_model — the head's own recurrent feature). map_gate:
        optional (N_map,) multiplier from the multi-view error gate (0 = polluted
        history, excluded from pooling but still consumed/replaced).

        quantizer: None -> WorldGrid(cfg.fine_cell), the persistent-map grid. A
        FrustumGrid switches the pass to the transient online-fuse geometry;
        out-of-domain emissions do not participate — build_online_set keeps them raw
        in the render.

        Returns (refined_fields, refined_feat (V, d_model), consumed (N_map,) bool or
        None, stats). stats["used_new"] is the (N_new,) participation mask over the
        ORIGINAL new rows — the online render needs it to keep unfused evidence raw."""
        c = self.cfg
        dev = new_fields["means"].device
        q = quantizer if quantizer is not None else WorldGrid(c.fine_cell)
        cam = cam_pos.reshape(3).float().to(dev)
        n_new_rows = new_fields["means"].shape[0]

        pos_n, raw_n = attrs_at_time(new_fields, t_ref)
        w_n = new_fields["opacities"].float().clamp(0.0, 1.0)
        ok_n = pos_n.isfinite().all(-1) & (w_n > c.weight_floor) & q.in_domain(pos_n)
        pos_n, raw_n, w_n = pos_n[ok_n], raw_n[ok_n], w_n[ok_n]
        feat_n = self.feat_in(new_feat.float()[ok_n])
        if pos_n.shape[0] == 0:
            empty = {f: new_fields[f][:0] for f in _G_FIELDS}
            consumed = (None if map_fields is None
                        else torch.zeros(map_fields["means"].shape[0], dtype=torch.bool,
                                         device=dev))
            return empty, feat_n[:0], consumed, {"n_active": 0, "n_consumed": 0,
                                                 "n_refined": 0, "n_tokens": 0,
                                                 "used_new": ok_n}

        # Active set: fine cells CONTAINING at least one live new emission.
        cc_n = q.cell_coords(pos_n)
        active_keys = torch.unique(pack_cells(torch.floor(cc_n).long()))

        consumed = None
        parts_cc, parts_raw, parts_feat, parts_w, parts_src = \
            [cc_n], [raw_n], [feat_n], [w_n], [torch.zeros_like(w_n)]
        if map_fields is not None and map_fields["means"].shape[0] > 0:
            pos_m, raw_m = attrs_at_time(map_fields, t_ref)
            dom_m = pos_m.isfinite().all(-1) & q.in_domain(pos_m)
            cc_m = q.cell_coords(pos_m)
            key_m = pack_cells(torch.floor(cc_m).long())
            consumed = torch.isin(key_m, active_keys) & dom_m
            if bool(consumed.any()):
                w_m = map_fields["opacities"][consumed].float().clamp(0.0, 1.0)
                if map_gate is not None:
                    w_m = w_m * map_gate[consumed].float()
                parts_cc.append(cc_m[consumed])
                parts_raw.append(raw_m[consumed])
                parts_feat.append(map_feat[consumed].float())
                parts_w.append(w_m)
                parts_src.append(torch.ones_like(w_m))
        cc = torch.cat(parts_cc)
        raw = torch.cat(parts_raw)
        feat = torch.cat(parts_feat)
        w = torch.cat(parts_w)
        src = torch.cat(parts_src)

        # CIC deposit restricted to active cells. index_add_ is atomic-add on CUDA
        # (order non-deterministic at ~1e-7 rel) — negligible for the inputs of a
        # trained network (deterministic scatter matters for closed-form parameter
        # merging, not here).
        cells8, w3 = _cic_from_cc(cc)
        keys8 = pack_cells(cells8)                                   # (N, 8)
        in_active = torch.isin(keys8, active_keys)
        w8 = w[:, None] * w3 * in_active.to(w3.dtype)
        uk, inv = torch.unique(keys8.reshape(-1), return_inverse=True)
        inv = inv.view(-1, 8)
        V = uk.shape[0]
        payload = torch.cat([raw, feat, src[:, None]], dim=-1)       # (N, P_RAW + d + 1)
        D = payload.shape[-1]
        acc = payload.new_zeros(V, D)
        wsum = payload.new_zeros(V)
        cnt = payload.new_zeros(V)
        for k in range(8):
            acc.index_add_(0, inv[:, k], payload * w8[:, k:k + 1])
            wsum.index_add_(0, inv[:, k], w8[:, k])
            cnt.index_add_(0, inv[:, k], (w8[:, k] > 0).to(payload.dtype))
        keep_v = torch.isin(uk, active_keys) & (wsum > 1e-8)
        uk, acc, wsum, cnt = uk[keep_v], acc[keep_v], wsum[keep_v], cnt[keep_v]
        V = uk.shape[0]
        if V == 0:
            empty = {f: new_fields[f][:0] for f in _G_FIELDS}
            return empty, feat[:0], consumed, {"n_active": 0, "n_consumed": 0,
                                               "n_refined": 0, "n_tokens": 0,
                                               "used_new": ok_n}
        pooled = acc / wsum[:, None]
        A = pooled[:, :P_RAW]
        f_pool = pooled[:, P_RAW:P_RAW + c.d_model]
        s_pool = pooled[:, -1:]

        coords = unpack_cells(uk)
        center = q.center_of(coords.to(A.dtype) + 0.5)
        s_v = q.extent_of(coords).to(A.dtype)
        embed_in = [self._normalize_raw(A, center, s_v), f_pool, s_pool,
                    torch.log1p(wsum)[:, None], torch.log1p(cnt)[:, None]]
        if c.grid_channels:
            embed_in.append((s_v.clamp_min(1e-6) / c.fine_cell).log()[:, None])
            embed_in.append(torch.full_like(s_v[:, None], float(q.kind)))
        e = self.embed(torch.cat(embed_in, dim=-1)) + self._posenc(center - cam[None])

        # ---- coarse level + transformer
        ccoords = torch.div(coords, c.coarse_factor, rounding_mode="floor")
        cuk, cinv = torch.unique(pack_cells(ccoords), return_inverse=True)
        C_n = cuk.shape[0]
        cw = e.new_zeros(C_n).index_add_(0, cinv, wsum)
        ce = e.new_zeros(C_n, c.d_model).index_add_(0, cinv, e * wsum[:, None])
        ce = ce / cw.clamp_min(1e-8)[:, None]
        ccenter = q.center_of((unpack_cells(cuk).to(A.dtype) + 0.5) * c.coarse_factor)
        ctok = self.coarse_mlp(ce) + self._posenc(ccenter - cam[None])
        if C_n > c.max_tokens:
            kept = torch.topk(cw, c.max_tokens).indices
        else:
            kept = torch.arange(C_n, device=dev)
        x = ctok[kept][None]
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)[0]
        ctx_full = ctok.new_zeros(C_n, c.d_model)
        ctx_full[kept] = x
        ctx = ctx_full[cinv]

        # ---- residual decode (GRADIENT-CHECKPOINTED)
        # V is bounded only by the number of ACTIVE cells, and the fused ONLINE path
        # fuses the whole hot window at once: V reaches 3-5e5 there vs ~5e4 on the
        # age-out path. max_tokens caps the transformer (coarse cells) but NOT this
        # per-fine-voxel MLP, whose stored activations are ~4 x V x decode_hidden floats
        # PER render point — enough to exhaust an 80GB card. Recomputing the MLP in
        # backward is numerically identical (no dropout/randomness here) and trades
        # ~1.3x decode compute for ~3x less decode memory.
        def _decode_mlp(inp):
            h = self.dec(inp)
            return self.out_res(h), self.out_feat(h)

        dec_in = torch.cat([e, ctx], dim=-1)
        if self.training and dec_in.requires_grad:
            # frame-clean: this region NESTS inside the trainer's fuse region, so an OOM
            # here leaves two suspended generators — each level must finalise its own
            res_out, feat_res = checkpoint_frame_clean(_decode_mlp, dec_in)
        else:
            res_out, feat_res = _decode_mlp(dec_in)
        refined = self._decode(A, res_out, t_ref, s_v)
        # Recurrent features are residuals on the pooled evidence. Returning only the
        # zero-initialized branch would erase every backbone/map feature on the first
        # pass and make the feature-fusion path permanently uninformative.
        feat_out = f_pool + feat_res
        stats = {"n_active": V,
                 "n_consumed": 0 if consumed is None else int(consumed.sum()),
                 "n_refined": V, "n_tokens": int(kept.numel()),
                 "used_new": ok_n}
        return refined, feat_out, consumed, stats


# ------------------------------------------------------------ online render set


def build_online_set(head: "CausalFuseHead", frames: list, map_fields: dict | None,
                     map_feat: torch.Tensor | None, *, camera_w2c: torch.Tensor,
                     camera_K: torch.Tensor, hw: tuple[int, int], t_ref: float,
                     cam_pos: torch.Tensor, k_raw: int | None = None,
                     opacity_floor: float = 1e-3) -> tuple[dict | None, dict]:
    """THE shared online render-set constructor. The trainer's NEAR renders and the
    evaluator's ``--online_render fused`` MUST call this exact function, so the two
    sides cannot diverge.

    frames: ordered oldest->newest list of (fields, feat) — the hot window for the
    streaming render, or ALL causal-prefix frames with map_fields=None for a one-shot
    fuse of the entire prefix (no persistent map). The newest ``k_raw``
    frames stay RAW in front (detail insurance — NEAR targets sit between the last two
    inputs); the rest fuse on the FrustumGrid of the reference camera, consuming the
    in-frustum map entries as evidence WITHOUT mutating the map. Evidence the fuse
    cannot see (outside the frustum margin, below the opacity floor) stays raw in the
    render — fusion may replace evidence, never delete it.

    Returns (render_fields | None when there is nothing at all, stats). render_fields =
    concat[raw recent | raw unfused | refined(alive) | map not consumed] — ONE
    alpha-blend list (true depth ordering; no tier compositing)."""
    cfg = head.cfg
    if cfg.grid_channels != 2:
        raise ValueError(
            "the fused online render needs a grid-aware head (grid_channels=2); this "
            "checkpoint predates the fused online render; run it with --online_render raw")
    k = cfg.online_raw_recent if k_raw is None else int(k_raw)
    k = max(0, min(k, len(frames)))
    raw_frames = frames[len(frames) - k:] if k > 0 else []
    fuse_frames = frames[:len(frames) - k] if k > 0 else list(frames)
    stats = {"n_active": 0, "n_tokens": 0, "n_consumed": 0, "n_refined": 0,
             "n_raw_recent": sum(f[0]["means"].shape[0] for f in raw_frames),
             "n_unfused": 0, "n_map_rest": 0}
    parts: list[dict] = [f for f, _ in raw_frames]
    if fuse_frames:
        new_fields = {f: torch.cat([fr[f] for fr, _ in fuse_frames]) for f in _G_FIELDS}
        new_feat = torch.cat([ft for _, ft in fuse_frames])
        q = FrustumGrid.from_camera(camera_w2c, camera_K, hw,
                                    new_fields["means"], cfg)
        refined, _feat_out, consumed, fstats = head.fuse(
            new_fields, new_feat, map_fields, map_feat,
            t_ref=t_ref, cam_pos=cam_pos, quantizer=q)
        alive = refined["opacities"] > opacity_floor
        used = fstats["used_new"]
        stats.update(n_active=fstats["n_active"], n_tokens=fstats["n_tokens"],
                     n_consumed=fstats["n_consumed"],
                     n_refined=int(alive.sum()), n_unfused=int((~used).sum()))
        if bool((~used).any()):
            parts.append({f: new_fields[f][~used] for f in _G_FIELDS})
        if bool(alive.any()):
            parts.append({f: refined[f][alive] for f in _G_FIELDS})
        if map_fields is not None and map_fields["means"].shape[0] > 0:
            keep = ~consumed if consumed is not None else None
            rest = (map_fields if keep is None
                    else {f: map_fields[f][keep] for f in _G_FIELDS})
            stats["n_map_rest"] = rest["means"].shape[0]
            if rest["means"].shape[0] > 0:
                parts.append(rest)
    elif map_fields is not None and map_fields["means"].shape[0] > 0:
        stats["n_map_rest"] = map_fields["means"].shape[0]
        parts.append(map_fields)
    parts = [p for p in parts if p["means"].shape[0] > 0]
    if not parts:
        return None, stats
    render = {f: torch.cat([p[f] for p in parts]) for f in _G_FIELDS}
    return render, stats


# ------------------------------------------------------------------ inference container


class RefineMap:
    """Inference-side recurrent map state: the refined Gaussian set + its per-Gaussian
    d_model features. Replaces the MAP tier (GaussianSetManager renewal / TrackFuse);
    the hot tier and the replay archive stay untouched (NOW quality + exact history
    remain guaranteed elsewhere)."""

    def __init__(self, head: CausalFuseHead, max_live: int = 4_000_000,
                 opacity_floor: float = 1e-3) -> None:
        self.head = head
        self.max_live = max_live
        self.opacity_floor = opacity_floor
        self.fields: dict[str, torch.Tensor] | None = None
        self.feat: torch.Tensor | None = None

    @property
    def num_live(self) -> int:
        return 0 if self.fields is None else self.fields["means"].shape[0]

    def snapshot(self, include_archive: bool = False) -> Gaussians4D:
        """Renderable live set. include_archive accepted for interface parity with
        GaussianSetManager (the refined map has no expiry archive — sigma_t is learned)."""
        assert self.fields is not None and self.num_live > 0, "empty refined map"
        return Gaussians4D(**{f: self.fields[f][None] for f in _G_FIELDS})

    @torch.no_grad()
    def integrate(self, new_fields: dict, new_feat: torch.Tensor, t_ref: float,
                  cam_pos: torch.Tensor, gate: torch.Tensor | None = None) -> dict:
        """One deposit->attend->refine pass; consumed map entries are replaced by the
        refined output. Returns the pass stats (+ n_dropped / n_evicted)."""
        refined, feat_out, consumed, stats = self.head.fuse(
            {f: new_fields[f].float() for f in _G_FIELDS}, new_feat,
            self.fields, self.feat, gate, t_ref=t_ref, cam_pos=cam_pos)
        self.fields, self.feat, n_dropped = merge_state(
            self.fields, self.feat, refined, feat_out, consumed, self.opacity_floor)
        stats["n_dropped"] = n_dropped
        stats["n_evicted"] = 0
        if self.num_live > self.max_live:
            keep = torch.topk(self.fields["opacities"], self.max_live).indices
            stats["n_evicted"] = self.num_live - self.max_live
            self.fields = {f: t[keep] for f, t in self.fields.items()}
            self.feat = self.feat[keep]
        return stats
