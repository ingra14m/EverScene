# Portions adapted from 4DGT (CC BY-NC 4.0).

import torch
import torch.nn as nn
import torch.nn.functional as F

# Monochrome-view supervision: a mono pixel counts as "rendered" above this accumulated
# alpha. Past half opacity the rasterizer background no longer dominates the pixel, so
# errors there are attributable to the Gaussians rather than to missing geometry.
MONO_ALPHA_THRESH = 0.5


def _gaussian_window(win_size: int, sigma: float) -> torch.Tensor:
    """2D normalized Gaussian window (win_size, win_size), as used by 3DGS/4DGT SSIM."""
    coords = torch.arange(win_size, dtype=torch.float32) - (win_size - 1) / 2.0
    g = torch.exp(-(coords**2) / (2.0 * sigma**2))
    g = g / g.sum()
    return g[:, None] * g[None, :]


def ssim(x: torch.Tensor, y: torch.Tensor, window: torch.Tensor, data_range: float = 1.0) -> torch.Tensor:
    """Windowed SSIM (mean over the batch/spatial map) for ``(N, C, H, W)`` images in
    ``[0, data_range]``. Standard Gaussian-window SSIM (win=11, sigma=1.5, K=(0.01, 0.03)),
    matching 4DGT's ``ssim_utils``. Returns a scalar in ~[-1, 1] (1 == identical)."""
    c = x.shape[1]
    win = window.to(dtype=x.dtype, device=x.device)[None, None].expand(c, 1, *window.shape).contiguous()
    pad = window.shape[-1] // 2
    mu_x = F.conv2d(x, win, padding=pad, groups=c)
    mu_y = F.conv2d(y, win, padding=pad, groups=c)
    mu_x2, mu_y2, mu_xy = mu_x * mu_x, mu_y * mu_y, mu_x * mu_y
    sigma_x2 = F.conv2d(x * x, win, padding=pad, groups=c) - mu_x2
    sigma_y2 = F.conv2d(y * y, win, padding=pad, groups=c) - mu_y2
    sigma_xy = F.conv2d(x * y, win, padding=pad, groups=c) - mu_xy
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    ssim_map = ((2 * mu_xy + c1) * (2 * sigma_xy + c2)) / (
        (mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2)
    )
    return ssim_map.mean()


class NVSLoss(nn.Module):
    """Feed-forward NVS objective on rendered vs. target views.

    Photometric (all views): ``w_mse·MSE + w_l1·L1 + w_ssim·(1-SSIM)``, the canonical
    3DGS/4DGS objective; MSE is always computed for PSNR logging. Perceptual (on a view
    subset, see ``lpips_max_views`` / ``lpips_novel_only``): ``w_lpips·LPIPS(lpips_net)``
    plus an optional ``w_lpips_alex·LPIPS(alex)``.

    Optional terms (weight 0 = off):
      * ``w_mono``: luminance L1 + SSIM against monochrome auxiliary-camera views.
      * ``w_bidir_distill``: L1 to a detached bidirectional-teacher render.
      * ``w_distort`` / ``w_normal``: 2DGS depth-distortion / normal-consistency terms.
      * ``w_depth``: confidence-masked rendered-vs-predicted depth consistency.
      * ``w_depth_distill``: log-depth distillation of student depth to the frozen
        teacher; the trainer decays its weight to 0.
      * ``w_depth_gt`` / ``w_depth_gt_ssim``: scale-and-shift-invariant MSE / SSIM of the
        rendered target depth against dataset depth priors (4DGT's recipe).
      * Gaussian-parameter regularizers (need ``gaussians``; adapted from 4DGT):
        ``w_occ`` opacity entropy, ``w_scale`` splat size, ``w_ms3`` / ``w_omega`` motion
        magnitude, ``w_covt`` temporal extent (optionally motion-gated), and the
        flow-keyed ``w_static`` / ``w_mover_band`` / ``w_ms3_static`` terms, which need
        ``covt_flow_gate`` and per-Gaussian ``flow_speed``.

    With only ``w_mse`` / ``w_lpips`` / ``w_depth`` set, this is the static ``train.py``
    objective.
    """

    def __init__(
        self,
        w_mse: float = 1.0,
        w_lpips: float = 0.05,
        w_depth: float = 0.1,
        lpips_net: str = "vgg",
        conf_percentile: float = 0.3,
        w_l1: float = 0.0,
        w_ssim: float = 0.0,
        w_occ: float = 0.0,
        w_scale: float = 0.0,
        w_ms3: float = 0.0,
        w_omega: float = 0.0,
        w_covt: float = 0.0,
        w_depth_distill: float = 0.0,
        w_depth_gt: float = 0.0,
        w_depth_gt_ssim: float = 0.0,
        covt_prefer_long: bool = False,
        covt_motion_thresh: float = 0.0,
        covt_scale_veto: float = 0.0,
        lpips_max_views: int = 0,
        lpips_chunk: int = 0,
        # --- flow-keyed motion classification (needs per-Gaussian ``flow_speed``) ---
        covt_flow_gate: bool = False,      # key the covt near-static gate on the flow
        # prior instead of the model's own predicted ms3 speed (which is self-referential:
        # motion the model fails to fit reads as static). Where the prior is invalid the
        # predicted-speed gate still applies; the scale veto applies in both cases.
        flow_motion_thresh: float = 30.0,  # residual (ego-motion-compensated) flow speed
        # in px/s at training resolution; px/s, not px/frame, since fps varies by dataset.
        w_mover_band: float = 0.0,         # log-hinge keeping flow-classified movers'
        mover_band_lo: float = 0.03,       # sigma_t within [lo, hi] seconds: visible at
        mover_band_hi: float = 0.10,       # novel in-between times, yet short enough to stay sharp
        w_static: float = 0.0,             # BCE on the adapter's static-bit gate
        #                                    (``.static_gate``) vs the flow label
        #                                    static = flow_speed < flow_motion_thresh
        w_ms3_static: float = 0.0,         # degree-weighted L1 on flow-classified statics'
        # higher-order ms3 blocks (weight = block index) -> near-zero polynomial motion.
        lpips_novel_only: bool = False,    # draw the LPIPS view subset from novel (non-
        # input) frames only; input-time frames are already well fit.
        # --- 2DGS surface regularizers ---
        w_distort: float = 0.0,
        w_normal: float = 0.0,
        # --- AlexNet LPIPS ---
        w_lpips_alex: float = 0.0,         # added to the VGG term, on the same view subset
        lpips_alex_scale: float = 1.0,     # evaluate the Alex term at this render scale
        # (LPIPS patch statistics are scale-sensitive; antialiased bilinear resize).
        # Bidirectional self-distillation (StreamVGGT's recipe, applied at the render
        # level): the trainer supplies teacher_color = the same weights run without the
        # causal mask, rendered at the same views with the same prefix visibility. Only
        # the attention mask differs, so the term teaches the causal model to emit what
        # hindsight would emit for the frames it has seen, without leaking future frames.
        w_bidir_distill: float = 0.0,
        # Luminance L1 + SSIM on monochrome auxiliary-camera (e.g. Aria SLAM) target
        # views. Windows without such views simply skip the term.
        w_mono: float = 0.0,
    ) -> None:
        super().__init__()
        self.w_mse = w_mse
        self.w_depth_distill = w_depth_distill
        self.w_depth_gt = w_depth_gt
        self.w_depth_gt_ssim = w_depth_gt_ssim
        self.w_lpips = w_lpips
        self.w_depth = w_depth
        self.conf_percentile = conf_percentile
        self.w_l1 = w_l1
        self.w_ssim = w_ssim
        self.w_occ = w_occ
        self.w_scale = w_scale
        self.w_ms3 = w_ms3
        self.w_omega = w_omega
        self.w_covt = w_covt
        self.covt_prefer_long = covt_prefer_long
        self.covt_motion_thresh = covt_motion_thresh
        self.covt_scale_veto = covt_scale_veto
        self.lpips_max_views = lpips_max_views
        self.lpips_chunk = int(lpips_chunk)
        self.covt_flow_gate = covt_flow_gate
        self.flow_motion_thresh = flow_motion_thresh
        self.w_mover_band = w_mover_band
        self.mover_band_lo = mover_band_lo
        self.mover_band_hi = mover_band_hi
        self.w_static = w_static
        self.w_ms3_static = w_ms3_static
        self.lpips_novel_only = lpips_novel_only
        self.w_distort = w_distort
        self.w_normal = w_normal
        if (w_mover_band > 0 or w_ms3_static > 0) and not covt_flow_gate:
            # Both terms consume the flow classification, which exists only with the gate
            # on (and data.load_flow); without it they would silently do nothing.
            print("[NVSLoss] WARNING: w_mover_band/w_ms3_static are set but covt_flow_gate "
                  "is OFF — the mover-band and static-decay terms will silently no-op",
                  flush=True)

        self.w_lpips_alex = w_lpips_alex
        self.lpips_alex_scale = lpips_alex_scale
        self.w_bidir_distill = w_bidir_distill
        self.w_mono = w_mono
        if not (0.1 <= lpips_alex_scale <= 1.0):
            raise ValueError(f"lpips_alex_scale must be in [0.1, 1.0], "
                             f"got {lpips_alex_scale}")

        self.register_buffer("_ssim_window", _gaussian_window(11, 1.5), persistent=False)

        self.lpips = None
        if w_lpips > 0:
            import lpips as lpips_lib

            net = lpips_lib.LPIPS(net=lpips_net, verbose=False)
            for p in net.parameters():
                p.requires_grad_(False)
            net.eval()
            self.lpips = net
        self.lpips_alex = None
        if w_lpips_alex > 0:
            import lpips as lpips_lib

            net = lpips_lib.LPIPS(net="alex", verbose=False)
            for p in net.parameters():
                p.requires_grad_(False)
            net.eval()
            self.lpips_alex = net

    def _perceptual(self, net, cl, tl):
        """LPIPS over the selected views, optionally in checkpointed chunks.

        LPIPS-VGG activations at 512x512 are the largest allocation in this loss. Chunking
        alone does not lower the peak (backward needs every chunk's activations), so each
        chunk is recomputed under checkpoint and the peak scales with ``lpips_chunk``
        instead of ``lpips_max_views``. Exact by construction: each chunk's mean is
        weighted by its view count, which sums to the flat mean over all selected views.
        """
        n = cl.shape[0]
        k = self.lpips_chunk
        if not k or n <= k:
            return net(cl * 2 - 1, tl * 2 - 1).mean()

        def _one(c, t):
            return net(c * 2 - 1, t * 2 - 1).mean()

        out = None
        for i in range(0, n, k):
            c, t = cl[i:i + k], tl[i:i + k]
            part = torch.utils.checkpoint.checkpoint(_one, c, t, use_reentrant=False)
            part = part * (c.shape[0] / n)
            out = part if out is None else out + part
        return out

    def forward(
        self,
        rendered: dict[str, torch.Tensor],
        target: torch.Tensor,                       # (B, S, 3, H, W) in [0, 1]
        predictions: dict[str, torch.Tensor],
        gaussians=None,                             # Gaussians4D, for the reg terms
        target_is_input=None,                       # (B, S) bool: target coincides with an input time
        target_is_future=None,                      # (B, S) bool: revisit target after the
        #                                             input window; L1/SSIM supervised, excluded
        #                                             from LPIPS (future movers are unpredictable,
        #                                             LPIPS would push blur), logged as psnr_future
        target_depth=None,                          # (B, S, H, W) metric depth prior (0/None = none)
        target_depth_valid=None,                    # (B, S, H, W) bool
        flow_speed=None,                            # (B, N) per-Gaussian residual-flow speed,
        #                                             px/s at training resolution
        flow_speed_valid=None,                      # (B, N) bool: prior valid at that pixel
        teacher_color=None,                         # (B, S, 3, H, W) bidirectional-teacher
        #                                             render, detached
        mono_rendered=None,                         # (B, M, 3, h, w) renders at the mono
        #                                             target views
        mono_target=None,                           # (B, M, 3, h, w) mono frames (gray
        #                                             content in RGB channels)
        mono_alpha=None,                            # (B, M, 1, h, w) render coverage; see
        #                                             the mask note in the mono block below
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        color = rendered["color"]                   # (B, S, 3, H, W) in [0, 1]
        b, s, c, h, w = color.shape
        cflat = color.reshape(b * s, c, h, w)
        tflat = target.reshape(b * s, c, h, w)

        # --- photometric ---
        mse = torch.nan_to_num(F.mse_loss(color, target))     # always logged (drives PSNR)
        total = self.w_mse * mse
        logs = {"mse": mse.detach()}

        # recon (input-time) vs novel-time PSNR: a coasting 4D model shows HIGH psnr_recon but flat
        # psnr_novel (superset target_mode) — log both so this is visible on a long run.
        if target_is_input is not None:
            with torch.no_grad():
                pv = ((color - target) ** 2).reshape(b, s, -1).mean(-1)   # (B,S) per-view mse
                m = target_is_input.to(pv.device).reshape(b, s).bool()
                fut = (target_is_future.to(pv.device).reshape(b, s).bool()
                       if target_is_future is not None
                       else torch.zeros_like(m))
                if m.any():
                    logs["psnr_recon"] = -10.0 * torch.log10(pv[m].mean().clamp_min(1e-8))
                # psnr_novel stays comparable across runs: future views are logged
                # SEPARATELY, not folded into the novel trend.
                novel = ~m & ~fut
                if novel.any():
                    logs["psnr_novel"] = -10.0 * torch.log10(pv[novel].mean().clamp_min(1e-8))
                if fut.any():
                    logs["psnr_future"] = -10.0 * torch.log10(pv[fut].mean().clamp_min(1e-8))

        if self.w_l1 > 0:
            l1 = torch.nan_to_num(F.l1_loss(color, target))
            total = total + self.w_l1 * l1
            logs["l1"] = l1.detach()

        if self.w_mono > 0 and mono_rendered is not None and mono_target is not None:
            # Compare in luminance: the Gaussians are RGB, the auxiliary sensor is mono.
            # Rec.601 weights; keep 3 channels (broadcast) so the shared SSIM window
            # path is used unchanged.
            lw = mono_rendered.new_tensor([0.299, 0.587, 0.114]).view(1, 1, 3, 1, 1)
            ry = (mono_rendered * lw).sum(dim=2, keepdim=True).expand_as(mono_rendered)
            ty = (mono_target * lw).sum(dim=2, keepdim=True).expand_as(mono_target)
            mb, ms = ry.shape[:2]
            # Coverage mask. Aria's SLAM cameras have a much wider field of view than the
            # RGB camera and point off its axis, so a large, window-dependent part of each
            # mono frame was never observed by the RGB stream and holds only the
            # rasterizer's background. A dense loss there adds a coverage-driven offset
            # that hides the learning signal and pulls boundary Gaussians outward into
            # empty space. Score only rendered pixels; splicing the detached target into
            # the uncovered region keeps SSIM's window from seeing a synthetic edge at the
            # coverage boundary while passing no gradient there.
            if mono_alpha is not None:
                mask = (mono_alpha.detach() >= MONO_ALPHA_THRESH).expand_as(ry)
                denom = mask.sum().clamp(min=1).to(ry.dtype)
                m_l1 = torch.nan_to_num(((ry - ty).abs() * mask).sum() / denom)
                ry = torch.where(mask, ry, ty.detach())
                logs["mono_cov"] = mask.to(ry.dtype).mean().detach()
            else:
                m_l1 = torch.nan_to_num(F.l1_loss(ry, ty))
            m_ssim = 1.0 - ssim(ry.reshape(mb * ms, *ry.shape[2:]),
                                ty.reshape(mb * ms, *ty.shape[2:]), self._ssim_window)
            m_term = m_l1 + 0.3 * m_ssim
            total = total + self.w_mono * m_term
            logs["mono"] = m_term.detach()
            logs["mono_views"] = torch.tensor(float(ms))

        if self.w_bidir_distill > 0:
            if teacher_color is None:
                # Warn on every forward: a configured distill term without a teacher
                # would otherwise be silently inactive.
                print("[NVSLoss] WARNING: w_bidir_distill > 0 but no teacher_color — "
                      "the bidirectional distill term is silently off", flush=True)
            else:
                bd = torch.nan_to_num(F.l1_loss(color, teacher_color))
                total = total + self.w_bidir_distill * bd
                logs["bidir_distill"] = bd.detach()

        if self.w_ssim > 0:
            ssim_l = 1.0 - ssim(cflat, tflat, self._ssim_window)
            total = total + self.w_ssim * ssim_l
            logs["ssim"] = ssim_l.detach()

        run_vgg = self.lpips is not None and self.w_lpips > 0
        run_alex = self.lpips_alex is not None and self.w_lpips_alex > 0
        if run_vgg or run_alex:
            cl, tl = cflat, tflat
            # Future (revisit) views never enter LPIPS: their movers are unpredictable, and
            # the perceptual term would trade static sharpness for mover blur.
            excl = (target_is_future.to(color.device).reshape(-1).bool()
                    if target_is_future is not None else None)
            pool = None
            if self.lpips_novel_only and target_is_input is not None:
                # Draw the LPIPS budget from novel frames only; an evenly spaced all-views
                # subset spends about half its views on input-time frames that are already
                # well fit. Selection uses the flattened (b*s) novel mask. Falls back to the
                # default subset below when the mask is absent or all views are inputs.
                novel = (~target_is_input.to(color.device).reshape(b, s).bool()).reshape(-1)
                if excl is not None:
                    novel = novel & ~excl
                if novel.any():
                    pool = novel.nonzero(as_tuple=True)[0]
            if pool is None and excl is not None and bool(excl.any()):
                # Future views present but no novel pool (or novel_only off): fall back to
                # all non-future views so LPIPS still never sees the future.
                elig = (~excl).nonzero(as_tuple=True)[0]
                if elig.numel():
                    pool = elig
            if pool is not None:
                if self.lpips_max_views and pool.numel() > self.lpips_max_views:
                    pick = torch.linspace(0, pool.numel() - 1, self.lpips_max_views,
                                          device=color.device).round().long()
                    pool = pool[pick]                # evenly spaced over the novel views
                cl, tl = cflat[pool], tflat[pool]
            elif self.lpips_max_views and s > self.lpips_max_views:
                # LPIPS-VGG activations at full resolution dominate memory with many targets;
                # evaluate the perceptual term on an evenly spaced view subset per batch
                # (spanning input and novel times). L1/SSIM/MSE above cover all views.
                vidx = torch.linspace(0, s - 1, self.lpips_max_views, device=color.device).round().long()
                sel = (torch.arange(b, device=color.device).view(b, 1) * s + vidx.view(1, -1)).reshape(-1)
                cl, tl = cflat[sel], tflat[sel]
            if run_vgg:
                lp = torch.nan_to_num(self._perceptual(self.lpips, cl, tl))
                total = total + self.w_lpips * lp
                logs["lpips"] = lp.detach()
            if run_alex:
                ca, ta = cl, tl
                if self.lpips_alex_scale < 1.0:
                    # e.g. 0.5 to match evaluation at half resolution; antialiased
                    # bilinear approximates the evaluation resize's patch statistics
                    ca = F.interpolate(cl, scale_factor=self.lpips_alex_scale,
                                       mode="bilinear", align_corners=False,
                                       antialias=True)
                    ta = F.interpolate(tl, scale_factor=self.lpips_alex_scale,
                                       mode="bilinear", align_corners=False,
                                       antialias=True)
                lpa = torch.nan_to_num(self._perceptual(self.lpips_alex, ca, ta))
                total = total + self.w_lpips_alex * lpa
                logs["lpips_alex"] = lpa.detach()

        # --- native 2DGS surface regularizers ---
        if self.w_distort > 0:
            if "distort" not in rendered:
                raise ValueError("w_distort > 0 requires the 2DGS renderer's 'distort' output")
            distort = rendered["distort"]
            expected = (b, s, 1, h, w)
            if tuple(distort.shape) != expected:
                raise ValueError(f"2DGS distort must have shape {expected}, got {tuple(distort.shape)}")
            finite = torch.isfinite(distort)
            safe_distort = torch.nan_to_num(distort, nan=0.0, posinf=0.0, neginf=0.0)
            distort_l = (safe_distort * finite).sum() / finite.sum().clamp_min(1)
            total = total + self.w_distort * distort_l
            logs["distort"] = distort_l.detach()

        if self.w_normal > 0:
            missing = {"normal", "surface_normal"} - rendered.keys()
            if missing:
                raise ValueError(
                    f"w_normal > 0 requires the 2DGS renderer outputs {sorted(missing)}"
                )
            normal = rendered["normal"]
            surface_normal = rendered["surface_normal"]
            expected = (b, s, 3, h, w)
            if tuple(normal.shape) != expected or tuple(surface_normal.shape) != expected:
                raise ValueError(
                    "2DGS normal and surface_normal must both have shape "
                    f"{expected}, got {tuple(normal.shape)} and {tuple(surface_normal.shape)}"
                )
            normal_error = 1.0 - (normal * surface_normal).sum(dim=2)
            valid = rendered["alpha"].reshape(b, s, h, w) > 1e-4
            valid = valid & torch.isfinite(normal_error)
            safe_error = torch.nan_to_num(normal_error, nan=0.0, posinf=0.0, neginf=0.0)
            normal_l = (safe_error * valid).sum() / valid.sum().clamp_min(1)
            total = total + self.w_normal * normal_l
            logs["normal"] = normal_l.detach()

        # --- confidence-masked depth consistency: rendered vs. predicted depth on the
        # high-confidence, covered pixels (off by default for 4D) ---
        if self.w_depth > 0 and "depth" in rendered:
            rdepth = rendered["depth"].reshape(b, s, h, w)
            pdepth = predictions["depth"][..., 0].detach()           # (B, S, H, W)
            conf = predictions["depth_conf"].detach().float()         # (B, S, H, W)
            thr = torch.quantile(conf.reshape(b, s, -1), self.conf_percentile, dim=-1)  # (B, S)
            conf_mask = conf > thr[..., None, None]
            cov_mask = rendered["alpha"].reshape(b, s, h, w) > 0.5
            err = (rdepth - pdepth).abs()
            mask = (conf_mask & cov_mask).float() * torch.isfinite(err).float()
            depth_l = (torch.nan_to_num(err) * mask).sum() / mask.sum().clamp_min(1.0)
            total = total + self.w_depth * depth_l
            logs["depth"] = depth_l.detach()

        # --- depth distillation: anchor trainable student depth to the frozen teacher depth ---
        # log-depth MSE on the teacher's top-50%-confidence pixels (scale-robust, edge-tolerant).
        # Decay the weight to 0 over training (train_4d schedule): a constant weight ties the
        # student to the blurrier 1/4-res teacher and reproduces its softness.
        if self.w_depth_distill > 0 and "teacher_depth" in predictions and "depth" in predictions:
            sd = predictions["depth"]
            td = predictions["teacher_depth"]
            sd = sd[..., 0] if sd.dim() == 5 else sd                       # (B,S,H,W)
            td = (td[..., 0] if td.dim() == 5 else td).detach()
            conf = predictions["teacher_depth_conf"].detach().float()      # (B,S,H,W)
            bsz = conf.shape[0]
            # median (== 0.5 quantile) via torch.median: torch.quantile errors above ~16M elements,
            # and at 128 frames x 512^2 the conf tensor is ~33.5M elements (4D NVS multiscale).
            thr = conf.reshape(bsz, -1).median(dim=-1).values               # per-sample median conf
            mask = (conf > thr.view(bsz, *([1] * (conf.dim() - 1)))).float()
            err = (torch.log(sd.clamp_min(1e-3)) - torch.log(td.clamp_min(1e-3))) ** 2
            distill = torch.nan_to_num(err * mask).sum() / mask.sum().clamp_min(1.0)
            total = total + self.w_depth_distill * distill
            logs["distill"] = distill.detach()

        # --- dataset depth priors: scale-and-shift-invariant MSE on rendered target depth ---
        # 4DGT's recipe: per-frame least-squares affine alignment pred->GT (detached, so only
        # the shape gradient flows), normalize both by the GT valid range (scale-free across
        # scenes/datasets), mask invalid pixels, masked MSE. Affine invariance is essential
        # because the priors are monocular estimates (e.g. Depth Anything V2 anchored to a metric depth model), and it
        # also absorbs the anchor-scale world unit. Unlike the decaying teacher distill, this
        # supervises the rendered depth at all target (incl. novel) times throughout training.
        if (self.w_depth_gt > 0 or self.w_depth_gt_ssim > 0) \
                and target_depth is not None and "depth" in rendered:
            rd = rendered["depth"].reshape(b, s, h, w)
            al = rendered["alpha"].reshape(b, s, h, w)
            pred = (rd / al.clamp_min(1e-6)).reshape(b * s, -1)   # accumulated -> expected depth
            gt = target_depth.reshape(b * s, -1).float()
            m = (target_depth_valid.reshape(b * s, -1) & (al.reshape(b * s, -1) > 0.5)
                 & torch.isfinite(pred)).float()
            n = m.sum(-1)
            a00 = (m * pred * pred).sum(-1)
            a01 = (m * pred).sum(-1)
            r0 = (m * pred * gt).sum(-1)
            r1 = (m * gt).sum(-1)
            det = a00 * n - a01 * a01
            frame_ok = (n >= 128) & (det.abs() > 1e-8)            # enough pixels, non-degenerate fit
            det = torch.where(frame_ok, det, torch.ones_like(det))
            sc = ((n * r0 - a01 * r1) / det).detach()
            sh = ((a00 * r1 - a01 * r0) / det).detach()
            # Large FINITE sentinels (not +/-inf): identical min/max for frames with valid pixels
            # (metric depth << 1e9), but keep an all-invalid frame finite so its (masked-to-0)
            # contribution does not poison the backward with nan (inf-inf -> nan, nan*mask0 -> nan grad).
            gmin = torch.where(m > 0, gt, gt.new_tensor(1e9)).amin(-1)
            rng = (torch.where(m > 0, gt, gt.new_tensor(-1e9)).amax(-1) - gmin).clamp_min(1e-6)
            pn = (pred * sc[:, None] + sh[:, None] - gmin[:, None]) / rng[:, None]
            gn = (gt - gmin[:, None]) / rng[:, None]
            per_frame = (torch.nan_to_num((pn - gn) ** 2) * m).sum(-1) / n.clamp_min(1.0)
            fok = frame_ok.float()
            dgt = (per_frame * fok).sum() / fok.sum().clamp_min(1.0)
            total = total + self.w_depth_gt * dgt
            logs["depth_gt"] = dgt.detach()

            # Depth-SSIM sub-term (4DGT trains depth with MSE 0.1 + SSIM 0.04; SSIM adds the
            # local-structure/edge sensitivity the pixel MSE lacks). Runs on the same
            # aligned+normalized maps, valid-masked by zero-fill (priors are dense, edge
            # effects minimal), excluding frames with a degenerate fit.
            if self.w_depth_gt_ssim > 0 and frame_ok.any():
                sel = frame_ok.nonzero(as_tuple=True)[0]
                # nan_to_num on the inputs (NaN*mask(0)=NaN would poison the conv); the logged
                # value is the same sanitized value that enters the total.
                dp_ = torch.nan_to_num(pn.clamp(0.0, 1.0) * m).reshape(b * s, 1, h, w)[sel]
                dg_ = torch.nan_to_num(gn.clamp(0.0, 1.0) * m).reshape(b * s, 1, h, w)[sel]
                dssim = torch.nan_to_num(1.0 - ssim(dp_, dg_, self._ssim_window))
                total = total + self.w_depth_gt_ssim * dssim
                logs["depth_gt_ssim"] = dssim.detach()

        # --- Gaussian-parameter regularizers (4DGT-style; need the gaussians handle) ---
        if gaussians is not None:
            # Flow-keyed static/mover classification from the residual-flow prior. (The
            # predicted-speed gate is self-referential: movers the model cannot fit read
            # speed ~0 and get pushed long-lived.) Mask order: the band prior and static
            # decay consume these pre-veto masks; the scale veto applies only to the covt
            # persistence mask below, so a scale-capped flow-static Gaussian is never
            # treated as a mover and dragged into the short mover band.
            flow_slow = flow_fast = flow_ok = None
            if self.covt_flow_gate and flow_speed is not None and flow_speed_valid is not None:
                flow_ok = flow_speed_valid.bool()
                below = flow_speed < self.flow_motion_thresh
                flow_slow = below & flow_ok
                flow_fast = (~below) & flow_ok
                n_ok = flow_ok.float().sum()
                logs["flow_static_frac"] = (flow_slow.float().sum()
                                            / n_ok.clamp_min(1.0)).detach()
                logs["flow_valid_frac"] = flow_ok.float().mean().detach()
            # Static-bit gate supervision with the flow label. The gate's only training
            # signal is this BCE (the render path applies a hard >0.5 threshold without
            # gradient), so the flow prior fully owns the static/mover decision.
            if self.w_static > 0 and getattr(gaussians, "static_gate", None) is not None:
                gate = gaussians.static_gate.clamp(1e-6, 1.0 - 1e-6)
                # Shape guard: the boolean mask must match the gate exactly, else the BCE
                # backward's index_put scatters out of bounds (async CUDA IMA).
                if (flow_ok is not None and gate.shape == flow_ok.shape and flow_ok.any()):
                    label = (flow_speed < self.flow_motion_thresh).float()
                    bce = F.binary_cross_entropy(gate[flow_ok], label[flow_ok].detach())
                    total = total + self.w_static * bce
                    logs["static_bce"] = bce.detach()
                    logs["static_frac"] = (gate > 0.5).float().mean().detach()
                else:
                    # No valid flow label in this batch (e.g. a sequence without a flow
                    # prior; can happen on a single rank in a mixed-dataset run). The static
                    # channel's only gradient path is this BCE; leaving it unused on some
                    # ranks mismatches DDP's gradient all-reduce (find_unused_parameters=False)
                    # and crashes the reducer backward. A zero-weighted term keeps the channel
                    # in the autograd graph without changing the loss value.
                    total = total + 0.0 * gate.sum()
            if self.w_occ > 0:                                       # opacity entropy -> binary
                o = gaussians.opacities.clamp(1e-6, 1.0 - 1e-6)
                occ = -(o * torch.log(o) + (1.0 - o) * torch.log(1.0 - o)).mean()
                total = total + self.w_occ * occ
                logs["occ"] = occ.detach()
            if self.w_scale > 0:                                     # compact splats
                sc = gaussians.scales.abs().mean()
                total = total + self.w_scale * sc
                logs["scale"] = sc.detach()
            if self.w_ms3 > 0 and gaussians.ms3.numel() > 0:         # penalize speed
                m = gaussians.ms3.abs().mean()
                total = total + self.w_ms3 * m
                logs["ms3"] = m.detach()
            if self.w_omega > 0 and gaussians.omega.numel() > 0:     # penalize angular speed
                om = gaussians.omega.abs().mean()
                total = total + self.w_omega * om
                logs["omega"] = om.detach()
            if self.w_covt > 0:
                # sqrt(cov_t) = 0.5*duration (seconds), a scale-stable temporal-extent term.
                covt_s = gaussians.cov_t.clamp_min(1e-12).sqrt()
                if self.covt_prefer_long:
                    # 4DGT-style: penalize short lifespans (1/duration) so Gaussians persist
                    # across the window and the temporal marginal stays open at novel times
                    # (no empty renders). Bounded by the adapter's duration_max.
                    inv = 1.0 / (covt_s + 1e-3)
                    if self.covt_motion_thresh > 0 and gaussians.ms3.numel() > 0:
                        # Motion-gated (anti-ghosting): only near-static Gaussians (degree-0
                        # speed below the threshold, world units/s) are pushed to persist; they
                        # carry the cross-window coverage. Fast Gaussians keep photometrically
                        # chosen lifespans, since blanket long-lifespan pressure smears moving
                        # content across the window.
                        speed = gaussians.ms3[..., :3].norm(dim=-1)
                        slow = speed < self.covt_motion_thresh
                        if flow_ok is not None:
                            # Use the flow classification wherever the prior is valid; the
                            # predicted-speed gate fills only the invalid pixels (decode
                            # failure / no depth / behind the camera).
                            slow = torch.where(flow_ok, flow_slow, slow)
                        slow = slow.float()
                        if self.covt_scale_veto > 0:
                            # Scale veto: content whose motion the model fails to fit reads
                            # speed ~0 and would be pushed long-lived, worsening smearing.
                            # Such blobs tend to saturate the scale cap, so splats with max
                            # scale > veto (world units) are excluded from the persistence
                            # push, an independent signal from the predicted speed.
                            small = (gaussians.scales.max(dim=-1).values
                                     < self.covt_scale_veto).float()
                            slow = slow * small
                        covt_reg = (inv * slow).sum() / slow.sum().clamp_min(1.0)
                    else:
                        covt_reg = inv.mean()
                else:
                    # Default: penalize long extents so dynamic Gaussians stay prunable.
                    covt_reg = covt_s.mean()
                total = total + self.w_covt * covt_reg
                logs["covt"] = covt_reg.detach()

            # Mover sigma_t band prior: flow-classified movers are pushed into [lo, hi] s,
            # long enough to stay visible at novel in-between times and short enough to stay
            # sharp. Uses the pre-veto mover mask only; statics get no gradient here.
            if self.w_mover_band > 0 and flow_fast is not None:
                n_fast = flow_fast.float().sum()
                if bool(n_fast > 0):
                    sig = gaussians.cov_t.clamp_min(1e-12).sqrt()
                    # Log-space hinge, not linear: under the log-duration decode sigma_t
                    # spans several orders of magnitude and d sigma / d logit scales with
                    # sigma, so a linear hinge would pull a misclassified long-lived static
                    # orders of magnitude harder than a genuinely out-of-band mover. The log
                    # form makes the pull scale-invariant and bounds the damage of any
                    # residual misclassification.
                    hinge = ((sig / self.mover_band_hi).clamp_min(1.0).log()
                             + (self.mover_band_lo / sig).clamp_min(1.0).log())
                    mb = (hinge * flow_fast.float()).sum() / n_fast.clamp_min(1.0)
                    total = total + self.w_mover_band * mb
                    logs["mover_band"] = mb.detach()

            # Static higher-order ms3 decay: flow-classified statics get a degree-weighted L1
            # on the blocks above the velocity block (weights [0, 1, 2, ...]; the dt^1
            # velocity block is excluded because the streaming refresh already gates on it
            # and w_ms3 penalizes it uniformly). Ungated higher-order blocks would displace
            # statics when the streaming refresh advects them over long time gaps. Movers
            # are untouched.
            if self.w_ms3_static > 0 and flow_slow is not None and gaussians.ms3.numel() > 0:
                n_slow = flow_slow.float().sum()
                if bool(n_slow > 0):
                    deg = gaussians.ms3.shape[-1] // 3
                    degw = torch.arange(0, deg, device=gaussians.ms3.device,
                                        dtype=gaussians.ms3.dtype).repeat_interleave(3)
                    per_g = (gaussians.ms3.abs() * degw).mean(dim=-1)
                    m3s = (per_g * flow_slow.float()).sum() / n_slow.clamp_min(1.0)
                    total = total + self.w_ms3_static * m3s
                    logs["ms3_static"] = m3s.detach()

        logs["total"] = total.detach()
        return total, logs
