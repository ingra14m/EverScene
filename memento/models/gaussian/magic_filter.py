# Portions adapted from 4DGT (CC BY-NC 4.0).

"""4DGT-style ``magic_filter`` opacity-aware Gaussian density reduction (ported from the temporal
level-of-detail encoder of the released 4DGT code, recalc_method='patch_sorting').

Per frame, the per-pixel Gaussian field is tiled into ``patch x patch`` blocks; within each block
we keep only the ``magic_num`` MOST-OPAQUE pixels (top-k on the raw opacity logit, which is
monotone with sigmoid -> identical ranking). This is the opacity-aware alternative to the
``means[:, :, ::stride, ::stride]`` decimation in ``Gaussian4DPredictor`` — it preserves the
Gaussians that actually carry the scene and cuts the count by ~``patch^2 / magic_num``.

4DGT's ViT stem is patch-14, so it uses ``patch=14``. This aggregator is ``patch_size=16`` and the
gs head emits a per-pixel grid at the 16-grid resolution, so we tile with ``patch=16``
(512/16=32, 256/16=16, 128/16=8 — all exact). ``means``, ``raw`` and ``frame_ts`` are all reduced
by the SAME per-patch top-k indices so each surviving Gaussian keeps a consistent
(mean, params, time) tuple.
"""

import torch


def magic_filter(
    means: torch.Tensor,       # (B, T, H, W, 3)  world means (depth-unprojected)
    raw: torch.Tensor,         # (B, T, H, W, D)  raw per-pixel gs head output (D = adapter D4)
    frame_ts: torch.Tensor,    # (B, T)           per-frame timestamps (seconds)
    patch: int = 16,
    magic_num: int = 10,
    opacity_ch: int = 0,       # raw[..., 0] is the pre-sigmoid opacity logit (adapter.py)
    coverage: int = 0,         # >0: guarantee the top-1 pixel of every (coverage x coverage)
    # sub-cell a slot BEFORE opacity ranking fills the rest. Pure top-k clusters on confident
    # structure and leaves intra-patch gaps larger than gs_scale_max can fill (white holes /
    # blob artifacts on moving content); the sub-cell quota bounds the gap at ~coverage px and
    # gives every region a permanent gradient path.
    # 0 = pure top-k. Selection-only: warm-start safe, but EVAL MUST MATCH TRAINING.
    return_idx: bool = False,  # ALSO return the per-patch selection indices
    # (B, T, Nh, Nw, k), patch-local pixel ids (p//patch = row, p%patch = col within the
    # patch) — the per-Gaussian source-pixel provenance the flow gate needs. Opt-in so the
    # default 3-tuple return is unchanged for the other call sites (multiscale.py,
    # tests/models/test_coverage_floor_and_veto.py). Selection semantics are identical.
):
    """Reduce a per-pixel Gaussian field to the top-``magic_num`` opacity Gaussians per ``patch``
    block. Returns flattened ``(means_k[B,N,3], raw_k[B,N,D], ts_k[B,N])`` with
    ``N = T * (H//patch) * (W//patch) * min(magic_num, patch*patch)`` — plus the selection
    ``idx`` as a 4th element when ``return_idx``."""
    B, T, H, W, D = raw.shape
    if H % patch != 0 or W % patch != 0:
        raise ValueError(f"H={H}, W={W} must be divisible by patch={patch}")
    Nh, Nw, P = H // patch, W // patch, patch * patch
    k = min(magic_num, P)

    def to_patches(x: torch.Tensor) -> torch.Tensor:  # (B,T,H,W,C) -> (B,T,Nh,Nw,P,C)
        c = x.shape[-1]
        return (x.reshape(B, T, Nh, patch, Nw, patch, c)
                 .permute(0, 1, 2, 4, 3, 5, 6).reshape(B, T, Nh, Nw, P, c))

    raw_p = to_patches(raw)                                   # (B,T,Nh,Nw,P,D)
    means_p = to_patches(means)                               # (B,T,Nh,Nw,P,3)
    # Single index tensor per patch; gather BOTH fields by it so a surviving Gaussian's mean
    # and params stay paired (the 4DGT gather-everything-by-one-index invariant).
    opac = raw_p[..., opacity_ch]                             # (B,T,Nh,Nw,P)
    if coverage > 0:
        if patch % coverage != 0:
            raise ValueError(f"patch={patch} must be divisible by coverage={coverage}")
        nc = patch // coverage
        n_cells = nc * nc
        if k < n_cells:
            raise ValueError(f"magic_num={k} < coverage cells {n_cells} "
                             f"(patch {patch} / coverage {coverage})")
        dev = raw.device
        rr = torch.arange(patch, device=dev)
        flat = rr[:, None] * patch + rr[None, :]              # (patch, patch) flat pixel ids
        cell_map = (flat.reshape(nc, coverage, nc, coverage)
                        .permute(0, 2, 1, 3).reshape(n_cells, coverage * coverage))
        best = opac[..., cell_map].argmax(dim=-1)             # (B,T,Nh,Nw,n_cells)
        guaranteed = cell_map[torch.arange(n_cells, device=dev), best]
        rest = (opac.scatter(-1, guaranteed, float("-inf"))
                    .topk(k - n_cells, dim=-1).indices)       # (B,T,Nh,Nw,k-n_cells)
        idx = torch.cat([guaranteed, rest], dim=-1)           # (B,T,Nh,Nw,k)
    else:
        idx = opac.topk(k, dim=-1).indices                    # (B,T,Nh,Nw,k)

    def gather(xp: torch.Tensor) -> torch.Tensor:
        c = xp.shape[-1]
        return torch.gather(xp, -2, idx.unsqueeze(-1).expand(*idx.shape, c))

    means_k = gather(means_p).reshape(B, T * Nh * Nw * k, 3)
    raw_k = gather(raw_p).reshape(B, T * Nh * Nw * k, D)
    # All kept Gaussians from frame t share that frame's timestamp -> broadcast, no gather needed.
    ts_k = frame_ts[:, :, None].expand(B, T, Nh * Nw * k).reshape(B, T * Nh * Nw * k)
    if return_idx:
        return means_k.contiguous(), raw_k.contiguous(), ts_k.contiguous(), idx
    return means_k.contiguous(), raw_k.contiguous(), ts_k.contiguous()
