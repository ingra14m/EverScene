"""Causal/streaming correctness suite. Run before training or evaluating a causal or
streaming model:

    python tests/validate_causal_streaming.py              # correctness tests (GPU; most also run on CPU)

Covers:
  T1  bidirectional equivalence: aggregator forward with causal_ctx(n_anchor=S) must match the
      plain bidirectional forward EXACTLY (same weights, same single-SDPA computation).
  T2  mask reference: SelfAttention.forward_causal vs a dense frame-level-mask SDPA reference,
      exercising both the contiguous-prefix and the two-segment (anchor|window) path.
  T3  gradient reference: input + parameter grads through forward_causal (incl. the nested
      two-segment checkpoint, also wrapped in an OUTER checkpoint like the aggregator) match
      the dense-mask reference.
  T4  strict causality on a small aggregator: perturbing a late frame leaves all earlier
      frames' cached outputs bit-identical; perturbing an early frame changes later outputs.
  T5  renderer prefix_counts == manually truncated Gaussians (needs CUDA+gsplat; else skipped).
  T6  predictor magic path prefix property: running the predictor on only the first c frames
      reproduces exactly the first c*N_pf Gaussians of the full run (the causal-rendering
      assumption), and counts are an equal per-frame split.
  T7  searchsorted visible-frame semantics used by train_4d (coincident timestamp included).
  T8  streaming KV-cache encoder == batch causal aggregator forward (incl. eviction and
      keyframe skip-append).
  T9  GaussianSetManager merge semantics (append / DOA-drop / refresh / expiry / budget).

  T10 bounded scene memory vs an INDEPENDENT per-query reference (manual pooling,
      manual CENTERED-cosine selection with the duplicate ceiling and quantile budget,
      ring rebuilt from scratch per query): values + input/weight/GATE grads, uniform
      (novelty=0, B=2) and adaptive (novelty>0, B=1) writes, ring wrap included; unit
      checks isolate the ceiling and prove centering is load-bearing.
  T11 scene-mem warm-start bit-exactness: gate-zero == the base aggregator EXACTLY
      (d == 0.0) with memory engaged; and with NONZERO gates, n_anchor >= S still equals
      the bidirectional forward exactly (no eviction => empty memory => T1 still holds
      with the gates open).
  T12 streaming scene memory == batch causal (T8 extended), with a non-vacuity guard:
      the ring must be non-empty and gating it must change the output.
  T13 strict causality with memory live (T4 extended): a late-frame edit leaves earlier
      frames bit-identical.
  T14 bound + adaptivity mechanics: the ring never exceeds its cap; an all-identical
      stream writes NOTHING (the duplicate CEILING rejects — the suite's live check of
      that constant); selection is cache-dtype independent (bf16 vs fp32 cache).
  T15 scene-memory read path: identity K/V adapters are a bit-exact no-op, perturbed
      adapters are live and streaming == batch, a warm gate reads from step one and
      zeroing it restores the base exactly.

  RC  (--base_ckpt) T1+T8 oracles on the CHECKPOINT-LOADED full-size aggregator — the
      strongest form of the equivalence check (real weights, real activation magnitudes).

NOTE: a fresh Aggregator is finite out of the box because Aggregator.init_weights resets the
block LayerScales/bias_masks (otherwise random init produces NaN in BOTH attention paths and
the T1/T4/T8 oracles would compare NaN-vs-NaN). Bare SelfAttention modules
built directly by T2/T3 still need fill_mask_bias (LinearKMaskedBias inits its mask to NaN
until a checkpoint or init_weights_vit provides it).

T15 pins float32 matrix multiplication to full precision and restores the caller's setting.
TF32 can round a memory tensor even when multiplying by an identity adapter, invalidating
the bit-exact oracle. Training and inference keep their configured precision.
"""

import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from memento.models.aggregator import Aggregator  # noqa: E402
from memento.models.layers.attention import SelfAttention  # noqa: E402

PASS, FAIL = 0, 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  PASS  {name}")
    else:
        FAIL += 1
        print(f"  FAIL  {name}  {detail}")


def fill_mask_bias(model):
    for name, buf in model.named_buffers():
        if name.endswith("bias_mask"):
            buf.fill_(1.0)


def small_aggregator(device):
    torch.manual_seed(0)
    agg = Aggregator(patch_size=16, embed_dim=64, depth=4, num_heads=4,
                     num_register_tokens=16, register_attention_block_indices=[1],
                     cached_layer_indices=(1, 3), use_checkpoint=False)
    agg = agg.to(device).eval()
    # HARNESS self-check: a fresh Aggregator must be finite (Aggregator.init_weights resets
    # LayerScale gammas + bias_masks; without that, random init produces NaN in BOTH
    # attention paths and the equivalence oracles would compare NaN-vs-NaN).
    bad = [n for n, p in agg.named_parameters() if not torch.isfinite(p).all()]
    bad += [n for n, b in agg.named_buffers() if not torch.isfinite(b).all()]
    assert not bad, f"HARNESS: non-finite params/buffers in fresh Aggregator: {bad[:5]}"
    with torch.no_grad():
        probe, _ = agg(torch.rand(1, 2, 3, 64, 64, device=device))
    assert all(torch.isfinite(o).all() for o in probe if o is not None), \
        "HARNESS: fresh-Aggregator forward is non-finite — fix the test model before trusting any oracle"
    return agg


def dense_causal_reference(attn: SelfAttention, x, frame_len, n_anchor, window):
    """Reference: identical projections/norms, ONE dense-masked SDPA over the whole sequence."""
    B, N, C = x.shape
    S = N // frame_len
    qkv = attn.qkv(x).reshape(B, N, 3, attn.num_heads, C // attn.num_heads)
    q, k, v = torch.unbind(qkv, 2)
    q, k, v = [t.transpose(1, 2) for t in (q, k, v)]
    if attn.use_qk_norm:
        q, k = attn.q_norm(q), attn.k_norm(k)
    fmask = torch.zeros(S, S, dtype=torch.bool)
    for t in range(S):
        if t < n_anchor:
            fmask[t, :n_anchor] = True
        else:
            fmask[t, :n_anchor] = True
            fmask[t, max(n_anchor, t + 1 - window):t + 1] = True
    tok = fmask.repeat_interleave(frame_len, 0).repeat_interleave(frame_len, 1).to(x.device)
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=tok)
    out = out.transpose(1, 2).reshape(B, N, C)
    return attn.proj_drop(attn.proj(out))


def t1_bidir_equivalence(device):
    print("[T1] causal(n_anchor=S) == bidirectional aggregator forward")
    agg = small_aggregator(device)
    S = 6
    images = torch.rand(1, S, 3, 64, 64, device=device)
    with torch.no_grad():
        out_bi, pts_bi = agg(images)
        out_ca, pts_ca = agg(images, causal_ctx={"n_anchor": S, "window": S})
    check("patch_token_start equal", pts_bi == pts_ca)
    for i, (a, b) in enumerate(zip(out_bi, out_ca)):
        if a is None or b is None:
            check(f"layer {i} both None", a is None and b is None)
            continue
        d = (a - b).abs().max().item()
        check(f"layer {i} allclose (max|d|={d:.2e})", d < 2e-5)


def t2_t3_mask_and_grad_reference(device):
    print("[T2/T3] forward_causal vs dense-mask reference (values + grads, incl. two-segment)")
    torch.manual_seed(1)
    attn = SelfAttention(dim=32, num_heads=2, qkv_bias=True, proj_bias=True,
                         mask_k_bias=True, use_qk_norm=True).to(device)
    fill_mask_bias(attn)
    S, P = 10, 7
    for n_anchor, window, tag in [(2, 3, "two-segment"), (3, 10, "contiguous"), (10, 4, "all-anchor")]:
        x0 = torch.randn(2, S * P, 32, device=device)

        xa = x0.clone().requires_grad_(True)
        attn.zero_grad(set_to_none=True)
        ya = attn.forward_causal(xa, P, n_anchor, window)
        ya.square().mean().backward()
        ga_x = xa.grad.clone()
        ga_w = attn.qkv.weight.grad.clone()

        xb = x0.clone().requires_grad_(True)
        attn.zero_grad(set_to_none=True)
        yb = dense_causal_reference(attn, xb, P, n_anchor, window)
        yb.square().mean().backward()

        dv = (ya - yb).abs().max().item()
        dgx = (ga_x - xb.grad).abs().max().item()
        dgw = (ga_w - attn.qkv.weight.grad).abs().max().item()
        check(f"{tag}: values (max|d|={dv:.2e})", dv < 1e-5)
        check(f"{tag}: input grads (max|d|={dgx:.2e})", dgx < 1e-5)
        check(f"{tag}: qkv-weight grads (max|d|={dgw:.2e})", dgw < 1e-5)

    # Aggregator-style OUTER checkpoint around the causal call (nested two-segment ckpt inside).
    x0 = torch.randn(1, S * P, 32, device=device)
    xa = x0.clone().requires_grad_(True)
    attn.zero_grad(set_to_none=True)
    ya = torch.utils.checkpoint.checkpoint(
        lambda t: attn.forward_causal(t, P, 2, 3), xa, use_reentrant=False)
    ya.square().mean().backward()
    ga = xa.grad.clone()
    xb = x0.clone().requires_grad_(True)
    attn.zero_grad(set_to_none=True)
    dense_causal_reference(attn, xb, P, 2, 3).square().mean().backward()
    d = (ga - xb.grad).abs().max().item()
    check(f"outer-checkpoint nested grads (max|d|={d:.2e})", d < 1e-5)


def t4_strict_causality(device):
    print("[T4] strict causality on the small aggregator")
    agg = small_aggregator(device)
    S, n_anchor, window = 6, 2, 3
    torch.manual_seed(2)
    images = torch.rand(1, S, 3, 64, 64, device=device)
    ctx = {"n_anchor": n_anchor, "window": window}
    with torch.no_grad():
        base, _ = agg(images, causal_ctx=ctx)
        pert_late = images.clone()
        pert_late[:, -1] += 0.1 * torch.rand_like(pert_late[:, -1])
        out_late, _ = agg(pert_late, causal_ctx=ctx)
        pert_early = images.clone()
        pert_early[:, 0] += 0.1 * torch.rand_like(pert_early[:, 0])
        out_early, _ = agg(pert_early, causal_ctx=ctx)
    for i, (a, b) in enumerate(zip(base, out_late)):
        if a is None:
            continue
        d_past = (a[:, :S - 1] - b[:, :S - 1]).abs().max().item()
        d_last = (a[:, S - 1:] - b[:, S - 1:]).abs().max().item()
        check(f"layer {i}: past frames untouched by future edit (max|d|={d_past:.2e})", d_past == 0.0)
        check(f"layer {i}: edited last frame does change (|d|={d_last:.2e})", d_last > 1e-6)
    a, b = base[-1], out_early[-1]
    d = (a[:, -1] - b[:, -1]).abs().max().item()
    # Bar is "strictly nonzero", not a magnitude: if the mask severed early->late influence,
    # both forwards would be bitwise-identical computations (d == 0.0 exactly). The small test
    # model's LayerScale gamma=1e-5 attenuates the propagated residual to ~1e-7, so any
    # magnitude bar above float noise is wrong here; magnitude-level
    # propagation is already proven by T2/T3 grads + the real-ckpt oracles.
    check(f"early edit reaches the last frame (|d|={d:.2e})", d > 1e-12)


def t5_renderer_prefix(device):
    print("[T5] renderer prefix_counts == manual truncation")
    if device.type != "cuda":
        print("  SKIP  (needs CUDA + gsplat)")
        return
    try:
        from gsplat import rasterization  # noqa: F401
    except Exception as e:
        print(f"  SKIP  (gsplat unavailable: {e})")
        return
    from memento.models.gaussian.gaussians import Gaussians4D
    from memento.models.gaussian.renderer4d import GaussianRenderer4D
    torch.manual_seed(3)
    B, N, V = 1, 200, 3
    g = Gaussians4D(
        means=torch.randn(B, N, 3, device=device) * 0.5 + torch.tensor([0., 0., 3.], device=device),
        scales=torch.rand(B, N, 3, device=device) * 0.02 + 0.005,
        rotations=F.normalize(torch.randn(B, N, 4, device=device), dim=-1),
        opacities=torch.rand(B, N, device=device) * 0.8 + 0.1,
        colors=torch.rand(B, N, 3, device=device),
        t=torch.rand(B, N, device=device),
        cov_t=torch.full((B, N), 4.0, device=device),
        ms3=torch.randn(B, N, 3, device=device) * 0.01,
        omega=torch.zeros(B, N, 0, device=device),
    )
    c2w = torch.eye(4, device=device).view(1, 1, 4, 4).repeat(B, V, 1, 1)
    intr = torch.tensor([[1.2, 0, 0.5], [0, 1.2, 0.5], [0, 0, 1.0]], device=device).view(1, 1, 3, 3).repeat(B, V, 1, 1)
    ts = torch.full((B, V), 0.5, device=device)
    renderer = GaussianRenderer4D(use_checkpoint=False).to(device)
    prefix = torch.tensor([[60, 130, 200]], device=device)
    out_p = renderer(g, c2w, intr, ts, (64, 64), prefix_counts=prefix)
    for j, n in enumerate([60, 130, 200]):
        g_trunc = Gaussians4D(**{f: getattr(g, f)[:, :n] for f in
                                 ("means", "scales", "rotations", "opacities", "colors", "t", "cov_t", "ms3", "omega")})
        out_t = renderer(g_trunc, c2w[:, j:j + 1], intr[:, j:j + 1], ts[:, j:j + 1], (64, 64))
        d = (out_p["color"][:, j] - out_t["color"][:, 0]).abs().max().item()
        check(f"view {j} prefix {n} (max|d|={d:.2e})", d < 1e-5)


def t6_predictor_prefix_property(device):
    print("[T6] predictor magic path: prefix of full run == run on first c frames")
    from memento.models.gaussian.predictor import Gaussian4DPredictor
    torch.manual_seed(4)
    B, S, H, W = 1, 6, 32, 32
    ms3_deg, omega_deg = 2, 1
    d4 = 13 + 3 * ms3_deg + 3 * omega_deg
    pred = Gaussian4DPredictor(gaussian_stride=1, magic_num=3, magic_patch=16,
                               ms3_deg=ms3_deg, omega_deg=omega_deg).to(device)
    predictions = {
        "depth": torch.rand(B, S, H, W, 1, device=device) + 0.5,
        "gaussian_params": torch.randn(B, S, H, W, d4, device=device),
    }
    c2w = torch.eye(4, device=device).view(1, 1, 4, 4).repeat(B, S, 1, 1)
    c2w[:, :, 0, 3] = torch.linspace(0, 1, S, device=device)
    intr = torch.tensor([[40., 0, 16.], [0, 40., 16.], [0, 0, 1.]], device=device).view(1, 1, 3, 3).repeat(B, S, 1, 1)
    ts = torch.linspace(0, 1, S, device=device).view(1, S).repeat(B, 1)
    full = pred(predictions, c2w, intr, ts, (H, W), depth_scale=1.0)
    n_total = full.means.shape[1]
    check(f"count divisible by frames ({n_total}/{S})", n_total % S == 0)
    g_pf = n_total // S
    check(f"per-frame count = (H/16)*(W/16)*magic ({g_pf})", g_pf == (H // 16) * (W // 16) * 3)
    c = 4
    part = pred({k: v[:, :c] for k, v in predictions.items()},
                c2w[:, :c], intr[:, :c], ts[:, :c], (H, W), depth_scale=1.0)
    for f in ("means", "scales", "rotations", "opacities", "colors", "t", "cov_t", "ms3", "omega"):
        a = getattr(full, f)[:, :c * g_pf]
        b = getattr(part, f)
        d = (a - b).abs().max().item() if a.numel() else 0.0
        check(f"prefix property: {f} (max|d|={d:.2e})", d < 1e-6)


def t7_searchsorted_semantics(device):
    print("[T7] visible-frame counting (train_4d prefix logic)")
    ts_in = torch.tensor([[0.0, 1.0, 2.0, 3.0]], device=device)
    tgt = torch.tensor([[0.5, 1.0, 2.9, 3.0, 4.0]], device=device)
    vis = torch.searchsorted(ts_in.contiguous(), tgt.contiguous(), right=True)
    expect = torch.tensor([[1, 2, 3, 4, 4]], device=device)
    check(f"counts {vis.tolist()} == {expect.tolist()}", bool((vis == expect).all()))
    n_anchor = 2
    clamped = vis.clamp(min=n_anchor, max=4)
    check("anchor floor applied", bool((clamped >= n_anchor).all()))


def t8_streaming_equivalence(device):
    print("[T8] streaming KV-cache encoder == batch causal aggregator forward (streaming oracle)")
    from memento.models.streaming import StreamingEncoder
    agg = small_aggregator(device)
    S = 6
    torch.manual_seed(5)
    images = torch.rand(1, S, 3, 64, 64, device=device)
    for n_anchor, window, tag in [(2, 3, "two-segment mask"), (2, 2, "eviction"), (2, 6, "full prefix")]:
        with torch.no_grad():
            batch_out, _ = agg(images, causal_ctx={"n_anchor": n_anchor, "window": window})
            enc = StreamingEncoder(agg, window=window, keyframe_interval=1, cache_dtype=None)
            st_out, _ = enc.init_anchor(images[:, :n_anchor])
            st = [([o] if o is not None else None) for o in st_out]
            for i in range(n_anchor, S):
                so, _, is_kf = enc.step(images[:, i:i + 1])
                assert is_kf
                for li, o in enumerate(so):
                    if o is not None:
                        st[li].append(o)
        for li, b in enumerate(batch_out):
            if b is None:
                check(f"{tag}: layer {li} both None", st[li] is None)
                continue
            d = (b - torch.cat(st[li], dim=1)).abs().max().item()
            check(f"{tag}: layer {li} (max|d|={d:.2e})", d < 2e-5)
    # keyframe_interval > 1 must run and yield the announced keyframe pattern.
    enc = StreamingEncoder(agg, window=3, keyframe_interval=2, cache_dtype=None)
    with torch.no_grad():
        enc.init_anchor(images[:, :2])
        kfs = [enc.step(images[:, i:i + 1])[2] for i in range(2, S)]
    check(f"keyframe pattern {kfs} == [T,F,T,F]", kfs == [True, False, True, False])


def t9_gaussian_set_manager(device):
    print("[T9] GaussianSetManager merge semantics (append / DOA-drop / refresh / expiry / budget)")
    from memento.models.gaussian.gaussians import Gaussians4D
    from memento.models.streaming import GaussianSetManager, advect_means
    torch.manual_seed(6)

    def mk(n, t, opac=0.9, cov_t=0.25, vx=0.0):
        ms3 = torch.zeros(1, n, 3, device=device)
        ms3[..., 0] = vx
        return Gaussians4D(
            means=torch.randn(1, n, 3, device=device) * 0.2 + torch.tensor([0., 0., 2.], device=device),
            scales=torch.full((1, n, 3), 0.01, device=device),
            rotations=torch.tensor([0., 0., 0., 1.], device=device).repeat(1, n, 1),
            opacities=torch.full((1, n), opac, device=device),
            colors=torch.rand(1, n, 3, device=device),
            t=torch.full((1, n), float(t), device=device),
            cov_t=torch.full((1, n), float(cov_t), device=device),
            ms3=ms3, omega=torch.zeros(1, n, 0, device=device))

    mgr = GaussianSetManager(max_live=100, archive=True)
    mgr.append(mk(10, t=0.0))
    check("append", mgr.num_live == 10)
    doa = mk(10, t=0.0)
    doa.opacities[:, 5:] = 1e-6                      # dead-on-arrival (spawn-gated)
    stats = mgr.integrate(doa, t_now=0.1)
    check(f"DOA dropped ({stats.n_spawned} spawned, {stats.n_dropped_doa} dropped)",
          stats.n_spawned == 5 and stats.n_dropped_doa == 5 and mgr.num_live == 15)

    # refresh: static gaussians confirmed by a zero-error frame get re-anchored to t_now.
    K = torch.tensor([[64., 0., 32.], [0., 64., 32.], [0., 0., 1.]], device=device)
    w2c = torch.eye(4, device=device)
    err = torch.zeros(64, 64, device=device)
    stats = mgr.integrate(mk(0, t=1.0), t_now=1.0, w2c=w2c, K_px=K, err_map=err, hw=(64, 64))
    check(f"refresh re-anchors statics ({stats.n_refreshed})", stats.n_refreshed == mgr.num_live)
    check("refreshed t == t_now", bool((mgr.g['t'] == 1.0).all()))

    # expiry: old + unrefreshed (cov_t=0.25 -> sigma 0.5 -> expires past ~1.2s) -> archived.
    mgr2 = GaussianSetManager(max_live=100, archive=True)
    mgr2.append(mk(8, t=0.0))
    stats = mgr2.integrate(mk(4, t=5.0), t_now=5.0)
    check(f"expiry archives ({stats.n_expired} expired, live {mgr2.num_live}, arch {mgr2.num_archived})",
          stats.n_expired == 8 and mgr2.num_live == 4 and mgr2.num_archived == 8)

    # budget: strongest by opacity x temporal aliveness survive.
    mgr3 = GaussianSetManager(max_live=6, archive=False)
    mgr3.append(mk(5, t=0.0, opac=0.9, cov_t=100.0))
    weak = mk(5, t=0.0, opac=0.2, cov_t=100.0)
    stats = mgr3.integrate(weak, t_now=0.0)
    check(f"budget keeps strongest (live {mgr3.num_live})",
          mgr3.num_live == 6 and int((mgr3.g["opacities"] > 0.5).sum()) == 5)

    # advect matches the renderer's polynomial: dt=2, vx=0.5 -> +1.0 in x.
    g = mk(3, t=0.0, vx=0.5)
    moved = advect_means(g.means[0], g.ms3[0], torch.full((3,), 2.0, device=device))
    d = (moved[:, 0] - (g.means[0][:, 0] + 1.0)).abs().max().item()
    check(f"advect polynomial (max|d|={d:.2e})", d < 1e-6)


def small_scene_mem_aggregator(device, tokens=8, grid=2, novelty=0.2,
                               gate_init=0.0, adapter=False):
    """The small_aggregator weights + scene memory. Weights are copied from an
    identically-seeded base aggregator so T11/T15 can compare bit-exactly; the fresh
    scene-memory params (gate at gate_init; identity adapters when enabled) stay at init."""
    base = small_aggregator(device)
    torch.manual_seed(0)
    agg = Aggregator(patch_size=16, embed_dim=64, depth=4, num_heads=4,
                     num_register_tokens=16, register_attention_block_indices=[1],
                     cached_layer_indices=(1, 3), use_checkpoint=False,
                     scene_mem_tokens=tokens, scene_mem_grid=grid,
                     scene_mem_novelty=novelty, scene_mem_gate_init=gate_init,
                     scene_mem_adapter=adapter)
    missing, unexpected = agg.load_state_dict(base.state_dict(), strict=False)
    expect = {"scene_mem_gate"} | ({"scene_mem_adapt_k", "scene_mem_adapt_v"}
                                   if adapter else set())
    assert set(missing) == expect and not unexpected, (missing, unexpected)
    return base, agg.to(device).eval()


def _manual_pool(t, f, frame_len, pts, grid_hw, grid, num_heads):
    """Independent cell-mean pooling of one frame's patch tokens (loops, no pool2d)."""
    B = t.shape[0]
    hp, wp = grid_hw
    pt = t[:, :, f * frame_len + pts:(f + 1) * frame_len]
    pt = pt.reshape(B, num_heads, hp, wp, -1)
    ch, cw = hp // grid, wp // grid
    cells = [pt[:, :, i * ch:(i + 1) * ch, j * cw:(j + 1) * cw].mean(dim=(2, 3))
             for i in range(grid) for j in range(grid)]
    return torch.stack(cells, dim=2)                           # (B, H, grid^2, hd)


def _manual_keep(pool_k, ref_k, novelty):
    """Independent novelty mask: manual centering, python sort, duplicate ceiling.
    Same fp32 precision as the fast path (independence lives in the ALGORITHM — loops
    and python sorting — so near-tie orderings cannot diverge on precision alone)."""
    from memento.models.layers.scene_memory import SCENE_MEM_DEDUP_CEIL
    B, H, G2, hd = pool_k.shape
    if novelty <= 0:
        return torch.ones(B, G2, dtype=torch.bool, device=pool_k.device)
    keep = torch.zeros(B, G2, dtype=torch.bool, device=pool_k.device)
    k_budget = int(round((1.0 - novelty) * G2))
    for b in range(B):
        c = pool_k[b].permute(1, 0, 2).reshape(G2, H * hd).float()
        r = ref_k[b].permute(1, 0, 2).reshape(-1, H * hd).float()
        mu = r.mean(dim=0)
        cn = c - mu
        rn = r - mu
        cn = cn / cn.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        rn = rn / rn.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        sims = (cn @ rn.T).max(dim=-1).values
        survivors = [i for i in range(G2) if float(sims[i]) <= SCENE_MEM_DEDUP_CEIL]
        survivors.sort(key=lambda i: (float(sims[i]), i))
        for i in survivors[:k_budget]:
            keep[b, i] = True
    return keep


def scene_mem_reference(attn, x, frame_len, n_anchor, window, pts, grid_hw, grid,
                        tokens, novelty, gate):
    """Independent scene-memory reference: identical projections/norms, but each query's
    ring is rebuilt FROM SCRATCH (manual pooling + manual selection, no shared stream,
    no cumulative counts) and the main mask is dense-masked SDPA."""
    B, N, C = x.shape
    S = N // frame_len
    H = attn.num_heads
    qkv = attn.qkv(x).reshape(B, N, 3, H, C // H)
    q, k, v = torch.unbind(qkv, 2)
    q, k, v = [t.transpose(1, 2) for t in (q, k, v)]
    if attn.use_qk_norm:
        q, k = attn.q_norm(q), attn.k_norm(k)
    anchor_ref = torch.cat(
        [_manual_pool(k, f, frame_len, pts, grid_hw, grid, H) for f in range(n_anchor)],
        dim=2)
    P = frame_len
    outs = [F.scaled_dot_product_attention(
        q[:, :, :n_anchor * P], k[:, :, :n_anchor * P], v[:, :, :n_anchor * P])]
    for t in range(n_anchor, S):
        qt = q[:, :, t * P:(t + 1) * P]
        w0 = max(n_anchor, t + 1 - window)
        ks = torch.cat([k[:, :, :n_anchor * P], k[:, :, w0 * P:(t + 1) * P]], dim=2)
        vs = torch.cat([v[:, :, :n_anchor * P], v[:, :, w0 * P:(t + 1) * P]], dim=2)
        out = F.scaled_dot_product_attention(qt, ks, vs)
        # ring rebuilt from scratch for THIS query
        mem_k, mem_v, prev = [], [], None
        for f in range(n_anchor, t + 1 - window):
            pk = _manual_pool(k, f, P, pts, grid_hw, grid, H)
            pv = _manual_pool(v, f, P, pts, grid_hw, grid, H)
            ref = anchor_ref if prev is None else torch.cat([anchor_ref, prev], dim=2)
            keep = _manual_keep(pk, ref, novelty)
            if novelty > 0:
                mem_k.append(pk[:, :, keep[0]])
                mem_v.append(pv[:, :, keep[0]])
            else:
                mem_k.append(pk)
                mem_v.append(pv)
            prev = pk
        if mem_k:
            rk = torch.cat(mem_k, dim=2)[:, :, -tokens:]
            rv = torch.cat(mem_v, dim=2)[:, :, -tokens:]
            if rk.shape[2] > 0:
                mo = F.scaled_dot_product_attention(qt, rk, rv)
                out = out + torch.tanh(gate).to(out.dtype)[None, :, None, None] * mo
        outs.append(out)
    y = torch.cat(outs, dim=2).transpose(1, 2).reshape(B, N, C)
    return attn.proj_drop(attn.proj(y))


def t10_scene_mem_reference(device):
    print("[T10] scene memory vs independent reference (values + grads, wrap + adaptive)")
    from memento.models.layers.scene_memory import novelty_keep_mask
    # unit checks on the novelty gate itself:
    # (a) ceiling ISOLATED: novelty=0.1 -> k_budget=round(0.9*4)=4 = a keep-all budget,
    #     so ONLY the duplicate ceiling can drop the planted duplicate-of-a-reference
    #     (a tighter budget would let the check pass even with a DEAD ceiling).
    torch.manual_seed(101)
    rk = torch.randn(1, 2, 5, 16, device=device)
    pk = torch.randn(1, 2, 4, 16, device=device)
    pk[:, :, 0] = rk[:, :, 2]                     # candidate 0 duplicates a reference
    m = novelty_keep_mask(pk, rk, novelty=0.1)
    check("novelty gate: ceiling (isolated) drops the planted duplicate",
          bool(~m[0, 0]) and int(m.sum()) == 3)
    # (b) centering REQUIRED: references share a large common component, so RAW cosine
    #     reads the novel candidate at ~0.99 (> ceiling) — a raw-cosine gate would drop
    #     it. Centering must keep it while still dropping the true duplicate.
    torch.manual_seed(102)
    base = torch.randn(1, 2, 1, 16, device=device) * 10.0
    offs = torch.randn(1, 2, 6, 16, device=device)
    rk2 = base + offs[:, :, :5]
    pk2 = torch.cat([base + offs[:, :, 5:6],      # novel offset (raw-cos ~0.99 to refs)
                     base + offs[:, :, :1]], dim=2)   # exact duplicate of ref 0
    m2 = novelty_keep_mask(pk2, rk2, novelty=0.1)     # keep-all budget (k=round(0.9*2)=2)
    check("novelty gate: centering keeps the raw-similar-but-novel, drops the true dup",
          bool(m2[0, 0]) and bool(~m2[0, 1]))
    torch.manual_seed(10)
    pts, grid_hw, grid = 1, (4, 4), 2
    P = pts + grid_hw[0] * grid_hw[1]
    S, n_anchor, window, tokens = 10, 2, 3, 6      # E=5 evictions; ring cap 6 forces wrap
    # the quantile budget makes mem_wf ≈ (1 - novelty) BY CONSTRUCTION (minus duplicate
    # drops) — asserted below; the adaptive branch must still actually SELECT
    # (write_frac strictly inside (0,1)).
    for novelty, B, tag in [(0.0, 2, "uniform B=2"), (0.5, 1, "adaptive B=1")]:
        attn = SelfAttention(dim=32, num_heads=2, qkv_bias=True, proj_bias=True,
                             mask_k_bias=True, use_qk_norm=True).to(device)
        fill_mask_bias(attn)
        scene_mem = {"tokens": tokens, "grid": grid, "novelty": novelty,
                     "pts": pts, "grid_hw": grid_hw}
        x0 = torch.randn(B, S * P, 32, device=device)
        g0 = (torch.randn(2, device=device) * 0.5)

        xa = x0.clone().requires_grad_(True)
        ga = g0.clone().requires_grad_(True)
        attn.zero_grad(set_to_none=True)
        ya = attn.forward_causal(xa, P, n_anchor, window, scene_mem=scene_mem, mem_gate=ga)
        ya.square().mean().backward()
        ga_x, ga_g = xa.grad.clone(), ga.grad.clone()
        ga_w = attn.qkv.weight.grad.clone()
        wf = attn._scene_mem_write_frac
        if novelty > 0:
            check(f"{tag}: selection fires AND passes (write_frac={wf:.2f})",
                  0.0 < wf < 1.0)
            check(f"{tag}: quantile budget honored (wf={wf:.2f} <= 1-novelty={1-novelty:.2f})",
                  wf <= (1.0 - novelty) + 1e-6)

        xb = x0.clone().requires_grad_(True)
        gb = g0.clone().requires_grad_(True)
        attn.zero_grad(set_to_none=True)
        yb = scene_mem_reference(attn, xb, P, n_anchor, window, pts, grid_hw, grid,
                                 tokens, novelty, gb)
        yb.square().mean().backward()

        dv = (ya - yb).abs().max().item()
        dgx = (ga_x - xb.grad).abs().max().item()
        dgw = (ga_w - attn.qkv.weight.grad).abs().max().item()
        dgg = (ga_g - gb.grad).abs().max().item()
        check(f"{tag}: values (max|d|={dv:.2e})", dv < 1e-5)
        check(f"{tag}: input grads (max|d|={dgx:.2e})", dgx < 1e-5)
        check(f"{tag}: qkv-weight grads (max|d|={dgw:.2e})", dgw < 1e-5)
        check(f"{tag}: GATE grads (max|d|={dgg:.2e}, |g'|={gb.grad.abs().max():.2e})",
              dgg < 1e-5 and gb.grad.abs().max().item() > 1e-8)


def t11_scene_mem_warmstart_exact(device):
    print("[T11] scene-mem gate-zero == base aggregator BIT-EXACTLY; T1 holds with gates open")
    base, agg = small_scene_mem_aggregator(device, tokens=8, grid=2, novelty=0.2)
    S = 6
    torch.manual_seed(11)
    images = torch.rand(1, S, 3, 64, 64, device=device)
    ctx = {"n_anchor": 2, "window": 2}              # E=2 evictions: memory engages
    with torch.no_grad():
        out_base, _ = base(images, causal_ctx=ctx)
        out_mem, _ = agg(images, causal_ctx=ctx)
    for i, (a, b) in enumerate(zip(out_base, out_mem)):
        if a is None:
            check(f"layer {i} both None", b is None)
            continue
        d = (a - b).abs().max().item()
        check(f"gate-zero layer {i} BIT-exact (max|d|={d:.2e})", d == 0.0)
    # with NONZERO gates, n_anchor >= S has no evictions -> empty memory -> still == bidir
    torch.manual_seed(12)
    agg.scene_mem_gate.data.uniform_(-0.6, 0.6)
    with torch.no_grad():
        out_bi, _ = agg(images)
        out_eq, _ = agg(images, causal_ctx={"n_anchor": S, "window": S})
    for i, (a, b) in enumerate(zip(out_bi, out_eq)):
        if a is None:
            continue
        d = (a - b).abs().max().item()
        check(f"open-gate T1 layer {i} (max|d|={d:.2e})", d < 2e-5)


def t12_scene_mem_streaming_equivalence(device):
    print("[T12] streaming scene memory == batch causal (memory LIVE, non-vacuous)")
    from memento.models.streaming import StreamingEncoder
    S, n_anchor, window = 8, 2, 2                   # E=4 evictions
    torch.manual_seed(13)
    images = torch.rand(1, S, 3, 64, 64, device=device)
    for novelty, tag in [(0.0, "uniform"), (0.5, "adaptive")]:
        _, agg = small_scene_mem_aggregator(device, tokens=8, grid=2, novelty=novelty)
        ctx = {"n_anchor": n_anchor, "window": window}
        with torch.no_grad():
            out_gate0, _ = agg(images, causal_ctx=ctx)
            torch.manual_seed(14)
            agg.scene_mem_gate.data.uniform_(-0.6, 0.6)
            out_batch, _ = agg(images, causal_ctx=ctx)
        # non-vacuity: opening the gates must CHANGE the output (the read path is live),
        # and the adaptive threshold must both fire and pass on real pooled features
        live = max((a - b).abs().max().item()
                   for a, b in zip(out_gate0, out_batch) if a is not None)
        check(f"{tag}: memory read is live (gate flip moves output by {live:.2e})",
              live > 1e-7)
        if novelty > 0:
            wf = agg.scene_mem_write_frac()
            check(f"{tag}: selection fires AND passes (write_frac={wf:.2f})",
                  wf is not None and 0.0 < wf < 1.0)
        with torch.no_grad():
            enc = StreamingEncoder(agg, window=window, keyframe_interval=1, cache_dtype=None)
            st_out, _ = enc.init_anchor(images[:, :n_anchor])
            st = [([o] if o is not None else None) for o in st_out]
            for i in range(n_anchor, S):
                so, _, _ = enc.step(images[:, i:i + 1])
                for li, o in enumerate(so):
                    if o is not None:
                        st[li].append(o)
        n_mem = [int(enc.cache.mem_k[i].shape[2]) for i in range(agg.depth)
                 if enc.cache.mem_k[i] is not None]
        check(f"{tag}: ring non-empty in global blocks ({n_mem})",
              len(n_mem) > 0 and all(n > 0 for n in n_mem))
        for li, b in enumerate(out_batch):
            if b is None:
                check(f"{tag}: layer {li} both None", st[li] is None)
                continue
            d = (b - torch.cat(st[li], dim=1)).abs().max().item()
            check(f"{tag}: layer {li} (max|d|={d:.2e})", d < 2e-5)


def t13_scene_mem_causality(device):
    print("[T13] strict causality with memory live")
    _, agg = small_scene_mem_aggregator(device, tokens=8, grid=2, novelty=0.2)
    torch.manual_seed(15)
    agg.scene_mem_gate.data.uniform_(-0.6, 0.6)
    S = 8
    images = torch.rand(1, S, 3, 64, 64, device=device)
    ctx = {"n_anchor": 2, "window": 2}
    with torch.no_grad():
        base_out, _ = agg(images, causal_ctx=ctx)
        pert = images.clone()
        pert[:, -1] += 0.1 * torch.rand_like(pert[:, -1])
        out_late, _ = agg(pert, causal_ctx=ctx)
        pert_e = images.clone()
        pert_e[:, 0] += 0.1 * torch.rand_like(pert_e[:, 0])
        out_early, _ = agg(pert_e, causal_ctx=ctx)
    for i, (a, b) in enumerate(zip(base_out, out_late)):
        if a is None:
            continue
        d_past = (a[:, :S - 1] - b[:, :S - 1]).abs().max().item()
        check(f"layer {i}: past untouched by future edit (max|d|={d_past:.2e})", d_past == 0.0)
    d = (base_out[-1][:, -1] - out_early[-1][:, -1]).abs().max().item()
    check(f"early edit reaches the last frame (|d|={d:.2e})", d > 1e-12)


def t14_scene_mem_bound_and_adaptivity(device):
    print("[T14] ring bound + content-driven writes")
    from memento.models.streaming import StreamingEncoder
    S, window, cap = 16, 2, 8
    torch.manual_seed(16)
    # (a) uniform writes: 12 evictions x 4 tokens = 48 candidates -> ring held at cap
    _, agg = small_scene_mem_aggregator(device, tokens=cap, grid=2, novelty=0.0)
    images = torch.rand(1, S, 3, 64, 64, device=device)
    with torch.no_grad():
        enc = StreamingEncoder(agg, window=window, keyframe_interval=1, cache_dtype=None)
        enc.init_anchor(images[:, :2])
        for i in range(2, S):
            enc.step(images[:, i:i + 1])
    sizes = [int(enc.cache.mem_k[i].shape[2]) for i in range(agg.depth)
             if enc.cache.mem_k[i] is not None]
    check(f"uniform: ring == cap on every writing block ({sizes})",
          len(sizes) > 0 and all(n == cap for n in sizes))
    # (b) adaptive: an all-identical stream is all-redundant -> the gate writes NOTHING
    _, agg = small_scene_mem_aggregator(device, tokens=cap, grid=2, novelty=0.3)
    same = images[:, :1].expand(-1, S, -1, -1, -1).contiguous()
    with torch.no_grad():
        enc = StreamingEncoder(agg, window=window, keyframe_interval=1, cache_dtype=None)
        enc.init_anchor(same[:, :2])
        for i in range(2, S):
            enc.step(same[:, i:i + 1])
    n_written = sum(int(enc.cache.mem_k[i].shape[2]) for i in range(agg.depth)
                    if enc.cache.mem_k[i] is not None)
    check(f"adaptive: identical stream writes nothing ({n_written} tokens)", n_written == 0)
    # (c) selection is CACHE-DTYPE INDEPENDENT (the production bf16 regime): the same
    # fp32 inputs through a bf16 cache must select the IDENTICAL ring membership —
    # pooling/selection run on pre-cast summaries; only storage casts (pooling the
    # stored bf16 entries would put 1/256 quantisation under a ~0.008-wide signal and
    # silently diverge from the batch path).
    from memento.models.streaming import StreamingCache
    P14 = 1 + 16
    sm14 = {"tokens": cap, "grid": 2, "novelty": 0.5, "pts": 1}

    def drive(dtype):
        c = StreamingCache(1, window=2, cache_dtype=dtype, scene_mem=dict(sm14))
        c.set_scene_mem_grid_hw((4, 4))
        g = torch.Generator().manual_seed(17)
        ka = torch.randn(1, 2, 2 * P14, 8, generator=g)
        va = torch.randn(1, 2, 2 * P14, 8, generator=g)
        c.set_anchor(0, ka.to(device), va.to(device), n_anchor=2, scene_mem_ref=True)
        for _ in range(8):
            k1 = torch.randn(1, 2, P14, 8, generator=g).to(device)
            v1 = torch.randn(1, 2, P14, 8, generator=g).to(device)
            c.append(0, k1, v1, scene_mem_write=True)
        return c

    c32, c16 = drive(None), drive(torch.bfloat16)
    same = (c32.mem_k[0] is not None and c16.mem_k[0] is not None
            and c32.mem_k[0].shape == c16.mem_k[0].shape
            and torch.equal(c32.mem_k[0].to(torch.bfloat16), c16.mem_k[0])
            and torch.equal(c32.mem_v[0].to(torch.bfloat16), c16.mem_v[0]))
    check("cache-dtype-independent selection (fp32 vs bf16 cache: same membership+bytes)",
          same)


def t15_scene_mem_read_upgrades(device):
    # An identity GEMM under TF32 may round the input mantissa. The exact no-op
    # oracle assumes IEEE fp32; keep the assertion and isolate that assumption.
    precision = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("highest")
        _t15_scene_mem_read_upgrades(device)
    finally:
        torch.set_float32_matmul_precision(precision)


def _t15_scene_mem_read_upgrades(device):
    print("[T15] scene-memory read path: warm gate + identity K/V adapters")
    from memento.models.streaming import StreamingEncoder
    S, n_anchor, window = 8, 2, 2
    ctx = {"n_anchor": n_anchor, "window": window}
    torch.manual_seed(19)
    images = torch.rand(1, S, 3, 64, 64, device=device)
    # (a) identity adapters are a BIT-EXACT no-op on an open gate
    _, agg_plain = small_scene_mem_aggregator(device, tokens=8, grid=2, novelty=0.5)
    torch.manual_seed(20)
    agg_plain.scene_mem_gate.data.uniform_(-0.6, 0.6)
    _, agg_ad = small_scene_mem_aggregator(device, tokens=8, grid=2, novelty=0.5,
                                           adapter=True)
    agg_ad.scene_mem_gate.data.copy_(agg_plain.scene_mem_gate.data)
    with torch.no_grad():
        out_plain, _ = agg_plain(images, causal_ctx=ctx)
        out_ident, _ = agg_ad(images, causal_ctx=ctx)
    for i, (a, b) in enumerate(zip(out_plain, out_ident)):
        if a is None:
            continue
        d = (a - b).abs().max().item()
        check(f"identity adapters BIT-exact no-op, layer {i} (max|d|={d:.2e})", d == 0.0)
    # (b) a perturbed adapter changes the output (the path is live, not decorative)
    torch.manual_seed(21)
    agg_ad.scene_mem_adapt_k.data += 0.05 * torch.randn_like(agg_ad.scene_mem_adapt_k)
    agg_ad.scene_mem_adapt_v.data += 0.05 * torch.randn_like(agg_ad.scene_mem_adapt_v)
    with torch.no_grad():
        out_pert, _ = agg_ad(images, causal_ctx=ctx)
    live = max((a - b).abs().max().item()
               for a, b in zip(out_plain, out_pert) if a is not None)
    check(f"perturbed adapters move the output (|d|={live:.2e})", live > 0.0)
    # (c) streaming == batch with PERTURBED adapters + open gates
    with torch.no_grad():
        enc = StreamingEncoder(agg_ad, window=window, keyframe_interval=1,
                               cache_dtype=None)
        st_out, _ = enc.init_anchor(images[:, :n_anchor])
        st = [([o] if o is not None else None) for o in st_out]
        for i in range(n_anchor, S):
            so, _, _ = enc.step(images[:, i:i + 1])
            for li, o in enumerate(so):
                if o is not None:
                    st[li].append(o)
    for li, b in enumerate(out_pert):
        if b is None:
            continue
        d = (b - torch.cat(st[li], dim=1)).abs().max().item()
        check(f"adapter streaming == batch, layer {li} (max|d|={d:.2e})", d < 2e-5)
    # (d) WARM gate: init 0.05 differs from base (the read is alive from step one) but
    # zeroing the gate param restores the base BIT-exactly (the zero-gate
    # guarantee survives the warm init + adapters)
    base, agg_w = small_scene_mem_aggregator(device, tokens=8, grid=2, novelty=0.5,
                                             gate_init=0.05, adapter=True)
    with torch.no_grad():
        out_base, _ = base(images, causal_ctx=ctx)
        out_warm, _ = agg_w(images, causal_ctx=ctx)
    warm = max((a - b).abs().max().item()
               for a, b in zip(out_base, out_warm) if a is not None)
    check(f"warm gate reads from step one (|d|={warm:.2e})", warm > 0.0)
    agg_w.scene_mem_gate.data.zero_()
    with torch.no_grad():
        out_abl, _ = agg_w(images, causal_ctx=ctx)
    for i, (a, b) in enumerate(zip(out_base, out_abl)):
        if a is None:
            continue
        d = (a - b).abs().max().item()
        check(f"ablate stays BIT-exact under warm init + adapters, layer {i} "
              f"(max|d|={d:.2e})", d == 0.0)


def _stream_block_outputs(blk, x, frame_len, n_anchor, window):
    """Manually drive ONE block's forward_streaming over identical input tokens — the cache
    assembly (fixed anchor + window trim + serve-then-append) replicated at single-block scope."""
    S = x.shape[1] // frame_len
    y, ak, av = blk.forward_streaming(x[:, :n_anchor * frame_len], None, None)
    outs = [y]
    win: list = []
    for t in range(n_anchor, S):
        ks = torch.cat([ak] + [w[0] for w in win], dim=2)
        vs = torch.cat([av] + [w[1] for w in win], dim=2)
        y, k, v = blk.forward_streaming(x[:, t * frame_len:(t + 1) * frame_len], ks, vs)
        outs.append(y)
        win.append((k, v))
        while len(win) > window - 1:
            win.pop(0)
    return torch.cat(outs, dim=1)


def real_ckpt_oracle(path: str, device):
    """Equivalence oracles on the CHECKPOINT-LOADED full-size aggregator (real weights, real
    activation magnitudes). A trained 24-layer transformer amplifies ~1e-7-relative GEMM
    batching noise (batched-6-frames Linear vs per-frame Linear pick different cuBLAS tiles)
    exponentially through the residual stream, so the streaming-vs-batch comparison CANNOT be
    bit-exact; the oracle therefore separates two questions:
      RC-A  is the streaming cache ASSEMBLY correct?  -> single-block check on IDENTICAL
            inputs (only intra-layer batching noise remains; must be ~1e-6 relative).
      RC-B  is the end-to-end streaming deviation explained by the model's OWN chaos?  ->
            measure the noise-amplification envelope (eps=1e-5 input perturbation through the
            batch causal path) and require the streaming deviation per layer to stay within
            10x that envelope. A membership/eviction bug fails BOTH (RC-A directly; RC-B by
            orders of magnitude, with a per-frame step pattern printed for diagnosis)."""
    print(f"[real-ckpt] oracle on {path}")
    agg = Aggregator()
    sd = torch.load(path, map_location="cpu")
    sd = sd.get("model", sd) if isinstance(sd, dict) else sd
    sub = {k[len("aggregator."):]: v for k, v in sd.items() if k.startswith("aggregator.")}
    missing, unexpected = agg.load_state_dict(sub, strict=False)
    print(f"[real-ckpt] {len(sub)} keys loaded ({len(missing)} missing, {len(unexpected)} unexpected)")
    agg = agg.to(device).eval()
    from memento.models.streaming import StreamingEncoder
    S, n_anchor, window = 6, 2, 3
    torch.manual_seed(7)
    images = torch.rand(1, S, 3, 224, 224, device=device)

    # ---- RC-A: single-block assembly on identical inputs (real weights, realistic scale) ----
    C = agg.frame_blocks[0].norm1.normalized_shape[0]
    for blk_idx, frame_len, tag in [
            (next(i for i, t in enumerate(agg.inter_frame_attention_types) if t == "global"),
             213, "global"),  # 196 patches @224/16 + 17 specials
            (next(i for i, t in enumerate(agg.inter_frame_attention_types) if t == "register"),
             agg.patch_token_start, "register")]:
        blk = agg.inter_frame_blocks[blk_idx]
        x = torch.randn(1, S * frame_len, C, device=device) * 10.0
        with torch.no_grad():
            y_batch = blk.forward_causal(x, frame_len, n_anchor, window)
            y_stream = _stream_block_outputs(blk, x, frame_len, n_anchor, window)
        rel = ((y_batch - y_stream).abs().max() / y_batch.abs().max().clamp_min(1e-8)).item()
        check(f"real-ckpt RC-A assembly ({tag} blk {blk_idx}, rel|d|={rel:.2e})", rel < 1e-4)

    with torch.no_grad():
        out_bi, _ = agg(images)
        out_eq, _ = agg(images, causal_ctx={"n_anchor": S, "window": S})
        ctx = {"n_anchor": n_anchor, "window": window}
        out_ca, _ = agg(images, causal_ctx=ctx)
        # Chaos envelope: the model's own amplification of an eps=1e-5 input perturbation.
        out_pert, _ = agg(images + 1e-5 * torch.randn_like(images), causal_ctx=ctx)
        enc = StreamingEncoder(agg, window=window, keyframe_interval=1, cache_dtype=None)
        st_out, _ = enc.init_anchor(images[:, :n_anchor])
        st = [([o] if o is not None else None) for o in st_out]
        for i in range(n_anchor, S):
            so, _, _ = enc.step(images[:, i:i + 1])
            for li, o in enumerate(so):
                if o is not None:
                    st[li].append(o)

    for li, (a, b) in enumerate(zip(out_bi, out_eq)):
        if a is None:
            continue
        d = (a - b).abs().max().item()
        check(f"real-ckpt T1 causal(n=S)==bidir layer {li} (max|d|={d:.2e})", d < 2e-5)

    # ---- RC-B: end-to-end streaming deviation vs the chaos envelope ----
    # Bar = 10x envelope. Streaming injects GEMM-tile noise at EVERY layer while the envelope
    # perturbs the input ONCE, so the ratio legitimately grows with depth (to a few x at the
    # deepest layers while RC-A stays exact at ~1e-7 relative). Separation logic: a real
    # membership/eviction bug is O(activation) at the offending layer = ratio >= 1e3 in these
    # units, while chaos stays at a few x. 10x sits an order above chaos and two-plus below
    # any real defect.
    for li, c in enumerate(out_ca):
        if c is None:
            continue
        check(f"real-ckpt windowed finite layer {li}", bool(torch.isfinite(c).all()))
        s_cat = torch.cat(st[li], dim=1)
        d = (c - s_cat).abs().max().item()
        env = (c - out_pert[li]).abs().max().item()
        rel = d / c.abs().max().clamp_min(1e-12).item()
        check(f"real-ckpt RC-B streaming vs batch layer {li} "
              f"(max|d|={d:.2e} rel={rel:.2e}, chaos env={env:.2e}, ratio={d / max(env, 1e-12):.2f})",
              d <= max(2e-4, 10.0 * env))
    # Per-frame fingerprint at the deepest cached layer: membership/eviction bugs show a step
    # (frames after eviction kicks in diverge by orders of magnitude); chaos grows smoothly.
    last = max(i for i, o in enumerate(out_ca) if o is not None)
    per_frame = (out_ca[last] - torch.cat(st[last], dim=1)).abs().amax(dim=(0, 2, 3))
    print(f"[real-ckpt] per-frame max|d| @layer {last}: "
          + " ".join(f"{v:.1e}" for v in per_frame.tolist()))

    # ---- RC-C: FUNCTIONAL check — the base depth head on batch vs streaming tokens ----
    # Raw layer-23 activations are the most chaos-sensitive place to compare; what streaming
    # inference actually produces flows through the DPT head into a physical quantity. Verdict in functional
    # space, against the same envelope logic (perturbed-input depth as the chaos floor).
    from memento.models.heads import DenseHead
    dh = DenseHead(dim_in=2 * C, patch_size=agg.patch_size, enable_gaussian=False)
    dsub = {k[len("dense_head."):]: v for k, v in sd.items() if k.startswith("dense_head.")}
    dm, du = dh.load_state_dict(dsub, strict=False)
    print(f"[real-ckpt] dense_head loaded: {len(dsub)} keys ({len(dm)} missing, {len(du)} unexpected)")
    dh = dh.to(device).eval()
    pts = agg.patch_token_start
    st_list = [torch.cat(s, dim=1) if s is not None else None for s in st]
    with torch.no_grad():
        depth_b = dh(out_ca, images=images, patch_token_start=pts)[0]
        depth_s = dh(st_list, images=images, patch_token_start=pts)[0]
        depth_p = dh(out_pert, images=images, patch_token_start=pts)[0]
    scale_ = depth_b.abs().max().clamp_min(1e-12)
    rel_s = ((depth_b - depth_s).abs().max() / scale_).item()
    rel_p = ((depth_b - depth_p).abs().max() / scale_).item()
    check(f"real-ckpt RC-C functional depth: streaming rel|d|={rel_s:.2e} "
          f"(chaos floor {rel_p:.2e}, ratio {rel_s / max(rel_p, 1e-12):.2f})",
          rel_s <= max(1e-3, 10.0 * rel_p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_ckpt", default="", help="also run the T1+T8 oracles on the "
                    "checkpoint-loaded full-size aggregator (strongest check; GPU)")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")
    t1_bidir_equivalence(device)
    t2_t3_mask_and_grad_reference(device)
    t4_strict_causality(device)
    t5_renderer_prefix(device)
    t6_predictor_prefix_property(device)
    t7_searchsorted_semantics(device)
    t8_streaming_equivalence(device)
    t9_gaussian_set_manager(device)
    t10_scene_mem_reference(device)
    t11_scene_mem_warmstart_exact(device)
    t12_scene_mem_streaming_equivalence(device)
    t13_scene_mem_causality(device)
    t14_scene_mem_bound_and_adaptivity(device)
    t15_scene_mem_read_upgrades(device)
    if args.base_ckpt:
        real_ckpt_oracle(args.base_ckpt, device)
    print(f"\n{PASS} passed, {FAIL} failed")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
