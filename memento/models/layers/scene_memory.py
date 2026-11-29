"""Bounded scene memory (token memory) over evicted patch KV.

The scene memory extends the encoder-side, token-level part of the model's 4D memory (the KV
cache of the anchor block and the sliding window); the Gaussian-level part is the 4D Gaussian
memory maintained by the merge policies (``streaming.py``, ``trackfuse.py``).

A frame evicted from the causal sliding window otherwise loses ALL of its tokens. This
module keeps a bounded, compressed summary of evicted frames instead:

  - each evicted frame's PATCH keys/values (the appearance/geometry evidence — never the
    camera/register summaries) are mean-pooled to a small ``grid x grid`` summary;
  - an ADAPTIVE, parameter-free novelty writer compares the candidates to what the reader
    can always see (the pooled anchor block) and to the previously evicted frame in
    CENTERED cosine space; true re-sights are dropped by a fixed duplicate ceiling, and a
    per-frame quantile budget keeps the most novel ``round((1-novelty)*grid^2)``
    survivors — write rate ≈ (1-novelty) by construction;
  - kept tokens enter a FIXED ring of ``tokens`` KV slots per inter-frame block (last-M
    semantics), so total memory never grows with stream length;
  - queries read the ring through a separate SDPA whose output is added via a per-block,
    per-head ``tanh(gate)``; a zero-init gate gives a bit-exact warm start (like
    ``feedback_embed``), and the model opts in per head during fine-tuning.

Design lineage (LLM context compression): the anchor block is the attention sink
(StreamingLLM), the ring is a Compressive-Transformer-style compressed tier with a
mean-pool compressor, the novelty write is a parameter-free KV-dedup (DMC/CaM family), and
the gated read is Infini-attention's beta gate over a softmax segment. Attention-score
eviction (H2O/SnapKV) is not used: SDPA does not expose weights, and "past attention
predicts future utility" fails for revisits, which this memory exists for.

Everything here is shared verbatim by the batch-causal training path
(``SelfAttention.compute_attention_causal``) and the streaming inference path
(``StreamingCache``), so the streaming==batch checks in
tests/validate_causal_streaming.py extend to the memory.

Key layout note: ``k`` entering these helpers is POST-k_norm (what both paths feed SDPA
and what the streaming cache stores); ``v`` is raw. A pooled slot is therefore exactly the
KV of a synthetic token averaged in cache space — identical bytes in both paths.
"""

from contextlib import nullcontext

import torch
import torch.nn.functional as F


def pool_patch_kv(k_f: torch.Tensor, v_f: torch.Tensor, pts: int,
                  grid_hw: tuple[int, int], grid: int
                  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Pool ONE frame's patch tokens to a ``grid x grid`` KV summary.

    k_f / v_f: (B, H, P, hd) — one frame's post-k_norm keys / raw values.
    pts: patch_token_start (camera+register specials are EXCLUDED).
    grid_hw: the frame's patch grid (Hp, Wp) with Hp*Wp == P - pts.
    Returns (B, H, grid*grid, hd) pooled keys and values (cell-mean, deterministic).
    """
    B, Hh, P, hd = k_f.shape
    hp, wp = grid_hw
    assert P == pts + hp * wp, f"frame_len {P} != pts {pts} + patch grid {hp}x{wp}"

    def _pool(t: torch.Tensor) -> torch.Tensor:
        patches = t[:, :, pts:, :].reshape(B * Hh, hp, wp, hd).permute(0, 3, 1, 2)
        pooled = F.adaptive_avg_pool2d(patches, (grid, grid))
        return pooled.permute(0, 2, 3, 1).reshape(B, Hh, grid * grid, hd)

    return _pool(k_f), _pool(v_f)


# Duplicate ceiling in CENTERED-cosine space. Raw post-k_norm keys live in a narrow cone
# (width ~0.008; the raw max-sim distribution is close to a point mass, bf16-quantised to
# multiples of 1/256), so RAW cosine cannot separate "same place again" from "different
# place" — but after subtracting the reference mean, true near-duplicates sit at ~1.0
# while distinct content spreads wide below. 0.98 leaves margin on both sides; the
# identical-stream check in tests/validate_causal_streaming.py covers the property.
SCENE_MEM_DEDUP_CEIL = 0.98


def novelty_keep_mask(pool_k: torch.Tensor, ref_k: torch.Tensor | None,
                      novelty: float) -> torch.Tensor:
    """Adaptive novelty write gate: CENTERED cosine + a duplicate ceiling + a per-frame
    QUANTILE budget.

    Post-k_norm keys occupy a cone of width ~0.008, so any absolute distance threshold
    collapses to write-everything or write-nothing. Instead:

      1. center candidates and references by the reference mean (fp32; the mean is over
         PAST content only — causal), then cosine over the head-concat vector: removing
         the shared k_norm-affine component opens the cone and restores resolution;
      2. DROP true duplicates: centered max-sim > SCENE_MEM_DEDUP_CEIL — this is what
         makes the write rate content-adaptive (an identical stream writes NOTHING);
      3. of the survivors keep the k = round((1 - novelty) * G2) LEAST-similar —
         ``mem_wf ≈ (1 - novelty)`` BY CONSTRUCTION, independent of dataset and of
         numeric precision. Higher novelty = choosier; ``novelty <= 0`` keeps
         everything (uniform ring, batch-general).

    pool_k: (B, H, G2, hd) pooled candidate keys; ref_k: (B, H, R, hd) reference keys
    (pooled anchor block + pooled previous evicted frame) or None. Selection order in
    the ring stays CANDIDATE-INDEX order (deterministic, identical in both paths);
    ranking only decides membership. Returns (B, G2) bool.
    """
    B, Hh, G2, hd = pool_k.shape
    if novelty <= 0.0 or ref_k is None or ref_k.shape[2] == 0:
        return torch.ones(B, G2, dtype=torch.bool, device=pool_k.device)
    # HARD fp32: under training/inference autocast, einsum/matmul would silently run
    # in bf16 and re-quantise the sims to 1/256 steps — partially recreating in
    # centered space the point-mass problem that centering removes. All selection
    # math therefore runs with autocast DISABLED (fp32-only tests cannot see the
    # autocast regime).
    dev_type = pool_k.device.type
    no_ac = (torch.autocast(device_type=dev_type, enabled=False)
             if dev_type in ("cuda", "cpu") else nullcontext())
    with no_ac:
        cand = pool_k.permute(0, 2, 1, 3).reshape(B, G2, Hh * hd).float()
        refs = ref_k.permute(0, 2, 1, 3).reshape(B, ref_k.shape[2], Hh * hd).float()
        mu = refs.mean(dim=1, keepdim=True)                          # (B, 1, C)
        cand = F.normalize(cand - mu, dim=-1)
        refs = F.normalize(refs - mu, dim=-1)
        sim = torch.einsum("bgc,brc->bgr", cand, refs).amax(dim=-1)  # (B, G2)
    dup = sim > SCENE_MEM_DEDUP_CEIL
    k_budget = round((1.0 - float(novelty)) * G2)
    # rank survivors by ascending similarity (least similar = most novel first);
    # duplicates are pushed to +inf so they can never occupy a budget slot. Stable
    # sort => deterministic tie-breaking by candidate index in both paths.
    # (Known degeneracy, unreachable in practice: a candidate exactly equal to the
    # reference MEAN centers to the zero vector and scores maximally novel.)
    sim_ranked = torch.where(dup, torch.full_like(sim, float("inf")), sim)
    order = torch.argsort(sim_ranked, dim=-1, stable=True)
    rank = torch.argsort(order, dim=-1, stable=True)
    keep = (~dup) & (rank < k_budget)
    return keep


def pool_frames(k: torch.Tensor, v: torch.Tensor, frames: range, frame_len: int,
                pts: int, grid_hw: tuple[int, int], grid: int
                ) -> tuple[torch.Tensor, torch.Tensor]:
    """Pool a set of frames from the full frame-major (B, H, S*frame_len, hd) tensors.
    Returns (B, H, len(frames)*grid^2, hd) pooled K and V in frame order."""
    pk, pv = [], []
    for f in frames:
        kf = k[:, :, f * frame_len:(f + 1) * frame_len]
        vf = v[:, :, f * frame_len:(f + 1) * frame_len]
        a, b = pool_patch_kv(kf, vf, pts, grid_hw, grid)
        pk.append(a)
        pv.append(b)
    if not pk:
        empty = k[:, :, :0]
        return empty, empty
    return torch.cat(pk, dim=2), torch.cat(pv, dim=2)


def build_memory_stream(k: torch.Tensor, v: torch.Tensor, S: int, frame_len: int,
                        n_anchor: int, window: int, pts: int,
                        grid_hw: tuple[int, int], grid: int, novelty: float
                        ) -> tuple[torch.Tensor | None, torch.Tensor | None,
                                   list[int], float]:
    """Batch-causal path: the WRITTEN token stream over all eviction events.

    Frame ``f`` is evicted when query ``t = f + window`` arrives, so the evictable frames
    are ``[n_anchor, S - window)`` in order; ring-FIFO over a variable-rate stream is a
    sliding slice of the concatenated stream, so per-query memory is a contiguous VIEW
    (the same trick the anchor|window mask uses) — no scan, exact streaming parity.

    Returns (k_mem, v_mem, cum_counts, write_frac):
      k_mem/v_mem: (B, H, total_kept, hd) kept tokens in eviction order (None if no
        frame is ever evicted);
      cum_counts[e]: kept-token count after the first ``e`` evictions (len E+1, [0]==0);
      write_frac: kept / candidates, for observability.
    Query ``t`` with ``e = clamp(t + 1 - window - n_anchor, 0, E)`` evictions reads the
    slice ``[max(0, cum_counts[e] - tokens), cum_counts[e])``.

    ``novelty > 0`` requires B == 1 (per-element selection is ragged across a batch; the
    training recipe uses batch_size=1, and the uniform ``novelty<=0`` form stays
    batch-general for the small-model validation checks).
    """
    E = S - window - n_anchor
    if E <= 0:
        return None, None, [0], 1.0
    B = k.shape[0]
    if novelty > 0.0 and B != 1:
        raise ValueError(
            f"scene_mem novelty selection is per-batch-element ragged; got B={B} with "
            f"novelty={novelty} (training uses batch_size=1; use novelty=0 for B>1)")
    anchor_ref_k, _ = pool_frames(k, v, range(n_anchor), frame_len, pts, grid_hw, grid)
    ks, vs, cum, kept_total = [], [], [0], 0
    prev_pool_k = None
    for f in range(n_anchor, n_anchor + E):
        pk, pv = pool_patch_kv(k[:, :, f * frame_len:(f + 1) * frame_len],
                               v[:, :, f * frame_len:(f + 1) * frame_len],
                               pts, grid_hw, grid)
        ref = anchor_ref_k if prev_pool_k is None else torch.cat(
            [anchor_ref_k, prev_pool_k], dim=2)
        keep = novelty_keep_mask(pk, ref, novelty)
        if novelty > 0.0:
            sel = keep[0]                       # B == 1 (asserted above)
            ks.append(pk[:, :, sel])
            vs.append(pv[:, :, sel])
            kept = int(sel.sum())
        else:
            ks.append(pk)
            vs.append(pv)
            kept = pk.shape[2]
        kept_total += kept
        cum.append(cum[-1] + kept)
        # the reference is the FULL pooled previous frame (pre-selection) in both paths
        prev_pool_k = pk
    n_cand = E * grid * grid
    if kept_total == 0:
        return None, None, cum, 0.0
    return (torch.cat(ks, dim=2), torch.cat(vs, dim=2), cum,
            kept_total / max(1, n_cand))
