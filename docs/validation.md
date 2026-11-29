# Validation

Run from the repository root. The included causal suite checks attention, streaming,
Gaussian ordering, rendering and scene memory. Baseline tests are separate.

## Quick reference

```bash
# Small-model checks; rendering check T5 requires CUDA and gsplat.
python tests/validate_causal_streaming.py

# Add full-size checks with the public backbone checkpoint.
python tests/validate_causal_streaming.py --base_ckpt checkpoints/vggt_omega_1b_512.pt

# Included Shape-of-Motion adapter tests; requires scikit-learn.
python tests/baselines/test_shape_of_motion.py
```

## Causal/streaming correctness suite

### Running it

The suite selects CUDA when available, otherwise CPU. It prints `PASS`, `FAIL` or
`SKIP`, then `N passed, M failed`; any failure returns exit code 1. Skips are not counted.
Run on CUDA with gsplat to cover T5, and use `--base_ckpt` for the real-weight checks.

### Test models

Most checks use a four-layer aggregator with 64-dimensional embeddings and 64×64 images.
Attention references use explicit masks; scene-memory references rebuild the ring independently.
Finiteness checks run before equivalence comparisons.

### What each check verifies

| Check | Coverage |
|---|---|
| T1 | All-anchor causal attention equals bidirectional attention. |
| T2–T3 | Attention values and gradients match an explicit masked reference. |
| T4 | Future-frame edits cannot change earlier outputs. |
| T5 | Prefix rendering equals rendering explicitly truncated Gaussians. |
| T6–T7 | Gaussian outputs remain frame-major; visibility includes equal timestamps. |
| T8 | Streaming equals batch with window eviction; keyframe skipping follows its schedule. |
| T9 | Gaussian append, refresh, expiry, budgets and motion evaluation. |
| T10 | Scene-memory pooling, novelty selection, ring writes and gradients match a reference. |
| T11–T13 | Zero-gate equivalence, batch/streaming parity and causality with active memory. |
| T14 | Ring capacity, duplicate rejection and cache-dtype-independent selection. |
| T15 | Identity adapters are exact under full fp32 matmul; perturbed adapters and gates affect reads. |

Small-model tolerances are 1e-6 to 2e-5, with exact equality for causality and no-op checks.
T15 restores the caller's matrix-multiplication precision setting afterward.

### Why streaming is not bit-exact on trained models

Batch and single-frame calls can use different matrix-multiplication kernels. Rounding
error accumulates through the trained network, so the real-weight checks use three references:

| Check | Comparison | Threshold |
|---|---|---|
| RC-A | Single-block cache assembly with identical inputs | Relative max deviation < 1e-4 |
| RC-B | Full-network deviation versus sensitivity to input noise of scale 1e-5 | `max(2e-4, 10 × noise envelope)` per cached layer |
| RC-C | Decoded depth deviation versus the same perturbation reference | `max(1e-3, 10 × depth floor)` |

Real-weight T1 also checks all-anchor equivalence at 2e-5. For independent comparisons,
use an fp32 cache (`cache_dtype=None`) and keyframe interval 1; other settings change the context
or add storage quantization.

### Checkpoint input

`--base_ckpt` must contain the full VGGT-Omega backbone state, including `aggregator.*`
and `dense_head.*`; a top-level `model` wrapper is accepted. Inspect the printed key counts
and missing/unexpected keys. Recipe checkpoints contain only trainable parameters and cannot
replace the backbone here. The real-weight oracles use the default aggregator; T10–T15 cover
scene memory separately.

## Unit tests

The previously documented `tests/{data,models,training,streaming,evaluation,inference}/`
suites are not included in this checkout. Do not use a wildcard test loop or repository-wide
pytest collection as a release check.

### Baseline adapter tests (`tests/baselines/`)

`test_shape_of_motion.py` checks clip selection, camera conversion, staging, interpolation,
recipe guards, checkpoint compatibility and resume behavior on synthetic CPU inputs.
It can also run under pytest:

```bash
python -m pytest tests/baselines/test_shape_of_motion.py
```

The other baseline test files import adapter directories that are not included. They cannot
run until those adapters and their upstream dependencies are provided.
