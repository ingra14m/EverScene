# Training

Use `configs/training/demo.yaml` for the three-step demo or follow the eight-step recipe
below. The [released dense checkpoint](https://huggingface.co/Ingra14m/EverScene) contains
inference weights only; keep full training checkpoints for resume.

## Requirements

- NVIDIA GPUs with 80 GB each: 32 for most steps, 64 for step 5; batch size 1 per GPU.
- The [CUDA environment](../README.md#environment) on every node. LPIPS downloads VGG16
  weights on first use; populate `TORCH_HOME` beforehand on offline nodes.
- `checkpoints/vggt_omega_1b_512.pt` and the same configs/data paths on every node.
- Shared `output_dir`, fast local `cache_root`, and space for about 8 GB per checkpoint.
  The dense stages keep four step checkpoints plus `latest.pt` (about 40 GB).

### Data

Prepare `transforms.json` + `videos.mp4` sequences in the [data layout](data.md).
Generate depth/flow priors separately where enabled. The recipe uses public corpora;
training it does not guarantee reproduction of the released weights.

## The recipe

Run the rows in order. Config names retain their original stage IDs; the Step column is
the execution order. Outputs go to `outputs/recipe/<config-name>/`.

| Step | Config in `configs/training/` | Adds | Parent | GPUs | LR horizon / stop |
|---|---|---|---|---:|---:|
| 1 | `00_init_bidirectional.yaml` | Bidirectional dynamic head | VGGT-Omega | 32 | 80000 / 78000 |
| 2 | `01_init_causal.yaml` | Causal attention, anchor scale | Step 1, weights only | 32 | 24000 / 22000 |
| 3 | `02_init_lifespan.yaml` | Log lifespans, depth priors | Step 2, weights only | 32 | 16000 / 4000 |
| 4 | `03_init_density.yaml` | Denser Gaussians | Step 3, weights only | 32 | 16000 / 8000 |
| 5 | `04_init_flow.yaml` | Flow-gated supervision | Step 4, weights only | 64 | 12000 / 10000 |
| 6 | `10_base.yaml` | 2DGS, camera alignment; base model | Step 5, weights only | 32 | 16000 / 16000 |
| 7 | `20_dense.yaml` | Per-pixel Gaussians, residual colour | Step 6, reset colour then resume | 32 | 24000 / 19500 |
| 8 | `30_memory.yaml` | Bounded scene memory; dense model | Step 7, resume | 32 | 28000 / 22500 |

The configs specify all recipe settings. Use the listed GPU counts to preserve global
batch size. Data order and CUDA kernels are not bit-deterministic across runs or restarts.

## Launching

### `scripts/training/train.sh`

```bash
# One-GPU demo, after downloading the sample and backbone from the README.
NPROC_PER_NODE=1 bash scripts/training/train.sh configs/training/demo.yaml

# Full recipe: run on each node; set r to its rank and MASTER to node 0's address.
NNODES=4 NPROC_PER_NODE=8 NODE_RANK=$r MASTER_ADDR=$MASTER \
  bash scripts/training/train.sh configs/training/00_init_bidirectional.yaml
```

Replace the config for each step; step 5 uses `NNODES=8`. The launcher sets the repository
root, `PYTHONPATH` and CUDA allocator, then calls `torchrun`. Training options live in YAML.

| Environment variable | Default |
|---|---|
| `NNODES`, `NPROC_PER_NODE`, `NODE_RANK` | `1`, `8`, `0` |
| `MASTER_ADDR`, `MASTER_PORT` | `127.0.0.1`, `29500` |
| `TRAINER`, `PYTHON` | `memento.training.train_4d`, `python` |

All nodes must see identical configs, base/parent checkpoints and shared `outputs/`.
Use node-local frame caches; checkpoints must remain shared so every rank resumes at the
same step.

### The full chain

Steps 2–6 load their parent through the configured `warmstart_from`. For steps 7 and 8,
prepare the checkpoint once on shared storage before launching that step:

```bash
# Before step 7.
python scripts/training/reset_color_projection.py \
  outputs/recipe/10_base/ckpt/step_016000.pt \
  outputs/recipe/20_dense/ckpt/latest.pt

# Before step 8.
mkdir -p outputs/recipe/30_memory/ckpt
cp outputs/recipe/20_dense/ckpt/step_019500.pt outputs/recipe/30_memory/ckpt/latest.pt
```

## Continuing from a parent stage

### Weights-only warm-start (stages 01-04, 10)

`warmstart_from` loads trainable weights after initializing from VGGT-Omega. The frozen
teacher stays at the base weights; optimizer, scheduler and step start fresh.

The final projection is remapped using the source motion degrees:

| Destination | Source `warmstart_old_ms3_deg` / `warmstart_old_omega_deg` | Target degrees |
|---|---|---|
| `01_init_causal` | 2 / 1 | 4 / 2 |
| `02_init_lifespan` through `10_base` | 4 / 2 | 4 / 2 |

Set both source degrees exactly; matching channel counts alone cannot detect a wrong
layout. Keep the parent file available on restarts: it is loaded before the run's own
`latest.pt` overrides it.

### Resuming from a parent checkpoint (stages 20, 30)

Place the parent at `<output_dir>/ckpt/latest.pt`; leave `resume` and `warmstart_from`
empty. Resume restores weights, AdamW state and the absolute step. The LR is evaluated at
that step using the child's schedule, without a new warmup.

Renderer and anchor-scale source must match the checkpoint contract. New scene-memory
parameters start fresh; other AdamW moments transfer by name. Do not set `resume` to the
parent path: every restart would return to that parent instead of the run's own checkpoint.

### Preparing the dense stage

`reset_color_projection.py` zeroes colour rows 8:11 in the final projection and their
AdamW moments, so residual colour starts at zero. Other state is preserved. It requires a
training checkpoint with optimizer state; `--check` previews the changes and `--overwrite`
allows replacing an existing output.

### Restarts

Relaunch the same command to resume `ckpt/latest.pt`; if it cannot load, the trainer tries
the newest `step_*.pt`. Updates after the last saved checkpoint are repeated.

## Stopping at the reference step

Stop each job after its listed checkpoint appears. There is no stop-step key;
**do not lower `optim.max_steps`**, which changes the learning-rate schedule. Checkpoints
are written atomically. Stop on every node, or cancel the distributed job through your
scheduler.

Older checkpoints are pruned if training continues. Copy required checkpoints aside:

| Config | Required checkpoint | Pruned at step |
|---|---|---:|
| `02_init_lifespan` | `step_004000.pt` | 10000 |
| `03_init_density` | `step_008000.pt` | 14000 |
| `20_dense` | `step_019500.pt` | 21500 |
| `30_memory` | `step_022500.pt` | 24500 |

## Outputs

```text
outputs/recipe/<stage>/
  train_log.jsonl
  viz/step_XXXXXX.png
  ckpt/step_XXXXXX.pt
  ckpt/latest.pt
```

Training checkpoints contain `step`, trainable `model` parameters, `optimizer`,
`scheduler` and the decoding `contract`. Frozen modules are omitted, so inference also
needs the original VGGT-Omega checkpoint. Evaluation rejects decode settings that differ
from the recorded contract. Static-trainer checkpoints have no contract.

## Training log

| Fields | Meaning |
|---|---|
| `step`, `lr` | Optimizer step and head learning rate |
| `grad_norm`, `gn_head`, `gn_backbone` | Total norm before clipping; group norms after clipping |
| `total`, `mse`, `l1`, `ssim`, `lpips` | Losses; `ssim` is 1 − SSIM |
| `psnr_recon`, `psnr_novel` | Input-time and held-out-time PSNR |
| `flow_valid_frac`, `flow_static_frac` | Valid flow coverage and static fraction |
| `k_win`, `s_anchor` | Sampled attention window and world scale |
| `mem_wf`, `mem_gate`, `mem_adapt_d` | Memory write fraction, gate and adapter change |

Check for non-finite updates, corpora dropped from the mix, and `MISSING`/`FAILED` prior
logs. Near-zero `flow_valid_frac` means flow supervision is unavailable. Loss fields appear
only while active; distillation fields disappear after their configured decay.

## Memory

Dense training can approach 80 GB per GPU. The launcher sets
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. `agg_use_checkpoint` and
`loss.lpips_chunk` reduce activation memory; reducing window lengths, Gaussian counts or
input/target counts also changes the recipe.

## Development fixtures

Alternative static, ADT and causal-fusion trainers exist, but the documented
`tests/fixtures/training/` configs are not included in this checkout. Use the release
configs for the supported recipe and demo.

## Configuration reference

Schema: `memento/training/config.py`. Unknown top-level, `data`, `optim` and `loss` keys
are rejected; keys inside `data.datasets` entries are not validated. Fields marked (C)
are stored in the checkpoint contract and must match during evaluation.

### Run and continuation (top level)

| Keys | Meaning |
|---|---|
| `base_checkpoint` | VGGT-Omega weights; required by `train_4d` |
| `output_dir` | Run directory (`train_log.jsonl`, `viz/`, `ckpt/`) |
| `resume` | Explicit resume path, tried before `<output_dir>/ckpt/latest.pt`; leave empty for the recipe |
| `warmstart_from`, `warmstart_old_ms3_deg`, `warmstart_old_omega_deg` | Weights-only warm-start source and its motion degrees |
| `batch_size`, `num_workers`, `seed` | Scenes per GPU, loader workers per rank, seed (each rank uses `seed + rank`) |
| `log_every`, `viz_every`, `ckpt_every`, `ckpt_keep_last` | Logging, visualization and checkpoint intervals (steps); number of `step_*.pt` kept (0 = all) |
| `wandb_project`, `background_color` | Weights & Biases project (empty = off); render background |

### Model and Gaussian decode (top level)

| Keys | Meaning |
|---|---|
| `gs_student`, `train_backbone`, `agg_use_checkpoint` | Trainable student depth + Gaussian heads with a frozen teacher; fine-tune the aggregator; gradient checkpointing |
| `ms3_deg` (C), `omega_deg` (C) | FreeTimeGS position and angular-velocity polynomial degrees |
| `renderer` | `3dgs` or `2dgs` (recorded in the contract) |
| `use_magic_predictor`, `magic_num` (C), `magic_patch` (C), `magic_coverage` (C), `gaussian_stride` | Density: keep the `magic_num` most opaque pixels per patch (4DGT's magic_filter), with an optional per-cell coverage quota; or fixed stride decimation |
| `gs_scale_min` (C), `gs_scale_max` (C), `gs_velocity_max` (C) | Scale band and degree-0 velocity bound (world units) |
| `gs_scale_footprint` (C), `gs_footprint_mult_min` (C), `gs_footprint_mult_max` (C), `gs_footprint_cap` (C) | Scales relative to the pixel footprint (depth / focal) with a bounded multiplier and a cap |
| `gs_duration_max` (C), `gs_duration_log` (C), `gs_duration_floor` (C) | Temporal lifespan decode: ceiling (s), log-space interpolation, floor (s) |
| `gs_ms3_downmax_mult` (C), `gs_omega_downmax_mult` (C), `gs_ms3_clamp` (C), `gs_omega_clamp` (C) | Per-degree motion decay and small-coefficient dead zones |
| `gs_pixel_color` (C) | Colour = source pixel + residual (needs `gs_scale_footprint`) |
| `align_cameras` (C) | Express each window's cameras in the anchor block's mean frame |
| `multiscale` | Bidirectional TLoD path (excludes `causal` and `anchor_scale`) |
| `static_bit`, `feedback_input` (+ `feedback_p`, `feedback_ramp_*`) | Experimental options, off in the recipe |
| `gs_fullres_decode`, `sh_degree`, `detach_means` | Static trainer only |

### Causal training (top level)

| Keys | Meaning |
|---|---|
| `causal`, `anchor_frames`, `causal_window_min`, `causal_window_max` | Frame-block-causal attention: bidirectional anchor block plus a sliding window sampled per step in [min, max] |
| `anchor_scale`, `self_scale`, `self_scale_warmup` | Normalize GT translations by the median anchor-frame depth (required by `causal`); optionally switch the scale source from the frozen teacher to the live student |
| `causal_keep_specials` | Experimental: also attend the camera and register tokens of evicted frames (excludes scene memory) |
| `emit_stride_set`, `emit_ramp_start`, `emit_ramp_end` | Experimental render-time keyframe emission dropout; `[1]` = off |

### Scene memory (top level)

| Keys | Meaning |
|---|---|
| `scene_mem_tokens` (C) | Ring size per global block (0 = off); requires the causal single-scale path |
| `scene_mem_grid` (C), `scene_mem_novelty` (C) | Pooling grid per evicted frame; fraction of tokens dropped by the novelty filter (> 0 needs `batch_size: 1`) |
| `scene_mem_gate_init` (C), `scene_mem_adapter` (C) | Initial read-gate value in [0, 0.5); identity-initialized K/V adapters |

### `data`

| Keys | Meaning |
|---|---|
| `datasets` | List of `{name, root, weight, ...}`. `aria4dgt` entries also take `cache_root`, `samples_per_seq`, `image_shape`, `fps`, `load_depth`, `load_flow`, `loaded_to_seconds`, `sequence_allowlist`, among others, overriding the section-level values (see [data.md](data.md)) |
| `image_shape`, `fps` | Training resolution (H, W) and sampling frame rate |
| `num_input`, `num_target`, `target_mode` | Encoder inputs and rendered targets per window; `disjoint` (held-out targets) or `superset` (targets are the whole window, inputs a subset) |
| `load_depth`, `load_flow` | Emit depth priors (for `loss.w_depth_gt`) and residual flow (for `loss.covt_flow_gate`; implies depth) |
| `seed` | Data-sampling seed |
| `num_context`, `min_stride`, `max_stride` | Static trainer only |
| `fps_set`, `future_*`, `mono_*`, `exp_jitter*` | Experimental `aria4dgt` options, off in the recipe |

Mixed image shapes in one mix require `batch_size: 1`.

### `optim`

| Keys | Meaning |
|---|---|
| `lr`, `backbone_lr_mult` | Head LR; the aggregator trains at `lr * backbone_lr_mult`, except its newly initialized scene-memory gate and adapters (and `feedback_embed`), which train at `lr` |
| `warmup_steps`, `max_steps`, `min_lr_ratio` | Linear warmup, cosine horizon, LR floor as a fraction of `lr` |
| `weight_decay`, `beta1`, `beta2`, `grad_clip` | AdamW settings and global gradient-norm clip |

### `loss`

| Keys | Meaning |
|---|---|
| `w_mse`, `w_l1`, `w_ssim` | Photometric terms (MSE is always logged as PSNR) |
| `w_lpips`, `lpips_net`, `lpips_max_views`, `lpips_chunk`, `lpips_novel_only`, `lpips_ramp_start`, `lpips_ramp_end` | LPIPS weight and network, view budget, checkpointed chunk size, novel-view-only subset, warm-in window |
| `w_depth_distill`, `distill_decay_start`, `distill_decay_end` | Student-to-teacher depth distillation, decayed to 0 over the window |
| `w_depth_gt`, `w_depth_gt_ssim` | Scale-and-shift-invariant depth-prior MSE and SSIM on rendered depth (needs `data.load_depth`) |
| `w_occ`, `occ_ramp_start`, `occ_ramp_end`, `w_scale`, `w_ms3`, `w_omega` | Opacity entropy (with warm-in), scale, motion and angular-speed regularizers |
| `w_covt`, `covt_prefer_long`, `covt_motion_thresh`, `covt_scale_veto` | Lifespan regularizer: penalizes long lifespans, or short ones with `covt_prefer_long`; the speed gate and scale veto restrict that push to slow, small Gaussians |
| `covt_flow_gate`, `flow_motion_thresh`, `w_mover_band`, `mover_band_lo`, `mover_band_hi`, `w_ms3_static` | Flow-based static/mover labels (px/s), mover lifespan band (s), degree-weighted L1 on static Gaussians' higher-order motion coefficients (the velocity block has weight 0) |
| `w_distort`, `w_normal`, `reg_ramp_start` | 2DGS distortion and normal regularizers, switched on at step `reg_ramp_start` (both weights are 0 in the recipe) |
| `w_depth`, `conf_percentile` | Static trainer depth term |
| `w_static`, `w_bidir_distill`, `w_mono`, `w_lpips_alex`, `lpips_alex_scale` | Experimental terms, off in the recipe |

### `causalfuse`

An experimental dict parsed by `memento.training.train_causalfuse`, with keys such as
`arm`, `emission_checkpoint`, `joint_warmup`, `hot_frames` and `head`. It is unused by the
release recipe.
