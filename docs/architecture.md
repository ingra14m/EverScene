# Architecture

EverScene combines a causal VGGT-Omega encoder with a dynamic Gaussian head. Posed RGB
frames arrive in order; each frame adds primitives to a renderable 4D Gaussian memory.
The encoder state is bounded. Gaussian storage grows under the default append-only policy.

## Data flow

```text
RGB -> frozen ViT stem -> causal aggregator + KV cache + scene memory
                            |                  |
                      student depth       Gaussian head
                            +--------+---------+
                                     |
                   unproject with camera poses and intrinsics
                                     |
                       density selection + 4D decode
                                     |
                      Gaussian memory -> render at query time

Frozen backbone/depth teacher on anchors -> fixed world scale
```

Cameras enter at unprojection/rendering; timestamps enter at Gaussian decoding/rendering.
The encoder uses neither, except through the optional render-feedback input. Bidirectional,
batch-causal and streaming execution share weights and differ in attention visibility.

## Module map

Paths below are relative to `memento/`.

| Component | Source |
|---|---|
| Model, heads and teacher | `models/vggt_omega.py`, `models/heads/` |
| Aggregator and attention | `models/aggregator.py`, `models/layers/{attention,block}.py` |
| Frozen image stem | `models/layers/vision_transformer.py` |
| Scene-memory selection | `models/layers/scene_memory.py` |
| Gaussian prediction and density | `models/gaussian/{predictor,magic_filter}.py` |
| Gaussian decode and containers | `models/gaussian/{adapter,gaussians}.py` |
| Rendering | `models/gaussian/{renderer4d,_gsplat_shim}.py` |
| KV cache and Gaussian set manager | `models/streaming.py` |
| Track fusion / learned fusion | `models/{trackfuse,causalfuse}.py` |
| Camera frame and scale | `training/train_4d.py` |
| Checkpoint contract / warm-start | `training/{checkpoint_contract,warmstart}.py` |

## 1. Backbone

### Image stem

`Aggregator.patch_embed` is a frozen DINOv3-style ViT: patch size 16, width 1024,
24 blocks, 16 heads, 4 storage tokens and RoPE. It runs under `no_grad()` with ImageNet
normalization. Image dimensions must be multiples of 16.

### Aggregator

The aggregator alternates 24 frame-attention and inter-frame-attention blocks, each
with width 1024, 16 heads, QK normalization and LayerScale.

- Each frame has one camera token, 16 register tokens and patch tokens (`patch_token_start = 17`).
- Frame attention uses 2D RoPE; inter-frame attention is RoPE-free.
- Inter-frame blocks 2, 6, 9, 14 and 20 exchange only camera/register tokens; the other 19
  attend over all tokens.
- Layers 4, 11, 17 and 23 provide concatenated frame/inter-frame features of width 2048
  to the DPT heads. `agg_use_checkpoint` checkpoints each block pair.

### Heads

| Module | Role | Training |
|---|---|---|
| `aggregator.patch_embed` | Image features | Frozen |
| Rest of `aggregator` | Cross-frame features | Backbone learning rate |
| `camera_head` | Upstream pose head | Frozen; supplied poses are used |
| `dense_head` | Base depth head and initialization source | Frozen |
| `dense_head_student` | Depth used for Gaussian means | Head learning rate, except `proj_conf` |
| `gs_head` | Gaussian parameters | Head learning rate, except unused depth projections |
| `teacher_aggregator`, `teacher_dense_head` | Anchor-scale/depth teacher | Frozen bf16 |

The student depth decoder and Gaussian decoder initialize from the base depth head;
the Gaussian output branch starts randomly. Scene-memory gates/adapters and feedback
embeddings use the head learning rate.

### Frozen teacher

After loading VGGT-Omega, `build_frozen_teacher()` copies its aggregator and depth head
in bf16 and keeps them bidirectional and in evaluation mode. The teacher supplies anchor
scale, optional depth distillation and non-causal per-window scale. Once distillation is
off, anchor-scale training skips the full-window teacher pass. With `train_backbone: false`,
the live frozen aggregator and base depth head act as the teacher.

## 2. Frame-block-causal attention

`Aggregator.forward(images, causal_ctx=None)` is bidirectional. Passing
`causal_ctx={"n_anchor": A, "window": W}` applies the causal mask to all inter-frame blocks.
The anchors `[0, A)` attend bidirectionally; later frame `t` sees:

```text
ctx(t) = [0, A) union [max(A, t - W + 1), t]
```

`W` includes the current frame. Attention uses a contiguous prefix where possible,
otherwise concatenated anchor/window segments. Under autograd, segmented SDPA is
checkpointed. With `A >= S`, it becomes the same single SDPA as bidirectional inference.

Training samples `W` per update: [16, 56] for the base recipe, [8, 40] for the memory
stage, with `A = 8`. Targets before the last anchor still see the whole anchor block;
strict causality begins after bootstrap.

## 3. Streaming attention with a KV cache

`StreamingEncoder` drives `SelfAttention.forward_streaming`:

- `init_anchor(images)` encodes anchors jointly and pins their KV.
- `step(image)` attends to anchors, up to `W - 1` cached frames and itself.
- Non-keyframes (`keyframe_interval > 1`) attend but do not append KV.

`StreamingCache` stores post-`k_norm` keys and raw values. RoPE-free inter-frame attention
requires matching token membership rather than positional bookkeeping. With keyframe
interval 1, streaming matches batch-causal execution up to floating-point error.
Scene-memory settings come from the aggregator/checkpoint.

## 4. Anchor-scale world

Both transforms are computed once from anchors:

1. `canonical_from_anchor` averages camera positions and projects the mean rotation to
   SO(3), then transforms all cameras into that frame (`align_cameras`).
2. `compute_anchor_scale` takes median teacher depth, clamped to at least 1e-3. Camera
   translations are divided by this scale; student depth is unprojected with `depth_scale=1`.

Scale and velocity bounds use these world units. `self_scale` substitutes student anchor
depth after `self_scale_warmup`; the checkpoint records the source. With anchor scale off,
the predictor uses whole-window translation extent/depth scaling, which causal training rejects.

## 5. Gaussian head

### Full-resolution decode

The Gaussian DPT feature at H/4 is upsampled, combined with a 7x7 RGB convolution and
positional embedding, then decoded by 3x3, 3x3 and 1x1 convolutions. The trainable heads
decode four-frame chunks under gradient checkpointing.

### Means

`Gaussian4DPredictor` unprojects student depth with pixel intrinsics and normalized
camera-to-world poses. Means remain differentiable through the depth head.

### Density and ordering

| Mode | Selection | Count per frame |
|---|---|---|
| Magic filter | Highest opacity per `magic_patch` square; first reserve one pixel per `magic_coverage` square | `(H/p) * (W/p) * min(magic_num, p²)` |
| Stride | Every `gaussian_stride = s` pixel | `ceil(H/s) * ceil(W/s)` |

Modes are mutually exclusive. Selection gathers means, parameters and timestamps with
the same indices. For 16x16 patches, the base model keeps 64 Gaussians (one per 2x2 cell);
the dense model keeps all 256. Outputs are frame-major with equal `N_pf` per frame,
which makes the first `c * N_pf` rows exactly the first `c` inputs' emissions.

## 6. FreeTimeGS parameterization and decode

`UnifiedGaussian4DAdapter` converts raw channels to `Gaussians4D` without learned parameters.

### Raw channel layout

```text
opacity 1 | scale 3 | quaternion 4 (XYZW) | RGB 3 | time residual 1 | duration 1
| translation 3*ms3_deg | angular motion 3*omega_deg | optional static logit 1
D4 = 13 + 3*ms3_deg + 3*omega_deg (+1) = 31 for degrees 4/2
```

Warm-start degree changes use `remap_gs_output_channels` to copy this layout block-wise.

### Activations

Here `x` is raw output, `sigmoid` is logistic, and `d` starts at zero.

| Field | Decode |
|---|---|
| Opacity | `sigmoid(x)` |
| Global scale | `sigmoid(x - 1) * (scale_max - scale_min) + scale_min` |
| Footprint scale | `clamp((depth/fx) * (sigmoid(x - 1) * (m_max - m_min) + m_min), scale_min, cap)` |
| Rotation | L2-normalized XYZW quaternion |
| Absolute colour | `sigmoid(x)` |
| Residual colour | `clamp(source_rgb + 2 * (sigmoid(x) - 0.5), 0, 1)` |
| Temporal centre | `frame_time + 0.1 * tanh(x)` |
| Linear duration | `ell = sigmoid(x - 1) * (ell_max - 0.02) + 0.02` |
| Log duration | `ell = exp(sigmoid(x - 1) * (ln(ell_max) - ln(0.02)) + ln(0.02))` |
| Duration floor / variance | `ell = max(ell, floor)`; `cov_t = (ell/2)²` |
| Translation coefficient | `tanh(x) * velocity_max / mult^d`, zeroed below the clamp threshold |
| Angular coefficient | `tanh(x) * 2 / mult^d`, with the same dead-zone rule |

Footprint scales ignore `gs_scale_max`; residual colour requires the footprint path's
source-pixel indices. Recipe settings are degrees 4/2, velocity bound 2, per-degree
multiplier 8, motion clamp 1e-4, log duration up to 4000 seconds and duration floor 0.06.
Use the inference configs to preserve the checkpoint's complete decode contract.

## 7. Renderer

`GaussianRenderer4D` evaluates each primitive at query time `tau`, with `delta = tau - t`:

```text
position = mean + sum_d translation_d * delta^(d+1)
rotation = normalize(q * axis_angle(sum_d omega_d * delta^(d+1)))
opacity  = base_opacity * exp(-delta² / (2 * cov_t))
keep     = temporal_weight > 0.05 and opacity > 1e-4
```

The temporal cutoff is about 2.45 standard deviations. Colour is flat RGB.
`3dgs` calls `gsplat.rasterization`; `2dgs` calls `rasterization_2dgs` and additionally
returns normals and distortion. XYZW quaternions are converted to WXYZ for 2DGS.
Each target render is checkpointed under autograd.

### Prefix rendering

The trainer renders each target with only its visible Gaussian prefix:

```python
visible = torch.searchsorted(ts_in, tgt_ts, right=True)
prefix_counts = visible.clamp(min=anchor_frames, max=num_input) * N_pf
```

Causal attention, anchor-only normalization and frame-local decoding make this prefix
independent of later inputs. It matches append-only streaming with keyframe interval 1,
up to floating-point error. Bootstrap targets still see all anchors.

## 8. Bounded scene memory

Every global inter-frame block may retain a fixed-size summary of evicted patch KV.
This token memory is separate from the rendered Gaussian set.

### Write (parameter-free, once per evicted frame)

1. Pool patch KV to `scene_mem_grid²` candidates; exclude camera/register tokens.
2. Compare centred keys against pooled anchors and the previous evicted frame using fp32 cosine similarity.
3. Drop candidates above similarity 0.98. Keep up to `round((1 - novelty) * grid²)`
   least-similar survivors in original order; novelty 0 keeps all candidates.
4. Append to a ring capped at `scene_mem_tokens` slots per block.

Adaptive novelty selection requires batch size 1.

### Read

```text
Y = SDPA(Q, K_ctx, V_ctx) + tanh(g[l,h]) * SDPA(Q, K_mem @ A_k[l], V_mem @ A_v[l])
```

The `(24, 16)` gate is per block/head; register-block rows are unused. Optional 64x64
K/V adapters initialize to identity. Memory has its own softmax; gate zero removes its
contribution exactly.

### Batch and streaming parity

Batch queries read a contiguous slice of the concatenated memory writes:
`[max(0, cum[e] - M), cum[e])`, with `e = clamp(t + 1 - W - A, 0, E)`.
Streaming pools before cache-dtype conversion and selects on eviction to match that path.
Memory is first read after the first `A + W` inputs.

The dense checkpoint uses 4096 slots, a 4x4 grid, novelty 0.5, gate initialization 0.05
and adapters. Its 64-input training windows write at most 384 tokens per block, so the
ring does not wrap during training. Memory requires causal mode and excludes
`causal_keep_specials`; `scene_mem_tokens: 0` disables it.

## 9. Optional modules

These are off in the released training recipe.

| Module | Configuration | Constraint / source |
|---|---|---|
| Render feedback | `feedback_input`, `feedback_p`, ramp settings | Causal, single-scale student/anchor path; `models/aggregator.py` |
| Static bit | `static_bit`, `loss.w_static` | Extra channel sets long duration and zero motion; `models/gaussian/adapter.py` |
| Evicted special tokens | `causal_keep_specials` | Growing cache; incompatible with scene memory; `models/layers/attention.py` |
| Multiscale decode | `multiscale` | Bidirectional only; level-major output cannot use causal prefixes; `models/multiscale.py` |
| Learned fusion | `causalfuse` | Separate trained refinement head; `models/causalfuse.py` |

## 10. Checkpoint decode contract

Training checkpoints contain trainable weights, optimizer/scheduler state, step and a
`contract`. The released inference export contains only weights and contract. Load the
VGGT-Omega backbone and construct its teacher before loading trained weights.

The contract records renderer, anchor-scale source and `DECODE_KEYS`: camera alignment,
Gaussian motion/scale/duration/colour settings, density and scene-memory settings.
`static_bit`, `causal_keep_specials` and `gaussian_stride` are not recorded.

`validate_checkpoint_contract` compares renderer and scale source, then decode keys present
in both metadata and the calling tool. Omitted keys are not validated. `resolve_scene_mem`
checks metadata against state-dict memory parameters. The evaluation/video tools perform
the most complete validation; older drivers validate fewer fields.

## Credits

VGGT-Omega supplies the backbone and heads; stem layers retain the DINOv3 terms.
The Gaussian decode, temporal renderer, density filter and multiscale wrapper derive from
4DGT and FreeTimeGS. The static adapter and student-depth design follow AnySplat.
Rasterization uses gsplat; cache policies follow LingBot-Map; residual colour follows
WorldMirror/NeoVerse; learned fusion follows SplatVoxel.
