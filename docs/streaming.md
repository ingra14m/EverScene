# Streaming inference

Use the evaluation/video tools with `configs/inference/dense.yaml` for the released model.
Both require the VGGT-Omega backbone and `checkpoints/everscene_dense.pt`.

| Tool | Input | Purpose |
|---|---|---|
| `scripts/evaluation/run_streaming.py` | Prepared TUM/DyCheck clips | Benchmark scores and merge policies |
| `scripts/inference/render_videos.py` | Posed videos, benchmark or SpatialVID clips | Replay and frozen-time orbit videos |
| `python -m memento.inference.stream` | One posed video | Minimal streaming loop; limited checkpoint validation |
| `python -m memento.inference.render_window` | ADT or posed-video window | Offline rendering with default decode settings |

## Inference configs

Run from the repository root in the CUDA environment described in the README:

```bash
python scripts/evaluation/run_streaming.py --config configs/inference/dense.yaml
python scripts/inference/render_videos.py --config configs/inference/dense.yaml \
  --source benchmark --output outputs/demo_videos_dense
```

The dense config enables anchor-scale fitting and disables exposure fitting. The base
config requires a separately trained `checkpoints/memento_base.pt` (`10_base`, step 16000).
The released dense file has no optimizer state and cannot resume training.

YAML keys use CLI names without `--`. CLI options override YAML values; booleans accept
`--no-<name>`. Paths resolve against the working directory. Unknown keys are rejected.

## Concepts

### One frame at a time

1. Encode the first `A = 8` anchors jointly and pin their KV.
2. Fix world scale from anchor teacher depth. Evaluation/video tools also align cameras
   to the mean anchor frame; the basic stream driver does not.
3. Encode each later frame against cached context, decode its Gaussians and integrate them.

The encoder/cache use bf16 autocast where supported, otherwise fp16; heads, decode and
rendering use fp32. The model was trained on approximately 15 fps inputs.

### KV cache

Each inter-frame block retains anchors plus at most `W - 1` past frames. The current
frame fills the last window slot. Defaults are `--window 56` and `--keyframe_interval 1`.

- Base training uses windows [16, 56]; the final dense stage uses [8, 40]. `--window 40`
  stays within that final stage's range; the benchmark uses 56.
- Non-keyframes attend without appending KV. Intervals above 1 change the context and
  break batch-causal equivalence; the video tool requires 1.
- `--keep_specials` retains evicted camera/register tokens indefinitely. It must match
  training, grows with the stream and cannot be combined with scene memory.

### Scene-memory ring

The dense model pools evicted patch KV to 4x4 grids, selects novel tokens and retains
4096 slots per global block. `--scene_mem_tokens`, `--scene_mem_grid` and
`--scene_mem_novelty` default to -1, resolving from the checkpoint.

Memory is first read after the first `A + W` inputs: at input 65 for A=8, W=56.
The 64-input benchmark therefore does not exercise memory reads. Use `--long_clip N`
for a longer evaluation and report memory occupancy.

### Per-frame Gaussian emission

The base model keeps 64 Gaussians per 16x16 patch; dense keeps all 256. At 400x544 this
is 54,400 or 217,600 primitives per input. Each has colour, scale, temporal centre,
lifespan and polynomial motion. Emissions have a fixed per-frame count in frame-major
order, allowing causal prefix slices.

### Scene maintenance

| Policy | Tool | Behavior |
|---|---|---|
| `none` | Both drivers | Append all emissions unchanged; matches training; storage grows with inputs |
| `maintain` | Basic stream driver | Gate unexplained pixels on arrival, refresh, append and prune |
| `hybrid` | Evaluation | Recent-frame hot buffer over a persistent map with evidence-gated renewal |
| `trackfuse` | Evaluation | Hot buffer plus tracks matched by projected position, depth, colour and scale; update motion by least squares |
| `prune` | Evaluation | Track-fusion map with association disabled |
| `causalfuse` | Evaluation | Experimental learned refinement; requires a separate `--refine_head` checkpoint |

For `hybrid`, each input updates the hot buffer and supplies a map error/depth render.
Confirmed near-static map entries are renewed; contradicted entries are archived.
When a frame leaves the hot buffer, only proposals at unexplained pixels enter the map,
with lifespan standard deviation at least `--entry_sigma_floor` (2 s).

Renders composite hot over map on a white background. Map capacity is `--max_live`
(4,000,000); the hot buffer is additional. Sixteen dense frames at 400x544 hold
3,481,600 primitives. CPU expiry/replay archives also grow with stream length.

### GaussianSetManager options

Errors are mean absolute RGB differences in [0,1], sampled with a 3x3 minimum.
Distances use anchor-normalized world units. The table gives manager defaults;
CLI overrides are noted.

| Option | Default | Effect |
|---|---|---|
| `max_live` | 4,000,000 | Keep the strongest live primitives after expiry; budget removals are not archived |
| `opacity_floor` | 1e-3 | Drop dead proposals on append |
| `refresh_err_thresh` | 0.10 | Confirm visible, unoccluded, near-static entries below this error |
| `refresh_speed_thresh` | 0.05 | Near-static linear-speed threshold |
| `expiry_sigma` | 2.45 | Expire after `now - t > expiry_sigma * sigma_t` |
| `archive` | true | Move expired entries to CPU; basic driver supports `--no_archive` |
| `renew_mult` | 1.0 | Lifespan multiplier per confirmation; evaluation default is 2.0 |
| `renew_cap` | 600 s | Maximum renewed lifespan standard deviation |
| `renew_zero_motion` | true | Zero renewed entries' motion polynomials |
| `refresh_disp_cap` | 0.1 | Reject confirmation after excessive polynomial displacement |
| `occl_margin` | 0.1 | Relative depth margin for occlusion; requires a depth map |
| `demote_floor` | 0.3 s | Floor when an unconfirmed entry loses a renewal step; 0 disables |
| `contradict_err_thresh` | 0 | Archive contradicted near-static entries; evaluation default is 0.35 |
| `contradict_warmup` | 5 | Refresh calls before contradiction/supersession |
| `color_ema` | 0 | Update confirmed colours; basic driver only |
| `renew_probation` | 0 | Confirmations required before renewal; basic driver only |
| `demote_drop` | false | Archive on reaching the demotion floor; basic driver only |
| `supersede_err_thresh` | 0 | Replace unconfirmed front-surface entries; requires depth |

`integrate` runs refresh, append and prune. The hybrid path calls them separately.
Not every manager option has a CLI flag. The basic driver supplies no depth map, so
occlusion handling and its exposed supersession flag are inactive there.

### Online and anytime rendering

| `--anytime_source` | Additional output after the stream ends |
|---|---|
| `off` | None; online targets only |
| `final_state` | `stream_anytime`: final merged state, including later emissions and archive |
| `replay` | `stream_anytime_replay`: original emissions clipped to each target's causal prefix |
| `both` | Both modes |

The bare evaluation CLI defaults to `final_state`; the dense config uses `off`.
Final-state past-time rendering is not causal. Replay stores fp32 emissions on CPU
before merging and grows linearly. Under `merge none` without online polish, replay
and online PSNR must agree within 1e-4 dB (1e-3 for 2DGS). Other merge policies use
replay as a separate reference. Online polish skips this assertion.

## Checkpoints and the decode contract

Load backbone, construct frozen teacher, then load trained weights. Decode settings
must match training; the contract records renderer, scale source and decode keys.

| Validation | Evaluation / video tools | Basic stream driver | Offline window driver |
|---|---|---|---|
| Renderer and scale source | Yes | Yes | Yes |
| Decode options | Supplied keys, including camera alignment and pixel colour | Excludes alignment and pixel colour | No |
| Trainable parameter set | Exact match | Non-strict load | Non-strict load |

Only keys supplied by the tool and recorded in metadata are compared. Adapter presence
comes from the state dict. Checkpoints without metadata default to 3DGS/teacher scale;
`--allow_legacy_contract_override` applies only to those legacy files.

### Decode flags for the recipe checkpoints

Prefer the configs over assembling flags manually.

| Setting | Base | Dense |
|---|---|---|
| Renderer / scale source / camera alignment | 2DGS / teacher / on | Same |
| `magic_num`, patch, coverage | 64, 16, 2 | 256, 16, 2 |
| `pixel_color` | Off | On |
| Motion degrees / velocity bound | 4, 2 / 2.0 | Same |
| Motion decay multiplier / clamp | 8 / 1e-4 | Same |
| Footprint scale multiplier / cap / floor | [0.25, 8] / 0.12 / 0.001 | Same |
| Duration | Log-space, maximum 4000, floor 0.06 | Same |
| Scene-memory slots / grid / novelty | Disabled | 4096 / 4 / 0.5 |

## Full pipeline: `scripts/evaluation/run_streaming.py`

The benchmark uses 64 even frames as inputs and 64 odd frames as held-out targets.
Prepare the data before running; the small demo ZIP is not the benchmark.

```bash
python scripts/evaluation/run_streaming.py \
  --config configs/inference/dense.yaml \
  --data_root data/4dgt_eval --dycheck_source_root data/dycheck/iphone \
  --merge hybrid --anytime_source both --output outputs/streaming_dense_hybrid
```

`--datasets` and `--only` select clips. Use distinct output directories and add
`--overwrite` to replace an existing run. Full protocol and metrics: [evaluation.md](evaluation.md).

### Streaming and merge options

| Flags | Purpose |
|---|---|
| `--anchor_frames`, `--window`, `--keyframe_interval` | Encoder context; defaults 8, 56, 1 |
| `--hot_frames` | Recent-frame buffer length; default 16 |
| `--spawn_err_thresh`, `--spawn_alpha_thresh` | Admit unexplained pixels; defaults 0.08, 0.5 |
| `--no_exposure_align` | Disable exposure alignment for merge gating |
| `--micro_opt_iters`, `--micro_opt_lr`, `--micro_opt_views`, `--micro_opt_means_lr`, `--grad_spawn_topq` | Hybrid map refinement; off by default |
| `--anchor_native_online` | Use original anchor emissions for bootstrap targets |
| `--online_polish_iters`, `--online_polish_frames`, `--online_polish_views`, `--online_polish_lr` | Refine recent colours/opacities using ingested inputs; off by default |
| `--online_floor diffuse` | Fill white holes with low-frequency colour; may break replay equality |
| `--trackfuse_*`, `--consolidate_*` | Track association and optional consolidation |
| `--refine_head`, `--refine_backbone`, `--fuse_gate_views`, `--fuse_gate_err`, `--online_render`, `--fullfuse_online` | Learned-fusion settings |

Manager thresholds use the flags named above; `--help` lists all defaults.

### Outputs

- `records.jsonl`: per-target metrics.
- `summary.json`: aggregates, protocol and per-clip timing/memory.
- `stream_log.jsonl`: ingest timing, set sizes, KV bytes and merge counters.
- `--save_viz` / `--dump_renders`: comparison images / rendered targets.
- `--dump_demo_frames`: input-view and target renders on the native frame grid;
  input reconstructions are not scored. `--demo_frame_root` changes their root.

## Basic driver: `python -m memento.inference.stream`

This driver reads `videos.mp4` and `transforms.json`, predicts each incoming view from
the past-only set, then integrates the frame. Its `psnr_pred` is not a benchmark score.
It does not align cameras or validate pixel-colour settings, so use the evaluation/video
tools for quality checks of recipe checkpoints.

| Flag | Default | Meaning |
|---|---|---|
| `--checkpoint`, `--head_checkpoint` | See `--help` | Backbone and trained weights |
| `--seq_dir` | Required | Direct video/transform directory or resolvable Aria sequence |
| `--direct_view_dir` | Off | Bypass sequence resolution |
| `--loaded_to_seconds` | 1e9 | Timestamp divisor; use 1 for seconds |
| `--image_size` | 512 | Square input resolution |
| `--fps`, `--start_frame`, `--num_frames` | 15, 0, 128 | Sampling grid, start grid index and count |
| `--cache_root` | `/tmp/aria4dgt_stream` | Decode cache; use separate roots for sequences with identical final directory names |
| `--merge` | `none` | `none` or `maintain` |

Decode defaults differ from the recipe; spell out matching duration, density, motion
and scale flags. Residual-colour checkpoints additionally require `--pixel_color`.

### Outputs

Under `--out` (default `outputs/stream_demo`): appended `stream_log.jsonl`, comparisons
`frame_NNNNN.png` every `--viz_every` frames, and console mean prediction PSNR.
Logs include live/archive counts and `mem_tokens` for scene-memory checkpoints.

### The loop in code

```python
encoder = StreamingEncoder(model.aggregator, window=56, keyframe_interval=1)
outputs, patch_start = encoder.init_anchor(anchor_images)
# Decode anchor outputs and initialize the Gaussian set.
outputs, patch_start, is_keyframe = encoder.step(next_image)
# Decode the new frame, integrate its Gaussians, then render query views.
```

The predictor takes camera-to-world poses, pixel intrinsics and timestamps in seconds.
Normalize camera frame/scale before decoding; pass source RGB for residual colour.
`manager.snapshot(include_archive=True)` returns the renderable set.

## Offline window rendering: `python -m memento.inference.render_window`

This tool encodes one ADT (`--dataset adt`) or posed-video (`--dataset aria4dgt`) window
bidirectionally. It exposes motion degrees, Gaussian stride, student-head selection and
renderer, but leaves other decode values at defaults. It is unsuitable for recipe
checkpoints; use the video/evaluation tools instead.

Window controls are `--num_input`, `--image_size`, `--window_sec`, `--render_window_sec`,
`--fps`, `--render_stride` and `--anchor_frames`. Outputs under `--out` are comparison
frames and `nvs.mp4` when OpenCV supports video writing.

## Demo videos: `scripts/inference/render_videos.py`

`replay.mp4` follows the input trajectory with interpolated novel views;
`freeze_spiral.mp4` inserts camera orbits at fixed scene times. Each scene is encoded once.
Rendering uses causal prefixes, clamped to the full anchor block during bootstrap.
The tool requires `merge none` and keyframe interval 1, and rejects target lookahead
and prefix quantization.

```bash
python scripts/inference/render_videos.py --config configs/inference/dense.yaml \
  --source aria --aria_clip demo=data/demo/tum_desk@0 \
  --aria_pool_frames 24 --aria_input_frames 12 --image_size 128 \
  --aria_display_rotation none --spiral_window 8 --spiral_seconds 0.5 \
  --output outputs/demo/pretrained
```

| Source | Input and controls |
|---|---|
| `benchmark` | Prepared TUM/DyCheck clips; `--datasets`, `--only`, `--data_root`, `--dycheck_source_root` |
| `spatialvid` | `<clip_id>.mp4` and matching annotations; `--sv_video_root`, `--sv_annotation_root`, `--sv_max_raw_frames`, `--sv_decode_chunk` |
| `aria` | Repeatable `--aria_clip LABEL=VIEW_DIR@NATIVE_START`; `videos.mp4` + `transforms.json`; pool/input counts, target fps, sampling mode and display rotation |

Aria defaults: 128 pool frames, 64 inputs, 15 fps target grid, `training` sampling,
clockwise display rotation and image size 512. Use `--aria_display_rotation none` for
unrotated input. `--aria_sampling dense` changes input sampling; `--aria_cache_root`
controls decoded-frame storage.

Orbit/video controls: `--freeze_fraction` or ordered `--freeze_fractions`,
`--spiral_seconds`, `--spiral_window`, `--spiral_radii X Y Z`, `--spiral_rotations`,
`--targets_per_input_gap`, `--video_crf` and `--video_preset`.
`--resume` skips verified matching scenes; `--overwrite` replaces them;
`--continue_on_error` continues after failed scenes; `--dry_run` lists inputs without a model.

Outputs per `<dataset>/<scene>`: both MP4s, `poster.png`, `query_path.npz` and
`manifest.json` with settings, source metadata, hashes and timings. Failures write
`failure.json`; top-level `summary.json` lists completed and failed scenes.

## Practical notes

- Streaming/batch equality is subject to floating-point error; see [validation.md](validation.md).
- `merge none` grows on the GPU. Maintained maps bound live storage; archives still grow.
- Streams must exceed `A + W` inputs to measure scene-memory reads.

## Credits

Cache skip-append follows LingBot-Map, map refinement follows 3DGStream and learned
fusion follows SplatVoxel. Component credits are retained in the source and architecture reference.
