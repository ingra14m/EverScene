# Evaluation

Use `scripts/evaluation/run_streaming.py` for benchmark scores. It shares loaders in
`memento/data/benchmarks/`, metrics in `memento/evaluation/metrics.py` and aggregation in
`memento/evaluation/harness.py`. Run from the repository root with prepared benchmark data,
CUDA, gsplat and both backbone and EverScene checkpoints.

## Running the benchmark

```bash
python scripts/evaluation/run_streaming.py \
  --config configs/inference/dense.yaml \
  --datasets tum --data_root data/4dgt_eval \
  --output outputs/streaming_eval_dense
```

The dense preset enables anchor-scale fitting, disables exposure fitting and scores online
renders only. Use `--datasets tum dycheck` to include DyCheck, `--only desk spin` to select clips,
and `--dycheck_source_root data/dycheck/iphone` for its raw images. A separately trained base
model uses `configs/inference/base.yaml`. Keep decode options consistent with the checkpoint contract.

### Outputs

| File under `--output` | Contents |
|---|---|
| `records.jsonl` | Per-target metadata, mode, timestamp, visible-input count, anchor scope and metrics. |
| `summary.json` | Clip/dataset means, protocol settings, calibration, timing and memory statistics. |
| `stream_log.jsonl` | Per-ingest timing, live/archive primitive counts, KV-cache size and merge telemetry. |

`--save_viz` saves a few target comparisons; `--dump_renders` saves every scored render.
Images reflect exposure correction and PNG8 quantization. Existing output requires
`--overwrite`, which deletes previous results in that directory.

### Comparable runs

Report checkpoint, clips, image grid, target scope, calibration, anchor/window sizes,
merge policy and render mode with every score. `summary.json` records many of these, but
`benchmark_comparable_settings` is not a complete protocol check:

- Square `--image_size`, target caps, disabled/non-AlexNet LPIPS and legacy contract overrides
  are flagged as diagnostic.
- Non-default anchor/window/prefix settings and calibration are recorded but not flagged.
- `--long_clip`, `--full_capture` and `--target_lookahead` are not fully represented in the
  protocol block. Keep these runs in separate directories and record their command lines.

## Main benchmark: TUM and DyCheck

Each clip is a 128-native-frame camera-0 window. Slices below index the sequence's frame list.
The loader can also supply DyCheck held-out-camera targets; their official total is checked
when that scope is loaded.

| Dataset | Clip | Sequence | Window | Held-out cameras | Official targets |
|---|---|---|---|---|---:|
| TUM | desk | `rgbd_dataset_freiburg2_desk_with_person` | `[-256:-128]` | none | 64 |
| TUM | talk | `rgbd_dataset_freiburg3_sitting_halfsphere` | `[0:128]` | none | 64 |
| TUM | rotate | `rgbd_dataset_freiburg3_walking_halfsphere` | `[450:578]` | none | 64 |
| DyCheck | teddy | `teddy` | `[0:128]` | 1, 2 | 253 |
| DyCheck | space-out | `space-out` | `[180:308]` | 1, 2 | 151 |
| DyCheck | block | `block` | `[128:256]` | 1, 2 | 172 |
| DyCheck | apple | `apple` | `[84:212]` | 1, 2 | 148 |
| DyCheck | paper-windmill | `paper-windmill` | `[40:168]` | 1, 2 | 214 |
| DyCheck | spin | `spin` | `[0:128]` | 1, 2 | 249 |
| DyCheck | wheel | `wheel` | `[0:128]` | 1 | 144 |

### Inputs and targets

- Inputs: camera-0 positions `0, 2, ..., 126`, with ground-truth cameras and timestamps.
- Novel-time targets: camera-0 positions `1, 3, ..., 127`; target RGB is hidden from the model.
- Optional novel-view targets: selected held-out-camera frames in `[t_first, t_last)`.
  Each camera uses the same positional slice and rebases timestamps to its own first selected
  frame. DyCheck covisibility masks are resized, quantized and thresholded at 0.985; missing
  masks, including camera 0, mean all pixels are valid.

The streaming CLI scores **camera-0 novel time only**: 64 targets per clip. Its `official`
summary therefore equals `time`, not 4DGT's mixed novel-time/novel-view DyCheck scope.
The DyCheck mean includes seven captures when `wheel` is present; 4DGT's paper uses six.

| Summary scope | Targets |
|---|---|
| `official` | All loaded targets. |
| `time` | Camera-0 odd frames. |
| `view` | Held-out cameras, when loaded. |
| `after_anchor` | Targets at or after the last anchor input; 57 per camera-0 clip. |

Images use float bilinear resize at full field of view, without cropping. The grid is derived
from the 504²-pixel budget rounded down to multiples of 56, then matched at native aspect
ratio on a 16-pixel grid: TUM 400×544, portrait DyCheck 544×400. `--image_size` instead forces
a diagnostic square grid. Timestamps are seconds relative to the window's first frame.

### Causal visibility

A target at `t_j` sees this many inputs:

```text
v(j) = clamp(searchsorted(input_t, t_j, right=True), anchor_frames, num_inputs)
```

With eight anchors and the even/odd split, `v(j) = max(j + 1, 8)`. The anchor is bidirectional:
targets 0–6 precede its final input and have bootstrap lookahead. `after_anchor` excludes them.
`--prefix_quantize N` rounds visibility down before clamping; `--target_lookahead 1` permits
a future input and is diagnostic.

### Online and anytime regimes

| Record mode | State used for rendering |
|---|---|
| `stream_online` | Live state immediately after input `v(j) - 1`; the protocol score. |
| `stream_anytime` | Final merged state, including archived Gaussians; can contain future information. |
| `stream_anytime_replay` | Original emissions archived and truncated to `v(j)`; a causal consistency reference. |

`--anytime_source` selects `off`, `final_state`, `replay` or `both`. The dense preset uses
`off`; the bare CLI defaults to `final_state`. Append-only replay without online polish must
match online renders. Experimental full-fusion produces `stream_online_fullfuse` separately.

### Test-time calibration

Calibration uses anchor input RGB only and is fixed before scoring targets.

| Setting | Operation |
|---|---|
| Anchor scale | Median frozen-teacher anchor depth sets the world unit; camera translations are divided by it. |
| `--anchor_scale_fit` | Search scale multipliers `{0.8, 0.9, 1, 1.15, 1.3, 1.5}`, then neighboring midpoints. Score anchor frames 2–7 using strictly earlier anchor Gaussians; ties favor 1. |
| `--anchor_scale_mult` | Manual multiplier; incompatible with automatic fitting. |
| `--exposure_fit` | Fit a robust per-channel affine correction on the anchor probes; gains are clamped to `[0.5, 2]`. |

Scale curves and exposure coefficients appear in `summary.json`. The released dense preset
uses scale fitting with exposure fitting off; report those settings when comparing results.

## Metrics and aggregation

Metric inputs are `(N, 3, H, W)` tensors in `[0, 1]`.

| Metric | Definition |
|---|---|
| PNG8 preprocessing | Apply `floor(clamp(x, 0, 1) * 255 + 0.5) / 255` to prediction and ground truth. |
| PSNR | `-10 log10(MSE)`, with RGB squared error averaged over valid pixels. |
| SSIM | 11×11 Gaussian window, sigma 1.5, `C1=0.01²`, `C2=0.03²`, zero padding. Average the SSIM map over valid pixels; do not mask image inputs. |
| LPIPS | v0.1 AlexNet by default, with inputs mapped to `[-1, 1]`; invalid pixels are zeroed in both images. VGG is optional. |

PSNR/SSIM with an empty mask are NaN. `summarize` averages targets per clip, then clips equally
per dataset; non-finite clip means are skipped. Avg-2 averages the TUM and DyCheck dataset means
equally. It returns:

```text
clip_means[mode]["dataset/clip"][scope]
dataset_means[mode][dataset][scope]
avg2[mode]
```

Dataset means and Avg-2 are defined only for TUM/DyCheck; other datasets receive clip means.
Avg-2 requires `psnr` and the bare `lpips` record key, even if `lpips_alex` is also present.
Do not mix different LPIPS input ranges, networks, masks, target scopes or image grids.

## Longer and in-the-wild sets

At eight anchors, window 56 and 64 inputs, no prediction reads scene memory. Use longer
streams to test memory or persistence:

- `--long_clip N`: `N` inputs from `2N` raw frames, starting at the benchmark window and
  shifted back only if needed to fit the capture.
- `--full_capture N`: the complete capture, capped at `N` raw frames.

Both retain even inputs/odd targets and are outside the fixed benchmark protocol.
Other loaders return the same `BenchmarkClipBatch` structure:

| Loader under `memento/data/benchmarks/` | Use |
|---|---|
| `nvidia_dynamic.py` | `task="view"`: camera-0 inputs and simultaneous held-out cameras. `task="time"`: camera-0 even/odd split. Static input cameras provide no parallax. |
| `hypernerf.py` | Camera-0 even/odd split on v0.1 captures; supports longer even-length windows. |
| `davis.py` | No measured cameras; `predict_cameras` uses the frozen VGGT-Omega head. A generalization check, not a camera-matched benchmark. |

Report each set's unweighted mean of clip means, with its task and window length.

## SpatialVID subset

The loader `memento/data/benchmarks/spatialvid.py` reads the pose-supported video prefix,
trims it to even length and splits native even/odd frames. It interpolates camera centres,
intrinsics and rotations (SLERP) onto native timestamps. Interpolated targets are marked
`camera_interpolated`. The full-FOV grid is 352×640 for 720×1280 video.

Use the same prefix policy across methods: `max_raw_frames=128` for the capped set or `0`
for natural length. Floor to a multiple of eight only for methods that require it. Average
per-clip metrics equally; a target-weighted average is a separate statistic.

The reference 12-clip list and baseline adapters are not included. Choose and record your clip
IDs and prefix lengths rather than claiming reproduction of that subset.

## Scoring this model on other sets

Use `evaluate_clip_stream` from `scripts/evaluation/run_streaming.py` with a
`BenchmarkClipBatch` from the appropriate loader. It accepts the input/target cameras,
images, masks and metadata and returns per-frame records plus system statistics.
Build arguments with `build_parser().parse_args(["--config", "configs/inference/dense.yaml"])`
to retain the checkpoint's decode settings. Model construction is handled by `_load_model`
in `memento/evaluation/harness.py`; the streaming evaluator's main function is the complete
reference for setup, LPIPS networks and output handling.

## Scoring a new method

1. Load clips with the shared loader. For camera-0-only evaluation, select the first view and
   set `expected_targets=64` before calling `load_benchmark_clip`.
2. Render target `j` using only inputs `[:v(j)]` for causal comparisons; label full-clip methods
   as offline.
3. Resample predictions to the scoring grid with `to_scoring_grid` from
   `memento/evaluation/viz.py`. Keep ground truth on the loader's grid.
4. Apply `png8`, then `frame_psnr`, `frame_ssim` and `frame_lpips` with the target masks.
5. Combine `target_meta[j]` with `mode`, `after_anchor`, `psnr`, `ssim`, `lpips` and optional
   network-specific LPIPS keys, then call `summarize(records)`.

`dump_scored_renders` writes scored PNG8 tensors to `renders/`, `gt/` and `compare/`.
The optional result collector has a narrower camera-0-only contract documented in
[baselines/README.md](../baselines/README.md#result-collection).

## Baselines

The included adapter is Shape-of-Motion; other adapters are absent. Setup and the adapted
protocol are in [baselines/README.md](../baselines/README.md).
