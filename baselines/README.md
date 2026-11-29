# Baselines

Included: the Shape-of-Motion adapter, setup/download helpers, `bench_utils.py` and
`collect_results.py`. The 4DGT, AnySplat, CUT3R, DGGT, FSM, MoVieS, NeoVerse, NoPo4D and
StreamSplat adapters are absent. `run_all.sh` depends on those missing adapters.

Run commands from the repository root. Third-party source, weights and datasets are not bundled.

## Setup

### Shape-of-Motion

```bash
git clone --recurse-submodules https://github.com/vye16/shape-of-motion third_party/shape-of-motion
```

Install its upstream environment and BootsTAPIR checkpoint. TAPIR preprocessing, fitting and
rendering require CUDA. The compatibility wrapper supports gsplat 1.4/1.5 and uses NumPy and
scikit-learn when cuML/CuPy are unavailable.

### Other setup helpers

These helpers remain available for obtaining upstream assets; they do not install the missing adapters.

| Script under `baselines/setup/` | Purpose |
|---|---|
| `clone_baselines.sh [destination]` | Clone NoPo4D and fast-spatial-mem. |
| `download_weights.sh [names...]` | Fetch `movies`, `nopo4d`, `nopo4d_cfg`, `neoverse`, `fsm`, `dggt`; no arguments fetches all. |
| `download_anysplat.sh` | Fetch the AnySplat snapshot; `PYTHON` selects its interpreter. |
| `download_cut3r.sh` | Fetch and verify the CUT3R checkpoint. |
| `convert_dinov2_reg4_weights.py` | Convert the HF DINOv2 release into StreamSplat's expected backbone file. |

`download_weights.sh` skips nonempty files without checksum verification. Remove incomplete
downloads before retrying. Each upstream project supplies its own environment and license terms.

## Shape-of-Motion (adapted baseline)

This adapter fits the 64 even camera-0 frames of each 128-frame clip with ground-truth cameras
and all-foreground masks. It renders odd times by linear interpolation of the learned motion
bases; the final time is extrapolated. Results are an adapted novel-time baseline, not the
native Shape-of-Motion protocol.

It covers TUM `desk`, `talk`, `rotate` and DyCheck `teddy`, `space-out`, `block`, `apple`,
`paper-windmill`, `spin`. It scores PSNR and LPIPS at the reference 56-pixel grid
(e.g. 392×560 on TUM), which differs from EverScene's 16-pixel scoring grid.

Prepare:

- TUM transforms/RGB under `data/4dgt_eval/tum/<sequence>/` and DyCheck transforms under
  `data/4dgt_eval/dycheck/<sequence>/0/`.
- Raw DyCheck `<sequence>/{rgb,depth}/1x/` under `data/dycheck/iphone/`.
- TUM metric depth under `<tum-depth-root>/<sequence>/depths_gt/<RGB stem>.npz`, with array
  key `dpt`, `depth` or `depths`; alternatively pass `--tum_depth_manifest`.

```bash
# 1. Stage even-only input frames.
python baselines/shape_of_motion/stage.py \
  --data_root data/4dgt_eval --dycheck_source_root data/dycheck/iphone \
  --tum_depth_root /path/to/tum-depth --output outputs/shape_of_motion_stage

# 2. Compute TAPIR tracks.
python baselines/shape_of_motion/preprocess_tapir.py \
  --stage_root outputs/shape_of_motion_stage \
  --checkpoint /path/to/bootstapir_checkpoint_v2.pt

# 3. Fit each clip.
for clip in tum/desk tum/talk tum/rotate dycheck/teddy dycheck/space-out \
            dycheck/block dycheck/apple dycheck/paper-windmill dycheck/spin; do
  PYTHONPATH=third_party/shape-of-motion \
  python baselines/shape_of_motion/train.py \
    --work-dir outputs/shape_of_motion_work/$clip \
    data:custom --data.data-dir outputs/shape_of_motion_stage/$clip
done

# 4. Score odd-frame targets.
python baselines/shape_of_motion/evaluate.py \
  --stage_root outputs/shape_of_motion_stage \
  --work_root outputs/shape_of_motion_work \
  --output outputs/shape_of_motion_noveltime
```

Steps 1, 2 and 4 accept `--datasets tum dycheck` and `--only <clip> ...`.
The training wrapper enforces 140,000 foreground Gaussians, no background Gaussians,
10 motion bases, 500 epochs and batch size 8 (4,000 updates). It checks input completeness,
recipe and work-directory identity, and resumes at epoch boundaries. Odd RGB frames are never
used in preprocessing or fitting. `--allow_missing_depth` produces staging data that cannot train.

Evaluation requires a complete matching 500-epoch checkpoint. It writes `records.jsonl`,
`summary.json` and `viz/*.png`; LPIPS defaults to AlexNet (`--lpips_net vgg` selects VGG).

## Result collection

```bash
python baselines/collect_results.py
python baselines/collect_results.py --latex
```

The collector reads `outputs/streaming_eval/records.jsonl` and the baseline paths in its
`SOURCES` list. For dense results, evaluate with `--output outputs/streaming_eval` or adjust
that list. Missing methods are shown as empty rows; partial runs show their clip count.

Records must contain camera-0 novel-time targets. The collector keeps absent or `stream_online`
`mode` values and absent or `time` scopes, groups by clip, then averages clips equally within
TUM/DyCheck and the two dataset means equally. It does not filter `kind` or infer dataset labels
from metadata. Shape-of-Motion results have their own summary and are not in `SOURCES` by default.

## SpatialVID

The SpatialVID adapters and fixed clip list are not included. The shared loader is
`memento/data/benchmarks/spatialvid.py`; its protocol is described in
[Evaluation](../docs/evaluation.md#spatialvid-subset).

## Tests

```bash
python tests/baselines/test_shape_of_motion.py
```

This CPU test needs scikit-learn. Other baseline tests require the missing adapters;
see [Validation](../docs/validation.md#baseline-adapter-tests-testsbaselines).

## Licences

Repository additions are covered by [LICENSE](../LICENSE). Upstream code and model weights
retain their own terms. Shape-of-Motion uses MIT; BootsTAPIR terms are supplied by TAPNet.
