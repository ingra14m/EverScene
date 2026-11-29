# Datasets and data preparation

Use the small TUM sample on [Hugging Face](https://huggingface.co/Ingra14m/EverScene) for
the README demos. Full datasets require preparation under each provider's terms.
All paths below are relative to the repository root.

`tools/data/pack_demo.py` is included. Full-corpus converters, prior generators and the
fixed SpatialVID clip list are not included; prepare those inputs in the formats below.

## Overview

| Dataset | Use | Root | Loader under `memento/data/` |
|---|---|---|---|
| Ego-Exo4D, Nymeria, AEA, HOT3D, ADT | Recipe | `data/<corpus>` | `datasets/aria4dgt.py` |
| TUM RGB-D, COP3D, ARKitTrack | Dense step | `data/{tum,cop3d,arkittrack}` | `datasets/aria4dgt.py` |
| DL3DV | Static/GT-pose variants | `data/dl3dv` | `datasets/dl3dv.py` |
| RealEstate10K, ACID | Static variants | `data/re10k`, `data/acid` | `datasets/re10k_acid.py` |
| ADT frame folders | GT-pose variant | `data/adt_frames` | `datasets/adt.py` |
| TUM/DyCheck benchmark | Evaluation | `data/4dgt_eval` | `benchmarks/benchmark_4dgt.py` |
| NVIDIA Dynamic Scenes | Evaluation API | `datasets/nvidia_dynamic_scenes` | `benchmarks/nvidia_dynamic.py` |
| HyperNeRF | Evaluation API | `datasets/hypernerf-v0.1/ex` | `benchmarks/hypernerf.py` |
| DAVIS 2017 | Evaluation API | `datasets/DAVIS` | `benchmarks/davis.py` |
| SpatialVID | Evaluation API / videos | `data/spatialvid` | `benchmarks/spatialvid.py` |

## Expected directory tree

Create only the datasets you use. Put `cache/` on fast local storage on each training node.

```text
data/
  <corpus>/<seq>/                     training sequences
  4dgt_eval/
    tum/<seq>/{transforms.json, images/}
    dycheck/<seq>/<cam>/transforms.json
  dycheck/iphone/<seq>/{camera/, rgb/1x/, covisible/2x/val/, extra.json, metadata.json}
  spatialvid/
    videos/<clip_id>.mp4
    annotations/<clip_id>/{indexes.txt, poses.npy, intrinsics.npy}
cache/
  <corpus>/<seq>_<H>x<W>/
```

## Training data in the aria4dgt layout

Select `name: aria4dgt` in `data.datasets`. The loader reads the posed-video format used
by the public Project Aria preprocessing in [4DGT](https://github.com/facebookresearch/4DGT).

### Sequence layout

```text
<root>/<seq>/
  transforms.json                  per-frame cameras and timestamps
  videos.mp4                       video frame i matches frames[i] in JSON
  depths_v2.mp4 + da2_bboxes.json   optional depth priors
  flows.mp4 + flo_mnorms.json       optional flow priors
  depth_gt/*.npy                   optional ADT ground-truth depth
```

Files may also live under `<seq>/<rig>/<rgb-stream>/`. The loader checks the sequence
root first, then rigs `aria01`, `recording_head`, `recording`, none, `synthetic_video`,
and these stream names in order:

- `camera-rgb-rectified-600-h1000-factory-calib-color_transformed`
- `camera-rgb-rectified-600-h1000-factory-calib-color-transformed-2`
- `camera-rgb-180-h1000-synthetic-image`
- `camera-rgb-rectified-600-h1000`

`sequence_subdir` selects a specific subdirectory. All non-hidden sequence directories
are read unless `sequence_allowlist` or `seq_list` restricts them.

### `transforms.json`

The file contains `{"frames": [...]}`; a bare list is also accepted. Each frame requires:

| Key | Value |
|---|---|
| `fx`, `fy` (or `fl_x`, `fl_y`), `cx`, `cy` | Intrinsics in native pixels |
| `w`, `h` | Native image size |
| `transform_matrix` | 4×4 or 3×4 OpenCV camera-to-world matrix: x right, y down, z forward |
| `timestamp` | Time divided by `loaded_to_seconds`: default 1e9 for nanoseconds, 1.0 for seconds |
| `image_path` | Frame name; only its basename is used |

Timestamps become relative to the first frame. Resizing scales the intrinsics per axis
without cropping. Camera matrices are used as supplied; convert OpenGL/Blender axes first.

### Depth priors

Generate these files yourself; they are not RGB visualizations:

- `depths_v2.mp4`: 8-bit RGB encodes camera-space XYZ, min-max normalized per frame per axis.
- `da2_bboxes.json`: one `[[xmin, ymin, zmin], [xmax, ymax, zmax]]` entry per frame, in metres.

Frames align with `videos.mp4` and `transforms.json`. Unproject predicted depth using the
intrinsics before encoding. The loader reconstructs z-depth, resizes with nearest-neighbour
sampling and treats zero as invalid. Depth used with flow must share the camera-translation
units. The depth loss itself aligns scale and shift per frame.

ADT can instead supply `depth_gt/camera-rgb_<timestamp_ns>.npy`: float16 metric depth at
native resolution. It takes precedence when at least 95% of frames match within 1 ms.
Depth is returned for target frames only. Full encoding: `memento/data/priors/depth_priors.py`.

### Flow priors

- `flows.mp4`: same resolution/frame rate as RGB. Channels 0 and 1 store `(u, v)` divided
  by each frame's maximum L2 norm `s`, then mapped from [−1, 1] to [0, 255]. Channel 2 is unused.
- `flo_mnorms.json`: one scalar `s` per frame, in native pixels. Decode is `uv = c / 255 * 2s - s`.

N or N−1 flow frames are allowed for N poses; missing entries are invalid. The loader
rescales flow to training pixels, estimates its rotation/frame pairing against rigid flow,
and caches the result in `flow.align.json`. Rejected alignment disables that sequence's
flow supervision. Returned values are ego-motion-compensated speed in px/s and a validity
mask. `load_flow` requires depth. Full encoding: `memento/data/priors/flow_priors.py`.

### Monochrome streams (optional)

`mono_targets: true` adds sibling `camera-slam-*` streams as supervision. Each needs its
own JSON/video pair. This is off in the recipe.

### Corpora per recipe stage

The five-corpus mix uses relative weights Ego-Exo4D 0.2, Nymeria 0.3, AEA 0.1, HOT3D 0.1,
ADT 0.1. Aria entries use 512×512 images, 15 fps and 256 windows per sequence visit.

| Step | Config | Corpora | Depth | Flow |
|---|---|---|---|---|
| 1 | `00_init_bidirectional` | Ego-Exo4D | no | no |
| 2 | `01_init_causal` | Five-corpus mix | no | no |
| 3 | `02_init_lifespan` | Five-corpus mix | yes | no |
| 4 | `03_init_density` | Mix; Ego-Exo4D weight 1.0 | yes | no |
| 5 | `04_init_flow` | Mix; Ego-Exo4D 0.6, Nymeria 0.4 | yes | yes |
| 6 | `10_base` | Five-corpus mix | yes | yes |
| 7 | `20_dense` | Mix + TUM, COP3D, ARKitTrack | yes | Aria only |
| 8 | `30_memory` | Five-corpus mix | yes | yes |

Step 7 adds two entries per handheld corpus at `[400, 544]` and `[544, 400]` (H, W), with
weights TUM 0.2, COP3D 0.1 and ARKitTrack 0.2 per entry. Both orientations read every
sequence, resize without cropping and use seconds (`loaded_to_seconds: 1.0`). Mixed shapes
require `batch_size: 1`.

The TUM allowlist excludes benchmark scenes. It is strict: all 33 listed sequences must
exist and be long enough. DyCheck and SpatialVID are not training inputs.

### Sequence length

Sampling uses stride `round(native_fps / fps)`. A sequence needs at least
`num_target + 4` grid frames in `superset` mode, or `num_input + num_target + 4` in
`disjoint` mode: 132 for steps 2–8 and 52 for step 1. Short sequences are skipped.

### Obtaining the data

- **Aria:** obtain [Ego-Exo4D](https://ego-exo4d-data.org/),
  [Nymeria](https://www.projectaria.com/datasets/nymeria/),
  [AEA](https://www.projectaria.com/datasets/aea/),
  [HOT3D](https://facebookresearch.github.io/hot3d/) and
  [ADT](https://www.projectaria.com/datasets/adt/). The public 4DGT scripts
  `tlod/scripts/run_vrs_preprocessing.sh` and `tlod/scripts/video/images_to_videos.py`
  produce rectified cameras/frames and `videos.mp4`. Verify frame order matches the JSON.
- **Handheld:** obtain [TUM RGB-D](https://cvg.cit.tum.de/data/datasets/rgbd-dataset),
  [COP3D](https://github.com/facebookresearch/cop3d) and [ARKitTrack](https://arkittrack.github.io/).
  Convert each sequence to the JSON/video pair above, using OpenCV poses and
  timestamps in seconds. Full-corpus converters are not supplied here.
- **Priors:** generate depth and optical flow with suitable models and encode as above.
  Missing priors do not stop training; those supervision terms are unavailable for that sequence.

To reproduce the small demo from an extracted official TUM `freiburg1_desk` sequence:

```bash
python tools/data/pack_demo.py --sequence_dir /path/to/rgbd_dataset_freiburg1_desk
```

It writes `outputs/release/everscene_demo.zip` with 64 cropped/resized frames, poses,
intrinsics, nanosecond timestamps and source attribution.

### Dataset entry keys

Keys belong inside each `data.datasets` entry. Only defaults written as `data.<field>`
fall back to the enclosing section; entry-only keys such as `cache_root` are invalid there.

| Key | Default | Meaning |
|---|---|---|
| `name`, `root` | required | Loader and dataset root |
| `weight` | 1.0 | Relative sampling weight |
| `samples_per_seq` | 64 | Windows per sequence visit |
| `cache_root` | `/tmp/aria4dgt_frames` | Decoded frame/prior cache |
| `image_shape`, `fps` | `data.image_shape`, `data.fps` | Resolution (H, W), sampling rate |
| `load_depth`, `load_flow` | `data.load_depth`, `data.load_flow` | Prior decoding |
| `loaded_to_seconds`, `relative_time` | 1e9, true | Timestamp divisor; subtract first time |
| `sequence_allowlist`, `seq_list` | none | Strict or non-strict sequence subset |
| `sequence_subdir` | none | Stream subdirectory |
| `mono_targets`, `mono_shape`, `mono_per_stream` | `data.mono_*` | Optional monochrome supervision |
| `exp_jitter`, `exp_jitter_gain`, `exp_jitter_bias`, `exp_jitter_gamma` | `data.exp_jitter*` | Optional input exposure jitter |
| `index_file`, `subsets` | none | DL3DV scene-list cache/filter |
| `max_stride` | `data.max_stride` | Static context stride |
| `stage` | `train` | RealEstate10K/ACID chunk directory |

### Frame and prior cache

RGB is decoded once per sequence into JPEGs. Priors are decoded lazily into sparse float16
memmaps; nearby requested frames are grouped into contiguous decode runs.

```text
<cache_root>/<seq>_<H>x<W>/
  000000.jpg ... .done
  depth.npy, depth.done.npy
  flow.npy, flow.done.npy, flow.valid.npy
  flow.align.json
```

At 512×512, each decoded frame uses 0.5 MiB for depth and 1 MiB for flow, plus JPEG storage.
Workers normally retain up to two visited sequences per dataset entry, but epoch leftovers
can accumulate on node-local disks. Small corpora use per-slot cache directories and can
have multiple copies per node. Leave disk headroom and clear disposable caches between runs.
`imageio-ffmpeg` is required for priors; failed decoding otherwise leaves supervision invalid.

## Other training sets

### DL3DV (`dl3dv`, `dl3dv4d`)

Layout: `<root>/<subset>/<scene>/transforms.json` and `images_4/`.
`dl3dv4d` converts Blender cameras to OpenCV and reads top-level intrinsics.
`index_file` caches relative scene paths; `subsets` restricts scanning. The static loader
uses self-reconstruction; the dynamic loader supplies GT poses and nominal timestamps.

### RealEstate10K and ACID (`re10k`, `acid`)

Use pixelSplat-preprocessed `<root>/<stage>/*.torch` chunks containing JPEG bytes and
cameras. `stage` defaults to `train`; the static trainer uses context-image reconstruction.

### ADT frame folders (`adt`)

Layout: `<root>/<seq>/frames/NNNNNN.png`, `poses.npy` (N, 4, 4 OpenCV camera-to-world),
`intrinsics.npy` (N, 4 or shared 4-vector `[fx, fy, cx, cy]`). Time is `index / fps`.
This is separate from the Aria video layout. No ADT exporter is included.

## Evaluation data

### TUM RGB-D and DyCheck (fixed benchmark clips)

`memento/data/benchmarks/benchmark_4dgt.py` defines the 128-frame windows. The loader reads
source images, not videos, matching the basename of JSON `image_path` entries.

| Flag | Default | Contents |
|---|---|---|
| `--data_root` | `data/4dgt_eval` | `tum/<seq>/`, `dycheck/<seq>/<cam>/` |
| `--dycheck_source_root` | `iphone` | Raw DyCheck images and covisibility masks |
| `--cache_root` | `cache/4dgt_eval` | Evaluation scratch files |

Frame-list order matters: windows are positional slices. Dropping frames during preparation
can shift the benchmark without changing its target count.

#### TUM RGB-D

Prepare these official sequences under `data/4dgt_eval/tum/`:

- `rgbd_dataset_freiburg2_desk_with_person`
- `rgbd_dataset_freiburg3_sitting_halfsphere`
- `rgbd_dataset_freiburg3_walking_halfsphere`

Each needs `transforms.json` and `images/` (or `images -> rgb`). Use the frame schema above,
OpenCV camera-to-world poses, original RGB basenames and timestamps in seconds. Interpolate
translation linearly and rotation with SLERP from `groundtruth.txt`; use the published
intrinsics for the Freiburg camera. A full benchmark converter is not included;
`pack_demo.py` builds a different sequence and is not a benchmark converter.

#### DyCheck iPhone

Download `apple`, `block`, `paper-windmill`, `space-out`, `spin`, `teddy` and `wheel` from
the [DyCheck release](https://hangg7.com/dycheck/). Preserve `camera/`, `rgb/1x/`,
`covisible/2x/val/`, `extra.json` and `metadata.json` for each capture.

Prepare `data/4dgt_eval/dycheck/<capture>/<cam>/transforms.json` for cameras 0–2
(`wheel`: 0–1). Retain raw camera fields; camera-to-world is `[orientation^T | position]`,
`fx = fy = focal_length`, and time is `warp_id / fps` from the metadata. Preserve irregular
time sampling. The converter/downloader is not included.

Pass `--dycheck_source_root data/dycheck/iphone`, or create an `iphone` symlink at the
repository root for tools using the default.

### NVIDIA Dynamic Scenes

Use the Nerfies-format release under `datasets/nvidia_dynamic_scenes/<seq>/`:
`camera/<frame>.json`, `rgb/1x/<frame>.png`, `splits/train.json`, `splits/val.json`,
`scene.json`. Camera JSON uses world-to-camera `orientation`, camera centre `position`,
`focal_length`, `principal_point`, `pixel_aspect_ratio`, `image_size`.
`scene.json.scale` scales camera positions. Sequences missing splits/cameras are skipped.

### HyperNeRF

Under `datasets/hypernerf-v0.1/ex/<capture>/`, provide Nerfies `camera/<id>.json`,
`rgb/2x/<id>.png`, `metadata.json` and `scene.json`. The loader uses camera 0, timestamps
from `time_id` and scaled camera positions. Released images are already rectified.

### DAVIS 2017

Layout: `datasets/DAVIS/JPEGImages/480p/<seq>/*.jpg` and `ImageSets/2017/{train,val}.txt`.
DAVIS has no poses; `load_or_predict_cameras` uses the frozen VGGT-Omega camera head and
caches predictions. This loader is a Python API; no CLI driver is included.

### SpatialVID

| Flag | Default | Contents |
|---|---|---|
| `--sv_video_root` | `data/spatialvid/videos` | `<clip_id>.mp4` |
| `--sv_annotation_root` | `data/spatialvid/annotations` | `<clip_id>/{indexes.txt, poses.npy, intrinsics.npy}` |

`indexes.txt` maps contiguous annotation rows to increasing native frame indices, starting
at frame 0. `poses.npy` is (N, 7) `[tx, ty, tz, qx, qy, qz, qw]`, OpenCV world-to-camera;
`intrinsics.npy` is (N, 4) normalized `[fx, fy, cx, cy]`.

#### Fixed evaluation clips

The reference 12-clip allowlist and canonicalization scripts are not included. For a
custom evaluation, record the exact clip list and deterministic decoded frames; lossy or
colour-space-dependent decoding changes metrics. Use the flat roots above for rendering.

## Pitfalls

- Match timestamp units: Aria/demo defaults are nanoseconds; handheld training entries and
  benchmark JSON use seconds. `render_window --dataset aria4dgt` always divides by 1e9;
  `memento.inference.stream` accepts `--loaded_to_seconds 1.0` for second-based input.
- Supply OpenCV camera-to-world matrices; the Aria loader does not flip or invert axes.
- Check prior logs for `MISSING`, `FAILED`, `REJECTED` or invalid tails: training can continue
  without those supervision terms.
- Keep frame caches on local disk, shared checkpoints on shared storage, and clear caches
  only when their workers are stopped.
