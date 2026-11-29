# EverScene: Streaming Video into Renderable 4D Memory

**Remember the scene. Revisit the moment.**

EverScene turns posed monocular video into a persistent **4D Gaussian memory** for
novel-view rendering. It combines a causal [VGGT-Omega](https://github.com/facebookresearch/vggt-omega)
encoder with a dynamic Gaussian head. Inputs are RGB frames, camera poses, intrinsics and timestamps.

Pretrained weights and demo data: [Hugging Face](https://huggingface.co/Ingra14m/EverScene).

## Setup

### Environment

Requires an NVIDIA GPU and a CUDA toolkit matching PyTorch for gsplat compilation.
Video tools use FFmpeg 5+ or the bundled `imageio-ffmpeg` binary.

```bash
git clone https://github.com/ingra14m/Memento.git EverScene
cd EverScene

conda create -n everscene python=3.12
conda activate everscene
pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
pip install -e .
pip install -U huggingface_hub
```

Run all commands from the repository root.

### Checkpoints

Request access to [VGGT-Omega](https://huggingface.co/facebook/VGGT-Omega), then download
both the backbone and the [EverScene dense weights](https://huggingface.co/Ingra14m/EverScene):

```bash
hf auth login
hf download facebook/VGGT-Omega vggt_omega_1b_512.pt --local-dir checkpoints
hf download Ingra14m/EverScene everscene_dense.pt --local-dir checkpoints
```

## Inference

Download the 64-frame [TUM RGB-D](https://cvg.cit.tum.de/data/datasets/rgbd-dataset) sample
and render with the pretrained checkpoint:

```bash
hf download Ingra14m/EverScene everscene_demo.zip --local-dir .
python -m zipfile -e everscene_demo.zip data

python scripts/inference/render_videos.py \
  --config configs/inference/dense.yaml --source aria \
  --aria_clip tum_desk=data/demo/tum_desk@0 --image_size 128 \
  --aria_pool_frames 24 --aria_input_frames 12 --aria_display_rotation none \
  --anchor_frames 8 --window 56 \
  --spiral_window 8 --spiral_seconds 0.5 --targets_per_input_gap 2 \
  --output outputs/demo/pretrained
```

Outputs: `replay.mp4`, `freeze_spiral.mp4` and `manifest.json` in
`outputs/demo/pretrained/aria/tum_desk/`. Add `--overwrite` to rerun.

For your own video, use `--aria_clip my_clip=/path/to/sequence@0`, where `@0` is the
starting frame. The directory must contain `videos.mp4` and `transforms.json`:

```json
{"frames": [{
  "fx": 500.0, "fy": 500.0, "cx": 320.0, "cy": 240.0,
  "w": 640, "h": 480, "image_path": "000000.png", "timestamp": 0,
  "transform_matrix": [[1,0,0,0], [0,1,0,0], [0,0,1,0], [0,0,0,1]]
}]}
```

Add one entry per video frame, in order, with pixel intrinsics, timestamps in nanoseconds
and an OpenCV camera-to-world matrix (x right, y down, z forward). Use your actual camera
values. The command needs 24 frames on a 15 fps grid (48 native frames at 30 fps).
`--source aria` selects this format for any camera; increase `--image_size` for higher resolution.

## Train

### Demo

Using the sample and backbone downloaded above, run three training updates on one GPU,
then render from the saved checkpoint:

```bash
NPROC_PER_NODE=1 bash scripts/training/train.sh configs/training/demo.yaml
python scripts/inference/render_videos.py --config configs/inference/demo.yaml
```

The checkpoint is saved to `outputs/demo/training/ckpt/latest.pt`; videos go to
`outputs/demo/inference/aria/tum_desk/`. Training resumes automatically; move
`outputs/demo/training/` aside to restart. This is an execution check, not a converged model.

### Full training

Place sequences under `data/<corpus>/<sequence>/` using the video and camera format above.
Set each config's `data.datasets` roots and `cache_root` paths to your data; keep
`outputs/` on shared storage. Match each entry's `loaded_to_seconds`: 1e9 for
nanoseconds, 1.0 for the handheld recipe's seconds. The recipe uses 80 GB GPUs with batch size 1 per GPU.
Full dataset preparation and depth/flow prior encodings are in [docs/data.md](docs/data.md).
Run the steps below in order.

| Step | Config in `configs/training/` | GPUs | Stop at step |
|---|---|---:|---:|
| 1 | `00_init_bidirectional.yaml` | 32 | 78000 |
| 2 | `01_init_causal.yaml` | 32 | 22000 |
| 3 | `02_init_lifespan.yaml` | 32 | 4000 |
| 4 | `03_init_density.yaml` | 32 | 8000 |
| 5 | `04_init_flow.yaml` | 64 | 10000 |
| 6 | `10_base.yaml` | 32 | 16000 |
| 7 | `20_dense.yaml` | 32 | 19500 |
| 8 | `30_memory.yaml` | 32 | 22500 |

Run on every node, setting `r` to its rank and `MASTER` to the address of node 0.
Replace the config for each step; use `NNODES=8` for step 5.

```bash
NNODES=4 NPROC_PER_NODE=8 NODE_RANK=$r MASTER_ADDR=$MASTER \
  bash scripts/training/train.sh configs/training/00_init_bidirectional.yaml
```

Stop each run after its listed checkpoint is saved (for example, `step_078000.pt`).
Keep `optim.max_steps` unchanged: it controls the learning-rate schedule.

Before **step 7**, prepare the dense checkpoint once on shared storage:

```bash
python scripts/training/reset_color_projection.py \
  outputs/recipe/10_base/ckpt/step_016000.pt \
  outputs/recipe/20_dense/ckpt/latest.pt
```

Before **step 8**, copy the previous checkpoint:

```bash
mkdir -p outputs/recipe/30_memory/ckpt
cp outputs/recipe/20_dense/ckpt/step_019500.pt outputs/recipe/30_memory/ckpt/latest.pt
```

Steps 2–6 load their parent checkpoint through the config's `warmstart_from`.
Steps 7–8 resume from the prepared `latest.pt`. Keep these full training checkpoints
for continuation; the downloaded dense checkpoint contains inference weights only.

## Evaluation

Prepare the TUM sequences under `data/4dgt_eval/tum/<sequence>/`, each containing
`transforms.json` and `images/`. See [benchmark data preparation](docs/data.md#tum-rgb-d)
for the camera format and required sequences, then run:

```bash
python scripts/evaluation/run_streaming.py \
  --config configs/inference/dense.yaml \
  --datasets tum --data_root data/4dgt_eval \
  --output outputs/streaming_eval_dense
```

Reports PSNR, SSIM and LPIPS to `outputs/streaming_eval_dense/` using 64 input and
64 held-out frames per clip. The demo ZIP is not the benchmark; full benchmark converters
are not included.

## Validation

```bash
python tests/validate_causal_streaming.py
# Include real-weight GPU checks.
python tests/validate_causal_streaming.py --base_ckpt checkpoints/vggt_omega_1b_512.pt
```

## Acknowledgments

Built on [VGGT-Omega](https://github.com/facebookresearch/vggt-omega), with temporal
Gaussian parameterization from [FreeTimeGS](https://zju3dv.github.io/freetimegs/).

## Citation

Please cite the upstream work:

```
@misc{wang2026vggtomega,
      title={VGGT-$\Omega$},
      author={Jianyuan Wang and Minghao Chen and Shangzhan Zhang and Nikita Karaev and Johannes Schönberger and Patrick Labatut and Piotr Bojanowski and David Novotny and Andrea Vedaldi and Christian Rupprecht},
      year={2026},
      eprint={2605.15195},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2605.15195},
}

@inproceedings{wang2025freetimegs,
      title={{FreeTimeGS}: Free {G}aussian Primitives at Anytime Anywhere for Dynamic Scene Reconstruction},
      author={Wang, Yifan and Yang, Peishan and Xu, Zhen and Sun, Jiaming and Zhang, Zhanhua and Chen, Yong and Bao, Hujun and Peng, Sida and Zhou, Xiaowei},
      booktitle={IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
      year={2025}
}
```

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
