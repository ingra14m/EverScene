"""Single-window inference demo: load a trained dynamic-4D NVS head, build 4D Gaussians
from a few input frames of an ADT (or aria4dgt) sequence, and render the camera trajectory
at each frame's timestamp -> a novel-view-synthesis video of the dynamic scene.

    python -m memento.inference.render_window --checkpoint <base.pt> --head_checkpoint <latest.pt> \
        --seq_dir <adt_seq> --out outputs/nvs_demo --num_input 24 --image_size 256
"""

import argparse
import math
import os

import numpy as np
import torch

from memento.data.datasets.adt import ADTSequence
from memento.models import VGGTOmega
from memento.models.gaussian import Gaussian4DPredictor, GaussianRenderer4D
from memento.training.checkpoint_contract import validate_checkpoint_contract
from memento.training.train_4d import compute_anchor_scale, normalize_intrinsics


def psnr(a, b):
    mse = torch.mean((a - b) ** 2).item()
    return 99.0 if mse < 1e-10 else 10.0 * math.log10(1.0 / mse)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True, help="base VGGT-Omega checkpoint")
    ap.add_argument("--head_checkpoint", default="", help="trained 4D head ckpt (latest.pt); optional")
    ap.add_argument("--seq_dir", required=True)
    ap.add_argument("--out", default="outputs/nvs_demo")
    ap.add_argument("--num_input", type=int, default=24)
    ap.add_argument("--image_size", type=int, default=256)
    ap.add_argument("--render_stride", type=int, default=1, help="render every Nth trajectory frame")
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--ms3_deg", type=int, default=1, help="must match the trained checkpoint")
    ap.add_argument("--omega_deg", type=int, default=0, help="must match the trained checkpoint")
    ap.add_argument("--gaussian_stride", type=int, default=1, help="must match training (decimation)")
    ap.add_argument("--gs_student", action="store_true",
                    help="AnySplat-style two-head model (student depth + GS head); must match training")
    ap.add_argument("--anchor_frames", type=int, default=8)
    ap.add_argument("--renderer", choices=("3dgs", "2dgs"), default="3dgs",
                    help="spatial rasterizer; must match checkpoint metadata")
    ap.add_argument("--anchor_scale_source", choices=("teacher", "student"),
                    default="teacher", help="must match checkpoint metadata")
    ap.add_argument("--allow_legacy_contract_override", action="store_true",
                    help="plumbing only: override metadata-free legacy contract defaults")
    ap.add_argument("--window_sec", type=float, default=3.2,
                    help="temporal window (seconds) for input — keep dense vs the head's short lifespan")
    ap.add_argument("--render_window_sec", type=float, default=0.0,
                    help="if >0 (and < window_sec), render/target only the central this-many-seconds so "
                         "every target time is INSIDE the input's temporal coverage — avoids the "
                         "window-edge wash (one-sided Gaussian support at the boundary)")
    ap.add_argument("--dataset", choices=["adt", "aria4dgt"], default="adt",
                    help="adt = ADTSequence; aria4dgt = Project Aria sequences in the aria4dgt "
                         "layout (transforms.json + videos.mp4)")
    ap.add_argument("--cache_root", default="/tmp/aria4dgt_demo", help="frame cache for aria4dgt")
    args = ap.parse_args()
    if args.anchor_scale_source == "student" and not args.gs_student:
        ap.error("--anchor_scale_source student requires --gs_student")

    hc = None
    if args.head_checkpoint:
        hc = torch.load(args.head_checkpoint, map_location="cpu")
        validate_checkpoint_contract(
            hc, renderer=args.renderer, anchor_scale_source=args.anchor_scale_source,
            allow_legacy_override=args.allow_legacy_contract_override,
            label=args.head_checkpoint)

    os.makedirs(args.out, exist_ok=True)
    dev = "cuda"
    H = W = args.image_size

    model = VGGTOmega(enable_gaussian=True, dynamic_4d=True,
                      ms3_deg=args.ms3_deg, omega_deg=args.omega_deg,
                      gs_student=args.gs_student).to(dev).eval()
    sd = torch.load(args.checkpoint, map_location="cpu")
    sd = sd.get("model", sd) if isinstance(sd, dict) else sd
    model.load_state_dict(sd, strict=False)
    if args.gs_student:
        model.build_frozen_teacher()
    if hc is not None:
        model.load_state_dict(hc["model"], strict=False)
        print(f"[infer] loaded trained head from {args.head_checkpoint} (step {hc.get('step')}; "
              f"contract={args.renderer}/{args.anchor_scale_source})", flush=True)

    predictor = Gaussian4DPredictor(gaussian_stride=args.gaussian_stride,
                                    ms3_deg=args.ms3_deg, omega_deg=args.omega_deg).to(dev)
    renderer = GaussianRenderer4D(renderer=args.renderer).to(dev)
    if args.dataset == "aria4dgt":
        from memento.data.datasets.aria4dgt import Aria4DGTSequence
        seq = Aria4DGTSequence(args.seq_dir, cache_root=args.cache_root, image_shape=(H, W))
    else:
        seq = ADTSequence(args.seq_dir, image_shape=(H, W), fps=args.fps)

    # Build Gaussians from a CONTIGUOUS window that is dense IN TIME (like 4DGT's frame_sample
    # and like training), not strided across the whole sequence: Gaussians with short temporal
    # lifespans (cov_t) only render near their frame's timestamp, so sparse input leaves most
    # render times with no live Gaussian -> blank. The window is time-based (frames within
    # ±window_sec/2 of the sequence center) because a frame-count window spans very different
    # durations across frame rates.
    ts_all = seq.timestamps.numpy() if torch.is_tensor(seq.timestamps) else np.asarray(seq.timestamps)
    n = seq.num_frames
    c = n // 2
    half = args.window_sec / 2.0
    window = [i for i in range(n) if abs(float(ts_all[i]) - float(ts_all[c])) <= half]
    # Subsample the window to the training fps: Gaussian lifespans are calibrated to that
    # temporal grid, and targets between grid times can have no live Gaussian (white wash).
    if args.fps > 0 and len(window) > 1:
        dt = float(np.median(np.diff(ts_all)))
        native_fps = (1.0 / dt) if dt > 0 else args.fps
        stride = max(1, int(round(native_fps / args.fps)))
        window = window[::stride]
    if len(window) < args.num_input:                   # too few in window -> widen to num_input frames
        lo = max(0, c - args.num_input // 2)
        window = list(range(lo, min(n, lo + args.num_input)))
    in_idx = [window[int(round(i))] for i in np.linspace(0, len(window) - 1, args.num_input)]
    inp = seq._pack(in_idx)
    imgs = inp["image"][None].to(dev)
    input_c2w = inp["extrinsics_c2w"][None].to(dev)
    depth_scale = None
    s_anchor = None
    if args.gs_student:
        if not (1 <= args.anchor_frames <= imgs.shape[1]):
            raise ValueError(
                f"anchor_frames={args.anchor_frames} outside input frame count {imgs.shape[1]}")
        s_anchor = compute_anchor_scale(
            model, imgs, args.anchor_frames, source=args.anchor_scale_source)
        input_c2w = input_c2w.clone()
        input_c2w[..., :3, 3] /= s_anchor.view(-1, 1, 1)
        depth_scale = 1.0
        print(f"[infer] anchor scale s={float(s_anchor[0]):.4f} "
              f"source={args.anchor_scale_source}", flush=True)
    pred = model(imgs)
    gaussians = predictor(pred, input_c2w, inp["intrinsics_px"][None].to(dev),
                          inp["timestamps"][None].to(dev), (H, W),
                          depth_scale=depth_scale)
    print(f"[infer] built {gaussians.means.shape[1]} Gaussians from {args.num_input} input frames "
          f"(window frames {window[0]}..{window[-1]} of {n}, "
          f"{float(ts_all[window[-1]]-ts_all[window[0]]):.2f}s span)", flush=True)

    # Render targets = ALL frames in the window (non-input frames are held-out novel times), at
    # their real poses + timestamps. With --render_window_sec, target only the CENTRAL portion so
    # every target time has two-sided Gaussian support (no window-edge wash).
    if args.render_window_sec > 0:
        half_r = args.render_window_sec / 2.0
        render_window = [i for i in range(n) if abs(float(ts_all[i]) - float(ts_all[c])) <= half_r]
    else:
        render_window = window
    tgt_idx = render_window[:: args.render_stride]
    traj = seq._pack(tgt_idx)
    c2w = traj["extrinsics_c2w"][None].to(dev)
    if s_anchor is not None:
        c2w = c2w.clone()
        c2w[..., :3, 3] /= s_anchor.view(-1, 1, 1)
    intr_norm = normalize_intrinsics(traj["intrinsics_px"][None].to(dev), (H, W))
    ts = traj["timestamps"][None].to(dev)
    gt = traj["image"]  # (V,3,H,W)

    from PIL import Image
    psnrs = []
    chunk = 16
    frame_i = 0
    for c0 in range(0, c2w.shape[1], chunk):
        c1 = min(c0 + chunk, c2w.shape[1])
        out = renderer(gaussians, c2w[:, c0:c1], intr_norm[:, c0:c1], ts[:, c0:c1], (H, W))
        for j in range(c1 - c0):
            r = out["color"][0, j].clamp(0, 1)
            g = gt[c0 + j].to(dev)
            psnrs.append(psnr(r, g))
            side = torch.cat([g, r], dim=2).permute(1, 2, 0).cpu().numpy()  # GT | render
            Image.fromarray((side * 255).astype("uint8")).save(os.path.join(args.out, f"frame_{frame_i:04d}.png"))
            frame_i += 1
    print(f"[infer] rendered {frame_i} frames | mean trajectory PSNR = {np.mean(psnrs):.2f}", flush=True)

    # Assemble an mp4 if cv2 is available.
    try:
        import cv2
        fr = sorted(f for f in os.listdir(args.out) if f.endswith(".png"))
        if fr:
            h0, w0 = cv2.imread(os.path.join(args.out, fr[0])).shape[:2]
            vw = cv2.VideoWriter(os.path.join(args.out, "nvs.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (w0, h0))
            for f in fr:
                vw.write(cv2.imread(os.path.join(args.out, f)))
            vw.release()
            print(f"[infer] wrote {os.path.join(args.out, 'nvs.mp4')}", flush=True)
    except Exception as e:
        print(f"[infer] mp4 assembly skipped: {e}", flush=True)


if __name__ == "__main__":
    main()
