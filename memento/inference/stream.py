"""Basic single-sequence streaming 4D NVS driver.

Ingests an aria4dgt-layout sequence ONE FRAME AT A TIME through the causal model (KV-cache
encoder, plus its scene memory for scene-memory checkpoints), merges each frame's Gaussians
into the persistent 4D Gaussian memory (``GaussianSetManager``), and reports the streaming
prediction metric, pred-PSNR: the incoming frame rendered from the PAST-ONLY set BEFORE it
is integrated. The full evaluation pipeline (benchmark protocol, calibration, anytime
rendering, fusion options) lives in ``scripts/evaluation/run_streaming.py``.

    python -m memento.inference.stream --checkpoint <base.pt> --head_checkpoint <latest.pt> \
        --seq_dir <aria_seq> --out outputs/stream_demo --merge maintain

Merge modes:
    none      pure append + temporal gating — exactly the causal training semantics (use this
              to evaluate a causal checkpoint like-for-like).
    maintain  error-gated spawn (only emit Gaussians where the current set fails to explain
              the frame) + refresh (re-anchor confirmed static Gaussians to now) + prune/
              archive — the bounded-growth long-run mode.
"""

import argparse
import json
import math
import os

import numpy as np
import torch

from memento.models import VGGTOmega
from memento.models.gaussian import Gaussian4DPredictor, GaussianRenderer4D
from memento.models.streaming import GaussianSetManager, StreamingEncoder
from memento.training.train_4d import compute_anchor_scale, normalize_intrinsics
from memento.training.checkpoint_contract import (
    resolve_scene_mem,
    validate_checkpoint_contract,
)


def psnr(a, b):
    mse = torch.mean((a - b) ** 2).item()
    return 99.0 if mse < 1e-10 else 10.0 * math.log10(1.0 / mse)


def run_heads(model, outputs, pts, images, return_fused: bool = False):
    """Student depth + raw gs params from aggregator-contract outputs (S frames).
    return_fused: also return the gs head's fused DPT feature (B, S, 256, H/4, W/4) for the
    fuse-and-refine head's per-Gaussian feature gather."""
    s_out = model.dense_head_student(outputs, images=images, patch_token_start=pts,
                                     frames_chunk_size=4)
    g_out = model.gs_head(outputs, images=images, patch_token_start=pts,
                          frames_chunk_size=4, return_fused=return_fused)
    if return_fused:
        return s_out[0].float(), g_out[2].float(), g_out[3].float()
    return s_out[0].float(), g_out[2].float()      # (B,S,H,W,1), (B,S,H,W,D4)


def w2c_from_c2w(c2w: torch.Tensor) -> torch.Tensor:
    """(4,4) c2w -> (4,4) w2c."""
    R, t = c2w[:3, :3], c2w[:3, 3]
    out = torch.eye(4, device=c2w.device, dtype=c2w.dtype)
    out[:3, :3] = R.T
    out[:3, 3] = -R.T @ t
    return out


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True, help="base VGGT-Omega checkpoint")
    ap.add_argument("--head_checkpoint", required=True, help="trained causal head ckpt (latest.pt)")
    ap.add_argument("--seq_dir", required=True)
    ap.add_argument("--direct_view_dir", action="store_true",
                    help="seq_dir IS the view-stream dir ({transforms.json, videos.mp4} "
                         "directly inside) instead of <seq>/<rig>/<rgb-stream>. Needed for "
                         "the public benchmark trees (tum/<seq>, dycheck/<seq>/<view>), "
                         "which the Aria RGB-stream-name resolver cannot find.")
    ap.add_argument("--loaded_to_seconds", type=float, default=1e9,
                    help="divisor turning transforms.json timestamps into seconds. Aria "
                         "ships nanoseconds (1e9, the default); the public benchmark "
                         "trees (tum/dycheck) already ship SECONDS and need 1.0 — with "
                         "the Aria divisor every timestamp collapses to ~0, nothing ever "
                         "expires and the live set runs to the max_live cap.")
    ap.add_argument("--out", default="outputs/stream_demo")
    ap.add_argument("--cache_root", default="/tmp/aria4dgt_stream")
    ap.add_argument("--image_size", type=int, default=512)
    ap.add_argument("--fps", type=float, default=15.0)
    ap.add_argument("--start_frame", type=int, default=0, help="grid index to start at")
    ap.add_argument("--num_frames", type=int, default=128, help="frames to ingest (anchor incl.)")
    # must match the trained checkpoint
    ap.add_argument("--ms3_deg", type=int, default=4)
    ap.add_argument("--omega_deg", type=int, default=2)
    # Residual-colour checkpoints decode colour as source pixel + predicted residual.
    # Without this flag they are decoded as ABSOLUTE colour, and the contract check below
    # cannot object because it is never given this value.
    ap.add_argument("--pixel_color", action="store_true",
                    help="colour = source pixel + residual; required for residual-colour "
                         "checkpoints")
    ap.add_argument("--magic_num", type=int, default=10)
    ap.add_argument("--magic_patch", type=int, default=16)
    ap.add_argument("--gaussian_stride", type=int, default=1,
                    help="stride-decimation checkpoints use stride 2 instead of magic "
                         "filtering (pass --gaussian_stride 2 --magic_num 0; mutually exclusive)")
    ap.add_argument("--duration_max", type=float, default=4.0,
                    help="adapter duration ceiling (s); must match training's "
                         "gs_duration_max (e.g. 4000 with log-space durations)")
    ap.add_argument("--duration_log", action="store_true",
                    help="log-space duration decode — REQUIRED for ckpts trained with "
                         "gs_duration_log (wrong map silently mis-decodes every lifespan)")
    ap.add_argument("--duration_floor", type=float, default=0.0,
                    help="post-decode duration floor (s) — MUST match training (e.g. 0.09)")
    ap.add_argument("--magic_coverage", type=int, default=0,
                    help="magic coverage quota — MUST match training (e.g. 4)")
    ap.add_argument("--static_bit", action="store_true",
                    help="decode the static-bit channel (cov ceiling + motion zeroed for "
                         "gate>0.5) — MUST match training")
    # Scale-band / motion / footprint decode parameters (defaults ==
    # UnifiedGaussian4DAdapter's). Checkpoints trained with other values NEED the matching
    # flags; the contract validation below fails loudly if they are missing instead of
    # silently mis-decoding every Gaussian.
    ap.add_argument("--gs_scale_min", type=float, default=0.001)
    ap.add_argument("--gs_scale_max", type=float, default=0.03)
    ap.add_argument("--gs_velocity_max", type=float, default=3.0)
    ap.add_argument("--ms3_downmax_mult", type=float, default=4.0)
    ap.add_argument("--omega_downmax_mult", type=float, default=4.0)
    ap.add_argument("--ms3_clamp", type=float, default=0.0)
    ap.add_argument("--omega_clamp", type=float, default=0.0)
    ap.add_argument("--scale_footprint", action="store_true")
    ap.add_argument("--footprint_mult_min", type=float, default=0.25)
    ap.add_argument("--footprint_mult_max", type=float, default=8.0)
    ap.add_argument("--footprint_cap", type=float, default=0.12)
    ap.add_argument("--scene_mem_tokens", type=int, default=-1,
                    help="bounded scene memory; -1 = AUTO from the checkpoint "
                         "contract (explicit values are validated against it)")
    ap.add_argument("--scene_mem_grid", type=int, default=-1)
    ap.add_argument("--scene_mem_novelty", type=float, default=-1.0)
    ap.add_argument("--keep_specials", action="store_true",
                    help="retain evicted frames' special tokens in the KV cache — MUST "
                         "match training's causal_keep_specials")
    ap.add_argument("--anchor_frames", type=int, default=8)
    ap.add_argument("--window", type=int, default=56, help="KV window (frames incl. current); "
                    "keep <= the trained causal_window_max")
    ap.add_argument("--renderer", choices=("3dgs", "2dgs"), default="3dgs",
                    help="spatial rasterizer; must match checkpoint metadata")
    ap.add_argument("--anchor_scale_source", choices=("teacher", "student"),
                    default="teacher", help="must match checkpoint metadata")
    ap.add_argument("--allow_legacy_contract_override", action="store_true",
                    help="plumbing only: override metadata-free legacy contract defaults")
    ap.add_argument("--keyframe_interval", type=int, default=1)
    # merge policy
    ap.add_argument("--merge", choices=["none", "maintain"], default="none")
    ap.add_argument("--spawn_err_thresh", type=float, default=0.08,
                    help="maintain: emit Gaussians only where |render-obs| L1 > this (or uncovered)")
    ap.add_argument("--spawn_alpha_thresh", type=float, default=0.5,
                    help="maintain: also emit where render alpha coverage < this")
    ap.add_argument("--refresh_err_thresh", type=float, default=0.10)
    ap.add_argument("--refresh_speed_thresh", type=float, default=0.05)
    ap.add_argument("--renew_mult", type=float, default=1.0,
                    help="maintain: multiply a CONFIRMED static's sigma_t per refresh "
                         "(capped at --renew_cap) — lifespan renewal; 1 = off")
    ap.add_argument("--renew_cap", type=float, default=600.0)
    ap.add_argument("--contradict_err_thresh", type=float, default=0.0,
                    help="maintain: EXPIRE an alive near-static whose reprojection error "
                         "exceeds this (anti-ghosting for renewed lifespans); 0 = off")
    # Set-cleanliness options (default off). This single-sequence driver applies no
    # exposure canonicalization; scripts/evaluation/run_streaming.py is the full evaluation.
    ap.add_argument("--color_ema", type=float, default=0.0,
                    help="maintain: EMA weight pulling a CONFIRMED static's color toward "
                         "the observed pixel (raw frame; no exposure fit here); 0 = off")
    ap.add_argument("--renew_probation", type=int, default=0,
                    help="confirmations required before renewal applies; 0 = immediate")
    ap.add_argument("--demote_drop", action="store_true",
                    help="archive a Gaussian whose demotion step lands on the floor")
    ap.add_argument("--supersede_err_thresh", type=float, default=0.0,
                    help="archive an alive front-surface Gaussian above this 3x3-min error "
                         "(replace-not-stack); 0 = off")
    ap.add_argument("--max_live", type=int, default=4_000_000)
    ap.add_argument("--no_archive", action="store_true", help="drop expired instead of CPU-archiving")
    # io / eval
    ap.add_argument("--viz_every", type=int, default=10)
    args = ap.parse_args()
    if args.gaussian_stride > 1 and args.magic_num > 0:
        ap.error("--gaussian_stride >1 requires --magic_num 0 (mutually exclusive density reducers)")
    os.makedirs(args.out, exist_ok=True)
    dev = torch.device("cuda")
    H = W = args.image_size
    amp = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    # ---- model: mirror the causal training init order (base -> teacher snapshot -> trained) ----
    # Render-feedback auto-detect: a feedback-trained ckpt carries aggregator.feedback_embed.*
    # keys — the model must be BUILT with the module before load, and the driver must then
    # feed the per-frame [render, err, alpha] input (already computed for the pred metric).
    hc = torch.load(args.head_checkpoint, map_location="cpu")
    # Scene memory: resolved from the checkpoint (gate key + contract; negative flags =
    # auto), then validated so an explicit but wrong flag fails loudly. The encoder derives
    # the ring from the aggregator itself — no separate streaming flag to forget.
    sm_tokens, sm_grid, sm_novelty, sm_adapter = resolve_scene_mem(
        hc, hc["model"], tokens=args.scene_mem_tokens, grid=args.scene_mem_grid,
        novelty=args.scene_mem_novelty, label=args.head_checkpoint)
    validate_checkpoint_contract(
        hc, renderer=args.renderer, anchor_scale_source=args.anchor_scale_source,
        allow_legacy_override=args.allow_legacy_contract_override,
        # Checked only against keys the checkpoint recorded (checkpoints without a decode
        # contract are unaffected): every decode parameter the predictor is built with, plus
        # the scene-memory encoder config — wrong or missing flags fail, never mis-decode.
        decode={"scene_mem_tokens": sm_tokens, "scene_mem_grid": sm_grid,
                "scene_mem_novelty": sm_novelty,
                "gs_scale_min": args.gs_scale_min, "gs_scale_max": args.gs_scale_max,
                "gs_velocity_max": args.gs_velocity_max,
                "gs_ms3_downmax_mult": args.ms3_downmax_mult,
                "gs_omega_downmax_mult": args.omega_downmax_mult,
                "gs_ms3_clamp": args.ms3_clamp, "gs_omega_clamp": args.omega_clamp,
                "gs_scale_footprint": args.scale_footprint,
                "gs_footprint_mult_min": args.footprint_mult_min,
                "gs_footprint_mult_max": args.footprint_mult_max,
                "gs_footprint_cap": args.footprint_cap,
                "gs_duration_max": args.duration_max,
                "gs_duration_log": args.duration_log,
                "gs_duration_floor": args.duration_floor,
                "ms3_deg": args.ms3_deg, "omega_deg": args.omega_deg,
                "magic_num": args.magic_num, "magic_patch": args.magic_patch,
                "magic_coverage": args.magic_coverage},
        label=args.head_checkpoint)
    if sm_tokens > 0:
        print(f"[stream] scene-memory ckpt detected -> ring {sm_tokens} tokens, "
              f"grid {sm_grid}, novelty {sm_novelty}", flush=True)
    use_fb = any(k.startswith("aggregator.feedback_embed") for k in hc["model"])
    if use_fb:
        print("[stream] feedback-trained ckpt detected -> feeding map renders back",
              flush=True)
    model = VGGTOmega(enable_gaussian=True, dynamic_4d=True, ms3_deg=args.ms3_deg,
                      omega_deg=args.omega_deg, gs_student=True,
                      feedback_input=use_fb,
                      static_bit=args.static_bit,
                      scene_mem_tokens=sm_tokens, scene_mem_grid=sm_grid,
                      scene_mem_novelty=sm_novelty,
                      scene_mem_adapter=sm_adapter).to(dev).eval()
    sd = torch.load(args.checkpoint, map_location="cpu")
    sd = sd.get("model", sd) if isinstance(sd, dict) else sd
    model.load_state_dict(sd, strict=False)
    model.build_frozen_teacher()   # teacher == base depth (the anchor-scale definition)
    missing, unexpected = model.load_state_dict(hc["model"], strict=False)
    print(f"[stream] loaded trained ckpt step {hc.get('step')} ({len(unexpected)} unexpected keys)", flush=True)

    predictor = Gaussian4DPredictor(gaussian_stride=args.gaussian_stride, magic_num=args.magic_num,
                                    magic_patch=args.magic_patch,
                                    magic_coverage=args.magic_coverage, ms3_deg=args.ms3_deg,
                                    omega_deg=args.omega_deg, duration_max=args.duration_max,
                                    duration_log_space=args.duration_log,
                                    duration_floor=args.duration_floor,
                                    scale_min=args.gs_scale_min, scale_max=args.gs_scale_max,
                                    velocity_max=args.gs_velocity_max,
                                    ms3_downmax_mult=args.ms3_downmax_mult,
                                    omega_downmax_mult=args.omega_downmax_mult,
                                    ms3_clamp=args.ms3_clamp, omega_clamp=args.omega_clamp,
                                    scale_footprint=args.scale_footprint,
                                    footprint_mult_min=args.footprint_mult_min,
                                    footprint_mult_max=args.footprint_mult_max,
                                    footprint_cap=args.footprint_cap,
                                    static_bit=args.static_bit).to(dev)
    renderer = GaussianRenderer4D(renderer=args.renderer).to(dev)

    # ---- sequence: contiguous fps-strided window, streamed in order ----
    from memento.data.datasets.aria4dgt import Aria4DGTSequence
    seq = Aria4DGTSequence(args.seq_dir, cache_root=args.cache_root, image_shape=(H, W),
                           direct_view_dir=args.direct_view_dir,
                           loaded_to_seconds=args.loaded_to_seconds)
    ts_all = seq.timestamps
    span = float(ts_all[-1] - ts_all[0])
    native_fps = (seq.num_frames - 1) / span if span > 1e-6 else args.fps
    stride = max(1, int(round(native_fps / args.fps))) if args.fps else 1
    grid = list(range(0, seq.num_frames, stride))[args.start_frame:args.start_frame + args.num_frames]
    assert len(grid) > args.anchor_frames, f"sequence too short: {len(grid)} grid frames"
    n_anchor = args.anchor_frames
    print(f"[stream] {len(grid)} frames @ ~{args.fps}fps (native ~{native_fps:.1f}), "
          f"anchor {n_anchor}, window {args.window}, keyframe_interval {args.keyframe_interval}, "
          f"merge={args.merge}", flush=True)

    # ---- anchor init: bidirectional block + scale + first Gaussians ----
    anchor = seq._pack(grid[:n_anchor])
    a_img = anchor["image"][None].to(dev)
    s = compute_anchor_scale(
        model, a_img, n_anchor, source=args.anchor_scale_source)          # (1,)
    s_val = float(s[0])
    print(f"[stream] anchor scale s = {s_val:.4f} (world unit = median anchor depth)", flush=True)

    def pack_cams(packed):
        c2w = packed["extrinsics_c2w"].clone()
        c2w[:, :3, 3] /= s_val
        return (c2w.to(dev), packed["intrinsics_px"].to(dev), packed["timestamps"].to(dev))

    enc = StreamingEncoder(model.aggregator, window=args.window,
                           keyframe_interval=args.keyframe_interval, cache_dtype=amp,
                           keep_specials=args.keep_specials)
    manager = GaussianSetManager(max_live=args.max_live,
                                 refresh_err_thresh=args.refresh_err_thresh,
                                 refresh_speed_thresh=args.refresh_speed_thresh,
                                 archive=not args.no_archive,
                                 renew_mult=args.renew_mult, renew_cap=args.renew_cap,
                                 contradict_err_thresh=args.contradict_err_thresh,
                                 color_ema=args.color_ema,
                                 renew_probation=args.renew_probation,
                                 demote_drop=args.demote_drop,
                                 supersede_err_thresh=args.supersede_err_thresh)

    a_c2w, a_K, a_ts = pack_cams(anchor)
    with torch.autocast(device_type="cuda", dtype=amp):
        outs, pts = enc.init_anchor(a_img)
    with torch.autocast(device_type="cuda", enabled=False):
        depth, raw = run_heads(model, outs, pts, a_img)
    g0 = predictor({"depth": depth, "gaussian_params": raw},
                   a_c2w[None], a_K[None], a_ts[None], (H, W), depth_scale=1.0,
                   pixel_colors=a_img if args.pixel_color else None)
    manager.append(g0)
    print(f"[stream] anchor: {manager.num_live} Gaussians", flush=True)

    # ---- stream ----
    log_path = os.path.join(args.out, "stream_log.jsonl")
    psnrs = []
    from PIL import Image
    for i in range(n_anchor, len(grid)):
        packed = seq._pack(grid[i:i + 1])
        img = packed["image"][None].to(dev)                      # (1,1,3,H,W)
        c2w, K_px, ts = pack_cams(packed)
        t_now = float(ts[0])
        gt = img[0, 0]

        # 1. render the incoming view from the PAST-ONLY set: the streaming prediction metric,
        #    reused as the merge error map.
        intr_norm = normalize_intrinsics(K_px[None], (H, W))
        out = renderer(manager.snapshot(), c2w[None], intr_norm, ts[None], (H, W))
        pred_img = out["color"][0, 0].clamp(0, 1)
        alpha = out["alpha"][0, 0, 0]
        p = psnr(pred_img, gt)
        psnrs.append(p)
        err_map = (pred_img - gt).abs().mean(0)                  # (H, W)

        # 2. encode the frame (KV cache) + heads. With render feedback, the pred render just
        #    computed IS the feedback input — [render, err, alpha] of this frame from the set.
        fb = None
        if use_fb:
            from memento.models.aggregator import assemble_feedback
            fb = assemble_feedback(pred_img[None, None], alpha[None, None, None], img)
        with torch.autocast(device_type="cuda", dtype=amp):
            outs, pts, is_kf = enc.step(img, feedback=fb)
        with torch.autocast(device_type="cuda", enabled=False):
            depth, raw = run_heads(model, outs, pts, img)

        # 3. spawn gating (maintain): emit only where the set fails to explain the frame —
        #    mask the raw opacity LOGITS so magic_filter prefers needed pixels and the gated
        #    ones arrive dead (sigmoid(-1e4)=0) and are dropped by the manager's floor.
        if args.merge == "maintain":
            spawn_mask = (err_map > args.spawn_err_thresh) | (alpha < args.spawn_alpha_thresh)
            raw = raw.clone()
            raw[..., 0] = raw[..., 0].masked_fill(~spawn_mask[None, None], -1e4)

        new_g = predictor({"depth": depth, "gaussian_params": raw},
                          c2w[None], K_px[None], ts[None], (H, W), depth_scale=1.0,
                          # frame-major source ids make the single-frame slice exact
                          pixel_colors=img if args.pixel_color else None)
        stats = manager.integrate(
            new_g, t_now,
            w2c=w2c_from_c2w(c2w[0]) if args.merge == "maintain" else None,
            K_px=K_px[0] if args.merge == "maintain" else None,
            err_map=err_map if args.merge == "maintain" else None,
            hw=(H, W),
            obs_img=gt if (args.merge == "maintain" and args.color_ema > 0) else None)

        rec = {"frame": i, "t": round(t_now, 3), "keyframe": bool(is_kf),
               "psnr_pred": round(p, 3), "n_live": manager.num_live,
               "n_archived": manager.num_archived, "n_spawned": stats.n_spawned,
               "n_refreshed": stats.n_refreshed, "n_expired": stats.n_expired,
               "n_dropped_doa": getattr(stats, "n_dropped_doa", 0),
               "n_budget_evicted": getattr(stats, "n_budget_evicted", 0),
               "n_contradicted": getattr(stats, "n_contradicted", 0)}
        if sm_tokens > 0:
            # ring occupancy, so "written but not read" and "never written" are separable
            # per run
            occ = [int(m.shape[2]) for m in enc.cache.mem_k if m is not None]
            rec["mem_tokens"] = max(occ) if occ else 0
        with open(log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        if (i - n_anchor) % args.viz_every == 0:
            side = torch.cat([gt, pred_img], dim=2).permute(1, 2, 0).cpu().numpy()
            Image.fromarray((side * 255).astype("uint8")).save(
                os.path.join(args.out, f"frame_{i:05d}.png"))
            print(f"[stream] {json.dumps(rec)}", flush=True)

    print(f"[stream] done: {len(psnrs)} frames | mean pred-PSNR {np.mean(psnrs):.2f} | "
          f"live {manager.num_live} archived {manager.num_archived} | log -> {log_path}", flush=True)


if __name__ == "__main__":
    main()
