"""Stage-1 NVS-head training: frozen VGGT-Omega backbone, train only the Gaussian
branch by self-reconstruction of the input context views.

Launch (single node, N GPUs):
    torchrun --standalone --nproc_per_node=N -m memento.training.train --config <cfg.yaml>
"""

import argparse
import json
import math
import os
import time
from datetime import timedelta

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from memento.data import build_dataset
from memento.models import VGGTOmega
from memento.models.gaussian import GaussianPredictor, GaussianRenderer
from memento.training.config import load_config
from memento.training.losses import NVSLoss


def _atomic_save(obj, path: str) -> None:
    """Write via a temp file + os.replace so a preemption never leaves a partial ckpt."""
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _load_resume_ckpt(output_dir: str, resume: str = ""):
    """Return (ckpt_dict, path) to resume from — prefer the explicit/latest path, but
    fall back to the newest valid immutable step_*.pt if a load fails (corrupt latest)."""
    ckdir = os.path.join(output_dir, "ckpt")
    candidates = []
    # `resume` is a path. Configs may also write `resume: true` to mean "auto-discover in
    # output_dir"; a non-str truthy value is treated that way and never used as a candidate
    # (os.path.exists(True) is a file-descriptor check on fd 1 and would return True).
    if resume and isinstance(resume, str):
        candidates.append(resume)
    candidates.append(os.path.join(ckdir, "latest.pt"))
    if os.path.isdir(ckdir):
        steps = sorted((f for f in os.listdir(ckdir) if f.startswith("step_") and f.endswith(".pt")), reverse=True)
        candidates += [os.path.join(ckdir, f) for f in steps]
    for path in candidates:
        if path and os.path.exists(path):
            try:
                return torch.load(path, map_location="cpu"), path
            except Exception as e:
                print(f"[resume] skipping corrupt checkpoint {path}: {e}", flush=True)
    return None, None


def setup_distributed() -> tuple[int, int, int]:
    if not torch.cuda.is_available():
        raise RuntimeError(
            "Training requires an NVIDIA GPU and a CUDA-enabled PyTorch installation; "
            "the gsplat renderer does not support CPU or MPS."
        )
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        true_local = int(os.environ.get("LOCAL_RANK", rank % max(1, torch.cuda.device_count())))
        # Device index within THIS process's visible set; modulo handles both isolated (1 GPU)
        # and all-visible cases. DDP/device use this index, not the raw LOCAL_RANK.
        local_rank = true_local % max(1, torch.cuda.device_count())
        torch.cuda.set_device(local_rank)
        # Lazy NCCL init (no device_id): passing device_id forces eager communicator creation
        # inside init_process_group, which can hang silently (no Python traceback) when the host's
        # NCCL transport config is restrictive. Explicit rank/world_size plus a generous timeout.
        print(f"[dist] rank={rank} world={world_size} local={local_rank}", flush=True)
        dist.init_process_group(
            backend="nccl", init_method="env://",
            rank=rank, world_size=world_size,
            timeout=timedelta(minutes=30),
        )
    else:
        rank, world_size, local_rank = 0, 1, 0
        torch.cuda.set_device(local_rank)
    return rank, world_size, local_rank


def is_dist() -> bool:
    return dist.is_available() and dist.is_initialized()


def load_base_checkpoint(model: torch.nn.Module, path: str) -> None:
    sd = torch.load(path, map_location="cpu")
    if isinstance(sd, dict) and "model" in sd and all(not k.startswith(("aggregator", "camera_head", "dense_head")) for k in list(sd.keys())[:5]):
        sd = sd["model"]
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    missing, unexpected = model.load_state_dict(sd, strict=False)
    gs_student = getattr(model, "gs_student", False)
    if gs_student:
        # The base ckpt has only `dense_head.*` (the teacher). The student depth head + the GS
        # head have no base weights -> reported missing; expected (both are init by copying the
        # teacher below; the GS head's gaussian branch stays randomly initialized).
        # `feedback_embed` and `scene_mem_*` (scene-memory gate/adapters) are modules that the
        # base checkpoint never contains; they initialize to a no-op, so their absence is
        # expected. Matched by substring so additional scene-memory parameters are covered.
        ok_missing = [m for m in missing
                      if m.startswith(("dense_head_student", "gs_head")) or "proj_gs" in m or "gs_input_merger" in m or "feedback_embed" in m or "scene_mem_" in m]
    else:
        ok_missing = [m for m in missing if ("proj_gs" in m or "gs_input_merger" in m or "feedback_embed" in m or "scene_mem_" in m)]
    other_missing = [m for m in missing if m not in ok_missing]
    if unexpected:
        raise RuntimeError(f"Unexpected keys when loading base checkpoint: {unexpected[:8]} ...")
    if other_missing:
        raise RuntimeError(f"Missing non-Gaussian keys when loading base checkpoint: {other_missing[:8]} ...")
    # Init BOTH trainable heads' DPT decoders from the (now-loaded) frozen teacher depth head:
    #  - student depth head: full copy (so at step 0 student depth == teacher depth, distill ~= 0)
    #  - gs head: decoder copied; its gaussian branch (gs_input_merger/proj_gs) has no teacher
    #    counterpart -> stays random.
    if gs_student:
        if getattr(model, "dense_head_student", None) is not None:
            model.dense_head_student.load_state_dict(model.dense_head.state_dict(), strict=False)
        if getattr(model, "gs_head", None) is not None:
            model.gs_head.load_state_dict(model.dense_head.state_dict(), strict=False)
    return ok_missing


def freeze_backbone(model: torch.nn.Module, train_backbone: bool = False) -> list[str]:
    # gs_student mode: train the student dense head (its own DPT decoder -> learnable depth for
    # means + the full-res gaussian branch). When train_backbone (AnySplat-style), ALSO train the
    # aggregator EXCEPT the frozen DINO patch_embed stem; otherwise the aggregator + camera stay
    # frozen. Legacy mode: train just the small gaussian branch on the (frozen) shared head.
    gs_student = getattr(model, "gs_student", False)
    trainable = []
    for name, p in model.named_parameters():
        if gs_student:
            # Two trainable heads. Freeze every output projection whose result is UNUSED, else
            # that param gets no grad -> DDP(find_unused_parameters=False) asserts:
            #  - student depth head: train all but proj_conf (its conf is unused).
            #  - gs head: train its decoder + gaussian branch (proj_gs/gs_input_merger) but freeze
            #    its depth outputs proj/proj_conf (unused — means come from the student head).
            if name.startswith("dense_head_student"):
                train = ".proj_conf" not in name
            elif name.startswith("gs_head"):
                train = (".proj_conf" not in name) and (".proj." not in name)
            elif train_backbone:
                # Train the aggregator, but FREEZE: the DINO patch_embed stem (303M; AnySplat
                # freezes it), the deepcopy teacher_* (the distillation anchor), camera_head (GT
                # poses -> its pose_enc is unused -> no grad -> DDP assert), and the now-dead live
                # dense_head (the teacher is a separate frozen copy). `dense_head.` (dotted) does
                # NOT match dense_head_student (handled above) or teacher_dense_head.
                train = (("patch_embed" not in name)
                         and ("teacher_" not in name)
                         and ("camera_head" not in name)
                         and (not name.startswith("dense_head.")))
            else:
                train = False
        else:
            train = ("proj_gs" in name) or ("gs_input_merger" in name)
        p.requires_grad_(train)
        if train:
            trainable.append(name)
    return trainable


def build_scheduler(optimizer, optim_cfg):
    warmup, max_steps, min_ratio = optim_cfg.warmup_steps, optim_cfg.max_steps, optim_cfg.min_lr_ratio

    def lr_lambda(step):
        if step < warmup:
            return (step + 1) / max(1, warmup)
        progress = (step - warmup) / max(1, max_steps - warmup)
        progress = min(1.0, progress)
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


@torch.no_grad()
def save_viz(path: str, target: torch.Tensor, rendered: torch.Tensor) -> None:
    from PIL import Image
    import numpy as np

    # target/rendered: (S, 3, H, W) in [0,1] for one batch element.
    s = target.shape[0]
    rows = []
    for i in range(s):
        t = target[i].clamp(0, 1).permute(1, 2, 0).cpu().numpy()
        r = rendered[i].clamp(0, 1).permute(1, 2, 0).cpu().numpy()
        rows.append(np.concatenate([t, r], axis=1))  # [H, 2W, 3]
    grid = (np.concatenate(rows, axis=0) * 255).astype("uint8")
    Image.fromarray(grid).save(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    rank, world_size, local_rank = setup_distributed()
    device = torch.device("cuda", local_rank)
    is_main = rank == 0
    torch.manual_seed(cfg.seed + rank)

    if is_main:
        os.makedirs(cfg.output_dir, exist_ok=True)
        os.makedirs(os.path.join(cfg.output_dir, "viz"), exist_ok=True)
        os.makedirs(os.path.join(cfg.output_dir, "ckpt"), exist_ok=True)

    H, W = cfg.data.image_shape

    # --- Model: frozen backbone + trainable Gaussian branch ---
    model = VGGTOmega(enable_gaussian=True, gs_fullres_decode=cfg.gs_fullres_decode)
    if cfg.base_checkpoint:
        load_base_checkpoint(model, cfg.base_checkpoint)
    trainable = freeze_backbone(model)
    model = model.to(device)
    model.train()
    if is_main:
        n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"[rank0] trainable params: {len(trainable)} tensors, {n_train/1e6:.2f}M elements", flush=True)

    ddp_model = DDP(model, device_ids=[local_rank], find_unused_parameters=False) if is_dist() else model

    predictor = GaussianPredictor(sh_degree=cfg.sh_degree, detach_means=cfg.detach_means).to(device)
    renderer = GaussianRenderer(background_color=cfg.background_color).to(device)
    assert model.dense_head.gs_output_dim == predictor.gs_output_dim, (
        f"head gs_output_dim={model.dense_head.gs_output_dim} != predictor "
        f"gs_output_dim={predictor.gs_output_dim} (sh_degree={cfg.sh_degree}) — channel mismatch"
    )
    criterion = NVSLoss(
        w_mse=cfg.loss.w_mse, w_lpips=cfg.loss.w_lpips, w_depth=cfg.loss.w_depth,
        lpips_net=cfg.loss.lpips_net, conf_percentile=cfg.loss.conf_percentile,
    ).to(device)

    # --- Data ---
    dataset = build_dataset(cfg.data)
    loader = DataLoader(
        dataset, batch_size=cfg.batch_size, num_workers=cfg.num_workers,
        pin_memory=True, drop_last=True,
        persistent_workers=cfg.num_workers > 0,
    )

    # --- Optim ---
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        params, lr=cfg.optim.lr, weight_decay=cfg.optim.weight_decay,
        betas=(cfg.optim.beta1, cfg.optim.beta2),
    )
    scheduler = build_scheduler(optimizer, cfg.optim)

    log_path = os.path.join(cfg.output_dir, "train_log.jsonl")
    use_wandb = bool(cfg.wandb_project) and is_main
    if use_wandb:
        import wandb
        wandb.init(project=cfg.wandb_project, dir=cfg.output_dir, config=vars(cfg))

    # Resume (auto-detect latest.pt unless an explicit path is given). Load on ALL ranks
    # since DDP only broadcasts params at construction.
    step = 0
    ck, ck_path = _load_resume_ckpt(cfg.output_dir, cfg.resume)
    if ck is not None:
        model.load_state_dict(ck["model"], strict=False)  # only trainable keys present
        optimizer.load_state_dict(ck["optimizer"])
        for st in optimizer.state.values():
            for k, v in st.items():
                if torch.is_tensor(v):
                    st[k] = v.to(device)
        scheduler.load_state_dict(ck["scheduler"])
        step = int(ck["step"])
        if is_main:
            print(f"[resume] {ck_path} -> step {step}", flush=True)

    skip_count = 0
    t0 = time.time()
    data_iter = iter(loader)
    while step < cfg.optim.max_steps:
        batch = next(data_iter)
        images = batch["image"].to(device, non_blocking=True)  # (B, S, 3, H, W)

        predictions = ddp_model(images)
        gaussians, cams = predictor(predictions, (H, W))
        rendered = renderer(gaussians, cams["extrinsics_c2w"], cams["intrinsics_norm"], (H, W))
        loss, logs = criterion(rendered, images, predictions)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(params, cfg.optim.grad_clip)

        # Skip non-finite steps on ALL ranks together (DDP-safe), else one bad batch's
        # NaN grad is all-reduced everywhere and AdamW moments are permanently poisoned.
        finite = torch.tensor(
            float(bool(torch.isfinite(loss).all()) and bool(torch.isfinite(grad_norm))), device=device
        )
        if is_dist():
            dist.all_reduce(finite, op=dist.ReduceOp.MIN)
        if finite.item() < 1.0:
            optimizer.zero_grad(set_to_none=True)
            skip_count += 1
            if is_main:
                print(f"[step {step}] skipped non-finite loss/grad (total skips={skip_count})", flush=True)
        else:
            optimizer.step()
        scheduler.step()
        step += 1

        if is_main and step % cfg.log_every == 0:
            dt = time.time() - t0
            ips = cfg.log_every * cfg.batch_size * world_size / dt
            t0 = time.time()
            rec = {
                "step": step, "lr": scheduler.get_last_lr()[0],
                "grad_norm": float(grad_norm), "imgs_per_s": round(ips, 2),
                **{k: float(v) for k, v in logs.items()},
            }
            print(f"[step {step}] " + " ".join(f"{k}={v}" for k, v in rec.items()), flush=True)
            with open(log_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            if use_wandb:
                import wandb
                wandb.log(rec, step=step)

        if is_main and step % cfg.viz_every == 0:
            save_viz(
                os.path.join(cfg.output_dir, "viz", f"step_{step:06d}.png"),
                images[0].detach(), rendered["color"][0].detach(),
            )

        if is_main and step % cfg.ckpt_every == 0:
            ckpt = {
                "step": step,
                "model": {k: v.detach().cpu() for k, v in model.named_parameters() if v.requires_grad},
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
            }
            _atomic_save(ckpt, os.path.join(cfg.output_dir, "ckpt", f"step_{step:06d}.pt"))
            _atomic_save(ckpt, os.path.join(cfg.output_dir, "ckpt", "latest.pt"))

    if is_dist():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
