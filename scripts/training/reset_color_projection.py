#!/usr/bin/env python3
"""Zero the colour channels of a train_4d checkpoint's Gaussian head.

Prepares the dense stage (``configs/training/20_dense.yaml``), which decodes colour as the
source pixel plus a predicted residual (``gs_pixel_color``). The parent's colour channels
were trained to produce an absolute colour through a sigmoid, so read as a residual they
are noise. This tool zeroes the rgb rows 8:11 (``UnifiedGaussian4DAdapter`` channel
layout) of the weight and bias of the Gaussian head's final projection, together with the
matching AdamW ``exp_avg`` / ``exp_avg_sq`` rows. A zero residual decodes to
``sigmoid(0) - 0.5 = 0``, so the first resumed step renders every Gaussian with the colour
of its source pixel. Step, scheduler, contract and all other tensors are copied unchanged,
so the output resumes training at the parent's step.

Usage::

    python scripts/training/reset_color_projection.py outputs/recipe/10_base/ckpt/step_016000.pt \\
        outputs/recipe/20_dense/ckpt/latest.pt
    python scripts/training/reset_color_projection.py outputs/recipe/10_base/ckpt/step_016000.pt --check
"""

from __future__ import annotations

import argparse
import os
import re
import sys

import torch

RGB = slice(8, 11)
_PROJ_RE = re.compile(r"^gs_head\.proj_gs\.(\d+)\.weight$")


def is_head(name: str) -> bool:
    """Parameter-group split of train_4d (``_is_head`` in ``train_4d.main``)."""
    return (name.startswith("dense_head_student") or name.startswith("gs_head")
            or name.startswith("aggregator.feedback_embed")
            or name.startswith("aggregator.scene_mem_gate")
            or name.startswith("aggregator.scene_mem_adapt"))


def final_projection_names(model_sd: dict) -> tuple[str, str]:
    """Weight and bias names of the last layer of ``gs_head.proj_gs``."""
    idx = [int(m.group(1)) for k in model_sd if (m := _PROJ_RE.match(k))]
    if not idx:
        raise KeyError("checkpoint has no gs_head.proj_gs.<i>.weight; not a dynamic-4D checkpoint")
    last = max(idx)
    w, b = f"gs_head.proj_gs.{last}.weight", f"gs_head.proj_gs.{last}.bias"
    if b not in model_sd:
        raise KeyError(f"checkpoint has {w} but no {b}")
    return w, b


def optimizer_ids(ck: dict) -> dict[str, int]:
    """Map parameter names to AdamW state ids.

    train_4d builds its optimizer from the trainable parameters in ``named_parameters``
    order, head parameters first, then backbone parameters (one or two groups over the
    same flat list), and saves the same parameters in ``named_parameters`` order as
    ``ck["model"]``. State ids follow that flat order (as in
    ``_carryover_optimizer_state``)."""
    names = list(ck["model"].keys())
    flat = [n for n in names if is_head(n)] + [n for n in names if not is_head(n)]
    ids = [i for g in ck["optimizer"]["param_groups"] for i in g["params"]]
    if len(ids) != len(flat):
        raise ValueError(f"optimizer holds {len(ids)} parameters but the model dict has "
                         f"{len(flat)}; cannot map state ids to names")
    return dict(zip(flat, ids))


def _state_for(opt_state: dict, pid: int):
    for key in (pid, str(pid)):
        if key in opt_state:
            return opt_state[key]
    return None


def check_contract(ck: dict, n_out: int) -> None:
    """Assert the projection width matches the motion degrees in the checkpoint contract."""
    dec = (ck.get("contract") or {}).get("decode") or {}
    if "ms3_deg" not in dec or "omega_deg" not in dec:
        print("[reset_color] contract carries no motion degrees; skipping width check")
        return
    d4 = 13 + 3 * int(dec["ms3_deg"]) + 3 * int(dec["omega_deg"])
    if n_out not in (d4, d4 + 1):     # +1: optional static-bit channel
        raise ValueError(f"projection has {n_out} output channels, expected {d4} "
                         f"(or {d4 + 1} with the static bit) for ms3_deg={dec['ms3_deg']}, "
                         f"omega_deg={dec['omega_deg']}")
    if dec.get("gs_pixel_color"):
        print("[reset_color] note: the parent was already trained with gs_pixel_color")


def reset_color(ck: dict) -> list[tuple[str, float, float]]:
    """Zero the rgb rows in place; return (tensor, |rows| before, |rows| after) per edit."""
    model_sd = ck["model"]
    w_name, b_name = final_projection_names(model_sd)
    n_out = model_sd[w_name].shape[0]
    if model_sd[b_name].shape != (n_out,) or n_out < RGB.stop:
        raise ValueError(f"unexpected projection shapes {tuple(model_sd[w_name].shape)} / "
                         f"{tuple(model_sd[b_name].shape)}")
    check_contract(ck, n_out)

    opt = ck.get("optimizer")
    if not isinstance(opt, dict) or "state" not in opt:
        raise ValueError("checkpoint has no optimizer state; the dense stage resumes AdamW "
                         "moments, so a train_4d checkpoint is required")
    ids = optimizer_ids(ck)
    for name, pid in ids.items():      # every mapped state must match its parameter
        st = _state_for(opt["state"], pid)
        if st is not None and "exp_avg" in st and st["exp_avg"].shape != model_sd[name].shape:
            raise ValueError(f"state id {pid} has shape {tuple(st['exp_avg'].shape)} but "
                             f"{name} is {tuple(model_sd[name].shape)}; id mapping is wrong")

    edits = []

    def zero(label: str, t: torch.Tensor) -> None:
        before = t[RGB].float().norm().item()
        t[RGB].zero_()
        edits.append((label, before, t[RGB].float().norm().item()))

    for name in (w_name, b_name):
        zero(f"model[{name}][8:11]", model_sd[name])
        st = _state_for(opt["state"], ids[name])
        if st is None:
            raise KeyError(f"no AdamW state for {name} (id {ids[name]})")
        for key in ("exp_avg", "exp_avg_sq"):
            zero(f"optimizer.state[{ids[name]}][{key}][8:11] ({name})", st[key])
    return edits


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("input", help="train_4d checkpoint (step_XXXXXX.pt or latest.pt)")
    ap.add_argument("output", nargs="?", help="where to write the modified checkpoint")
    ap.add_argument("--check", action="store_true",
                    help="print what would change and exit without writing")
    ap.add_argument("--overwrite", action="store_true", help="replace an existing output file")
    args = ap.parse_args()
    if not args.check and not args.output:
        ap.error("output is required unless --check is given")
    if args.output and os.path.exists(args.output) and not args.overwrite and not args.check:
        ap.error(f"{args.output} exists; pass --overwrite to replace it")

    ck = torch.load(args.input, map_location="cpu", weights_only=True)
    for key in ("step", "model", "optimizer", "scheduler"):
        if key not in ck:
            sys.exit(f"{args.input} is missing '{key}'; expected a train_4d checkpoint")
    edits = reset_color(ck)
    print(f"[reset_color] {args.input}: step {int(ck['step'])}")
    for label, before, after in edits:
        print(f"[reset_color]   {label}: norm {before:.6g} -> {after:.6g}")
    if args.check:
        print("[reset_color] --check: nothing written")
        return
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    tmp = args.output + ".tmp"
    torch.save(ck, tmp)
    os.replace(tmp, args.output)
    print(f"[reset_color] wrote {args.output}")


if __name__ == "__main__":
    main()
