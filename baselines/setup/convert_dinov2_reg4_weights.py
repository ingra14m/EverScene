#!/usr/bin/env python3
"""Produce ``dinov2_vitb14_reg4_pretrain.pth`` without reaching dl.fbaipublicfiles.com.

StreamSplat's encoder is a frozen pretrained DINOv2-with-registers ViT-B/14 -- the
released StreamSplat checkpoint contains only decoder / gs_predictor /
gaussian_upsampler weights, no encoder -- so the backbone has to come from
somewhere. Its loader fetches the original-format ``.pth`` from
``dl.fbaipublicfiles.com``; where that host is unreachable, this rebuilds the same
tensors from the official HuggingFace release.

Two gates, because a silently wrong remap would produce plausible-looking
garbage features rather than an error:

  GATE 1  the result loads into the original ``DinoVisionTransformer`` with
          ``strict=True`` -- all 175 keys, all shapes.
  GATE 2  every shared tensor agrees to 1e-5 with timm's INDEPENDENTLY produced
          conversion of the same weights (``timm/vit_base_patch14_reg4_dinov2``).
          The single expected disagreement is ``cls_token``: timm builds its ViT
          with ``no_embed_class=True`` and folds the class positional embedding
          into the token, so the identity
              timm.cls_token == hf.cls_token + hf.pos_embed[:, 0]
          must hold exactly (max|diff| = 0.0), which confirms that the HF layout
          is the one the original module wants and that neither conversion has
          drifted.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

HF_MODEL = "facebook/dinov2-with-registers-base"
TIMM_MODEL = "timm/vit_base_patch14_reg4_dinov2.lvd142m"
FILENAME = "dinov2_vitb14_reg4_pretrain.pth"


def fetch(url: str, dest: Path) -> Path:
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["curl", "-sSL", "-o", str(dest), url], check=True)
    return dest


def remap(hf: dict) -> dict:
    """HF transformers layout (224 keys) -> original DINOv2 layout (175 keys)."""
    out = {
        "cls_token": hf["embeddings.cls_token"],
        "register_tokens": hf["embeddings.register_tokens"],
        "pos_embed": hf["embeddings.position_embeddings"],
        "patch_embed.proj.weight": hf["embeddings.patch_embeddings.projection.weight"],
        "patch_embed.proj.bias": hf["embeddings.patch_embeddings.projection.bias"],
        "norm.weight": hf["layernorm.weight"],
        "norm.bias": hf["layernorm.bias"],
    }
    layers = 1 + max(int(k.split(".")[2]) for k in hf if k.startswith("encoder.layer."))
    for i in range(layers):
        src, dst = f"encoder.layer.{i}.", f"blocks.{i}."
        for suffix in ("weight", "bias"):
            out[dst + f"norm1.{suffix}"] = hf[src + f"norm1.{suffix}"]
            out[dst + f"norm2.{suffix}"] = hf[src + f"norm2.{suffix}"]
            # HF keeps q/k/v separate; the original packs them into one qkv
            out[dst + f"attn.qkv.{suffix}"] = torch.cat(
                [hf[src + f"attention.attention.{p}.{suffix}"]
                 for p in ("query", "key", "value")], dim=0)
            out[dst + f"attn.proj.{suffix}"] = hf[src + f"attention.output.dense.{suffix}"]
            out[dst + f"mlp.fc1.{suffix}"] = hf[src + f"mlp.fc1.{suffix}"]
            out[dst + f"mlp.fc2.{suffix}"] = hf[src + f"mlp.fc2.{suffix}"]
        out[dst + "ls1.gamma"] = hf[src + "layer_scale1.lambda1"]
        out[dst + "ls2.gamma"] = hf[src + "layer_scale2.lambda1"]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--streamsplat_root", default="third_party/StreamSplat")
    parser.add_argument("--work", default=tempfile.gettempdir() + "/dinov2_reg4")
    parser.add_argument("--out", nargs="*", default=[
        os.path.join(torch.hub.get_dir(), "checkpoints")],
        help="torch hub cache dirs to write into (default: the torch hub checkpoint "
             "dir, which honours TORCH_HOME); the loader finds it by basename")
    parser.add_argument("--skip_timm_gate", action="store_true")
    args = parser.parse_args()

    sys.path.insert(0, args.streamsplat_root)
    from safetensors.torch import load_file
    from encoders.dinov2.models import vision_transformer as vits  # noqa: E402

    work = Path(args.work)
    hf = load_file(fetch(f"https://huggingface.co/{HF_MODEL}/resolve/main/model.safetensors",
                         work / "hf_reg4.safetensors"))
    converted = remap(hf)

    model = vits.__dict__["vit_base"](patch_size=14, num_register_tokens=4, img_size=518,
                                      init_values=1.0, block_chunks=0)
    model.load_state_dict(converted, strict=True)
    print(f"GATE 1 strict load into DinoVisionTransformer: OK ({len(converted)} keys)")

    if not args.skip_timm_gate:
        timm = load_file(fetch(f"https://huggingface.co/{TIMM_MODEL}/resolve/main/model.safetensors",
                               work / "timm_reg4.safetensors"))
        timm["register_tokens"] = timm.pop("reg_token")
        shared = [k for k in converted if k in timm and k not in ("pos_embed", "cls_token")]
        bad = [k for k in shared
               if not torch.allclose(converted[k].float(), timm[k].float(), atol=1e-5)]
        if bad:
            raise AssertionError(f"disagrees with timm's conversion on {bad[:5]}")
        if not torch.allclose(converted["pos_embed"][:, 1:].float(),
                              timm["pos_embed"].float(), atol=1e-5):
            raise AssertionError("pos_embed patch rows disagree with timm")
        folded = (timm["cls_token"].float()
                  - converted["cls_token"].float()
                  - converted["pos_embed"][:, :1].float()).abs().max()
        if folded > 1e-6:
            raise AssertionError(
                f"the no_embed_class identity does not hold (max|diff|={folded:.2e}); "
                "the two conversions disagree in a way this script cannot explain")
        print(f"GATE 2 vs timm's independent conversion: {len(shared)} tensors agree; "
              f"cls_token differs by exactly the folded positional row (max|diff|={folded:.1e})")

    for directory in args.out:
        Path(directory).mkdir(parents=True, exist_ok=True)
        torch.save(converted, Path(directory) / FILENAME)
        print(f"wrote {Path(directory) / FILENAME}")


if __name__ == "__main__":
    main()
