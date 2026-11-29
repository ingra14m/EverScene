"""One render-dump layout shared by every baseline evaluator.

Every method writes the same directory shape, and the saved PNG is the image the
metric actually saw.

THE SAVED PNG IS THE SCORED PIXEL. The evaluators quantize to PNG-8 before
computing metrics (``memento.evaluation.metrics.png8``, matching torchvision's
half-up uint8 path), so a dump taken after that call is byte-identical to the tensor
that produced the recorded PSNR. Passing pre-quantization floats here would give a
picture that scores slightly differently from the recorded number.

Layout, per method output directory:

    renders/<dataset>_<clip>/t000.png    the prediction, as scored
    gt/<dataset>_<clip>/t000.png         the ground truth, as scored
    compare/<dataset>_<clip>.png         contact sheet, 8 targets, GT over pred
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw


def _to_uint8(tensor: torch.Tensor) -> np.ndarray:
    """[3,H,W] in [0,1] -> HWC uint8, half-up, the same rounding png8 applies."""
    array = tensor.detach().float().clamp(0, 1).permute(1, 2, 0).cpu().numpy()
    return (array * 255.0 + 0.5).astype(np.uint8)


def dump_scored_renders(pred: torch.Tensor, target: torch.Tensor, out_dir: Path,
                        dataset: str, clip: str, method: str,
                        frame_labels: list[str] | None = None,
                        sheet_columns: int = 8) -> None:
    """Write every scored prediction and its ground truth, plus a contact sheet.

    ``pred`` and ``target`` are [T,3,H,W] in [0,1] and must ALREADY be the tensors
    handed to the metric functions -- see the module docstring.
    """
    if pred.shape != target.shape:
        raise ValueError(f"{dataset}/{clip}: pred {tuple(pred.shape)} vs "
                         f"target {tuple(target.shape)}")
    key = f"{dataset}_{clip}"
    render_dir = out_dir / "renders" / key
    gt_dir = out_dir / "gt" / key
    render_dir.mkdir(parents=True, exist_ok=True)
    gt_dir.mkdir(parents=True, exist_ok=True)

    labels = frame_labels or [f"t{i:03d}" for i in range(pred.shape[0])]
    for i in range(pred.shape[0]):
        Image.fromarray(_to_uint8(pred[i])).save(render_dir / f"{labels[i]}.png")
        Image.fromarray(_to_uint8(target[i])).save(gt_dir / f"{labels[i]}.png")

    columns = min(sheet_columns, pred.shape[0])
    picks = np.linspace(0, pred.shape[0] - 1, columns).round().astype(int).tolist()
    tile_h, tile_w = pred.shape[-2:]
    label_h = 22
    sheet = Image.new("RGB", (columns * tile_w, 2 * (tile_h + label_h)), "white")
    draw = ImageDraw.Draw(sheet)
    for column, index in enumerate(picks):
        for row, (name, tensor) in enumerate((("GT", target[index]),
                                              (method, pred[index]))):
            top = row * (tile_h + label_h)
            sheet.paste(Image.fromarray(_to_uint8(tensor)), (column * tile_w, top + label_h))
            draw.text((column * tile_w + 4, top + 4),
                      f"{name}  {labels[index]}", fill="black")
    sheet_dir = out_dir / "compare"
    sheet_dir.mkdir(parents=True, exist_ok=True)
    sheet.save(sheet_dir / f"{key}.png", compress_level=2)


def to_scoring_grid(pred: torch.Tensor, shape: tuple[int, int]) -> torch.Tensor:
    """Resample a prediction rendered at a method's NATIVE resolution onto the
    common scoring grid.

    Every baseline is run in the configuration its authors ship -- which means the
    input resolution differs per method (CUT3R crops to a 512 long edge, FSM's
    released checkpoint is ``patch8_res256``, Memento renders at the harness shape).
    Scoring them against each other still requires one grid, so the PREDICTION is
    resampled here and the GT is left untouched at the harness shape.

    THE BIAS THIS INTRODUCES. Upsampling a low-resolution prediction blurs it, and
    LPIPS is very sensitive to that blur. Part of the resulting penalty is the
    model's real limitation (a 256-native method genuinely cannot resolve more
    detail) and part is interpolation the protocol added, so results whose native
    shape differs from the scoring shape should report both shapes. Resampling the
    GT down to the method's grid instead would remove the interpolation penalty but
    would score every method on a different number of pixels, which is worse.

    Bilinear + antialias, matching torchvision's ``Resize`` default for downscales;
    a no-op (identity, not a copy) when the shapes already agree.
    """
    if pred.ndim != 4:
        raise ValueError(f"expected [N,3,H,W], got {tuple(pred.shape)}")
    if tuple(pred.shape[-2:]) == tuple(shape):
        return pred
    return torch.nn.functional.interpolate(
        pred.float(), size=tuple(shape), mode="bilinear",
        align_corners=False, antialias=True).clamp_(0.0, 1.0)
