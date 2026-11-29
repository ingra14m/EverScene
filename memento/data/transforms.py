import torch
import torch.nn.functional as F


def resize_cover_center_crop(images: torch.Tensor, out_hw: tuple[int, int]) -> torch.Tensor:
    """Resize-to-cover then center-crop a stack of images to ``out_hw``.

    Args:
        images: ``(S, 3, h, w)`` float tensor in [0, 1].
        out_hw: target ``(H, W)`` (both must be multiples of the patch size).

    Returns:
        ``(S, 3, H, W)`` float tensor.
    """
    _, _, h, w = images.shape
    out_h, out_w = out_hw
    scale = max(out_h / h, out_w / w)
    new_h, new_w = round(h * scale), round(w * scale)
    images = F.interpolate(images, size=(new_h, new_w), mode="bilinear", align_corners=False, antialias=True)
    top = (new_h - out_h) // 2
    left = (new_w - out_w) // 2
    return images[:, :, top : top + out_h, left : left + out_w].contiguous()
