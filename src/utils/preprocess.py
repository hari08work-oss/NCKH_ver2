"""Utilities tiền xử lý ảnh: các phép làm sáng / điều chỉnh theo tham số.

Các hàm trả về PIL Image để dễ tích hợp với Dataset hiện tại.
Docstring và chú thích bằng tiếng Việt theo yêu cầu repo.
"""
from typing import Dict, Any, Optional
from PIL import Image, ImageEnhance, ImageFilter
import numpy as np


def apply_pipeline(img: Image.Image, cfg: Optional[Dict[str, Any]] = None) -> Image.Image:
    """Áp dụng chuỗi preprocessing đơn giản lên ảnh xám (PIL Image).

    Tham số cfg (nếu None) dùng mặc định trung tính.

    Supported cfg keys:
      - pre_brightness: additive (-0.25..0.25) interpreted as fraction of 255 to add
      - pre_contrast: multiplier
      - pre_gamma: gamma correction
      - pre_clahe: 0/1 (whether to apply simple CLAHE-like equalization)
      - pre_clahe_clip, pre_clahe_tile: currently not used heavy, kept for compatibility
      - pre_denoise: 0/1 use simple median filter
      - pre_blur_sigma: gaussian blur radius
      - pre_sharpen: sharpen amount (0..1)

    Trả về PIL Image (mode 'L').
    """
    if cfg is None:
        cfg = {}

    # đảm bảo grayscale
    img = img.convert('L')

    # brightness additive
    b_add = float(cfg.get('pre_brightness', 0.0))
    if abs(b_add) > 1e-6:
        arr = np.array(img).astype('float32')
        arr = arr + (b_add * 255.0)
        arr = np.clip(arr, 0, 255).astype('uint8')
        img = Image.fromarray(arr, mode='L')

    # contrast
    c = float(cfg.get('pre_contrast', 1.0))
    if abs(c - 1.0) > 1e-3:
        img = ImageEnhance.Contrast(img).enhance(c)

    # gamma
    g = float(cfg.get('pre_gamma', 1.0))
    if abs(g - 1.0) > 1e-3:
        inv_gamma = 1.0 / g
        lut = [pow(i / 255.0, inv_gamma) * 255 for i in range(256)]
        lut = [int(max(0, min(255, x))) for x in lut]
        img = img.point(lut)

    # simple CLAHE-like (approximate using PIL's ImageOps equalize if requested)
    if int(cfg.get('pre_clahe', 0)):
        try:
            from PIL import ImageOps
            img = ImageOps.equalize(img)
        except Exception:
            pass

    # denoise (median)
    if int(cfg.get('pre_denoise', 0)):
        try:
            img = img.filter(ImageFilter.MedianFilter(size=3))
        except Exception:
            pass

    # blur
    bs = float(cfg.get('pre_blur_sigma', 0.0))
    if bs and bs > 0.01:
        try:
            img = img.filter(ImageFilter.GaussianBlur(radius=bs))
        except Exception:
            pass

    # sharpen (unsharp mask approximation)
    sh = float(cfg.get('pre_sharpen', 0.0))
    if sh and sh > 0.01:
        try:
            # PIL ImageFilter.UnsharpMask(percent, radius, threshold)
            img = img.filter(ImageFilter.UnsharpMask(radius=1, percent=int(sh*150), threshold=3))
        except Exception:
            pass

    return img
