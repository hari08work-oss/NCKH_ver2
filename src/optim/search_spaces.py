"""Định nghĩa không gian tìm kiếm cho MFWOA.

Bao gồm các tham số: lr, batch_size, depth (ví dụ), filters, threshold hậu xử lý.
"""
from typing import Dict, Tuple, Any


def default_search_space() -> Dict[str, Tuple[Any, Any, str]]:
    # (low, high, type)
    # Mặc định mới: tìm kiếm tập trung vào TIỀN XỬ LÝ ẢNH
    return {
        'pre_brightness': (-0.25, 0.25, 'float'),
        'pre_contrast': (0.7, 1.4, 'float'),
        'pre_gamma': (0.7, 1.6, 'float'),
        'pre_clahe': (0, 1, 'choice'),
        'pre_clahe_clip': (1.0, 8.0, 'float'),
        'pre_clahe_tile': (4, 16, 'choice'),
        'pre_denoise': (0, 1, 'choice'),
        'pre_blur_sigma': (0.0, 1.5, 'float'),
        'pre_sharpen': (0.0, 1.0, 'float'),
        'post_threshold': (0.1, 0.8, 'float'),
    }
