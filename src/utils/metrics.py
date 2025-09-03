import numpy as np


def dice_score(pred: np.ndarray, target: np.ndarray, eps: float = 1e-6) -> float:
    """Tính Dice score giữa hai mask nhị phân (0/1 hoặc 0/255)."""
    p = (pred > 0).astype(np.int32)
    t = (target > 0).astype(np.int32)
    inter = (p * t).sum()
    return (2.0 * inter + eps) / (p.sum() + t.sum() + eps)


def iou_score(pred: np.ndarray, target: np.ndarray, eps: float = 1e-6) -> float:
    p = (pred > 0).astype(np.int32)
    t = (target > 0).astype(np.int32)
    inter = (p * t).sum()
    union = p.sum() + t.sum() - inter
    return (inter + eps) / (union + eps)
