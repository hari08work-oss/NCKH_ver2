import random
import numpy as np
try:
    import torch
except Exception:
    torch = None


def set_seed(seed: int = 42):
    """Đặt seed cho Python, numpy và torch (nếu có)."""
    random.seed(seed)
    np.random.seed(seed)
    if torch is not None:
        try:
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
        except Exception:
            pass
