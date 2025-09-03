"""Cài đặt MFWOA tối giản để tối ưu siêu tham số.

API: optimize(objective_fn, search_space, n_iters, seed)
 - objective_fn(config) -> score (higher tốt hơn)
 - search_space: dict tên -> (low, high, type)
"""
from typing import Dict, Any, Tuple
import random
import math


def _sample_uniform(low, high, p_type):
    if p_type == 'int':
        return random.randint(low, high)
    return random.uniform(low, high)


def optimize(objective_fn, search_space: Dict[str, Tuple[Any, Any, str]], n_iters: int = 20, seed: int = 0):
    """Tối giản MFWOA: duyệt ngẫu nhiên + local search nhỏ.

    Trả về best_config, best_score
    """
    random.seed(seed)
    best_cfg = None
    best_score = -float('inf')

    # khởi tạo quần thể ngẫu nhiên
    pop = []
    for _ in range(min(10, n_iters)):
        cfg = {}
        for k, (low, high, p_type) in search_space.items():
            cfg[k] = _sample_uniform(low, high, p_type)
        pop.append(cfg)

    for it in range(n_iters):
        # chọn cá thể
        cur = random.choice(pop)
        score = objective_fn(cur)
        if score > best_score:
            best_score = score
            best_cfg = cur.copy()

        # local perturbation
        new = cur.copy()
        for k, (low, high, p_type) in search_space.items():
            if random.random() < 0.3:
                if p_type == 'int':
                    step = max(1, int((high - low) * 0.05))
                    new[k] = max(low, min(high, new[k] + random.randint(-step, step)))
                else:
                    span = (high - low) * 0.05
                    new[k] = max(low, min(high, new[k] + random.uniform(-span, span)))

        pop.append(new)
        if len(pop) > 50:
            pop.pop(0)

    return best_cfg, best_score
