"""Trainer rút gọn dùng để làm objective cho MFWOA.

Script hỗ trợ: chạy demo tìm siêu tham số với MFWOA (`--demo_search`).
"""
from typing import Dict, Any
import argparse
import random
import time
import math
import numpy as np

from src.optim.mfwoa import optimize
from src.optim.search_spaces import default_search_space
from src.models.transformer_seg import SimpleTransformerSeg


def _dummy_train_once(cfg: Dict[str, Any]) -> float:
    """Huấn luyện rút gọn: trả về Dice giả lập (sử dụng seed để tái lập).

    Hàm giả lập để MFWOA tối ưu.
    """
    #simulate: higher lr or filters sometimes better; dùng một số nhiễu
    seed = int(cfg.get('filters', 32) + cfg.get('batch_size', 4) + int(cfg.get('lr', 1e-4)*1e6))
    random.seed(seed)
    base = 0.5 + (math.log10(cfg.get('lr', 1e-4)) + 4) * 0.02
    base += (cfg.get('filters', 32)-16)/200
    #penalty too large batch
    base -= max(0, (cfg.get('batch_size', 4)-8))*0.01
    score = base + random.uniform(-0.02, 0.02)
    return score


def objective_fn(cfg: Dict[str, Any]) -> float:
    # chuyển một số giá trị kiểu
    return _dummy_train_once(cfg)


def run_demo_search(n_iters=20):
    space = default_search_space()
    best_cfg, best_score = optimize(objective_fn, space, n_iters=n_iters, seed=42)
    print('Best score', best_score)
    print('Best cfg', best_cfg)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--demo_search', action='store_true')
    parser.add_argument('--iters', type=int, default=20)
    args = parser.parse_args()
    if args.demo_search:
        run_demo_search(args.iters)
