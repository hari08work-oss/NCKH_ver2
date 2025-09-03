Mục tiêu: Tối ưu siêu tham số bằng MFWOA (đa nhiệm).

Hãy tạo:
1) `src/optim/search_spaces.py`: lr, batch_size, depth, filters, loss_mix, aug_strength, threshold.
2) `src/optim/mfwoa.py`: MFWOA (skill factor), API `optimize(...)`.
3) `src/train/objective.py`: `objective_fn(cfg)` huấn luyện rút gọn (3 epoch/256x256), trả Dice val.
4) `tests/test_mfwoa.py`: kiểm tra determinism (seed cố định), không phá vỡ giới hạn tham số.
