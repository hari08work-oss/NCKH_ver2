Mục tiêu: UNet (PyTorch) + trainer.

Hãy tạo:
1) `src/models/unet_torch.py`: UNet 1-in-1-out, số filters theo config; init trọng số hợp lý.
2) `src/train/metrics.py`: Dice, IoU (tensor), kèm docstring & test.
3) `src/models/losses.py`: DiceLoss, BCE, Focal, Combo (tham số hóa).
4) `src/train/trainer_torch.py`: vòng lặp train/val:
   - AMP, gradient clipping, early-stopping, checkpoint best theo Dice val.
   - TensorBoard logging.
5) `tests/test_trainer_torch.py`: test 1 epoch toy dataset (tính Dice/IoU hợp lệ).
