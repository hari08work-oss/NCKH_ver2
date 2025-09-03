Mục tiêu: UNet (TF/Keras) tương đương.

Hãy tạo:
1) `src/models/unet_tf.py`: UNet Keras, loss Dice+BCE, metrics Dice/IoU.
2) `src/train/trainer_tf.py`: fit/validate, checkpoint best.
3) `tests/test_trainer_tf.py`: toy dataset 2D, đảm bảo compile/train chạy được.
