Mục tiêu: Xuất mô hình.

Hãy tạo `src/infer/export.py` để:
- Xuất PyTorch → TorchScript + ONNX (dynamic axes).
- Xuất Keras → SavedModel.
- Kèm script CLI nhỏ để export từ checkpoint đường dẫn trong config.
- Test smoke xuất mô hình toy.
- Thêm README đoạn hướng dẫn xuất mô hình.