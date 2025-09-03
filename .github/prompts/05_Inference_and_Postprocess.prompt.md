Mục tiêu: Suy luận + hậu xử lý.

Hãy tạo:
1) `src/infer/predictor.py`: load model, `predict(image_or_volume, model="unet|transformer")`.
2) Hậu xử lý: morphology open/close, optional CRF; threshold theo cấu hình từ optimize.
3) `src/utils/viz.py`: overlay mask lên ảnh gốc (grayscale hoặc 3 kênh).
4) `tests/test_predictor.py`: kiểm tra shape/kiểu dữ liệu đầu ra, và pipeline hậu xử lý.
