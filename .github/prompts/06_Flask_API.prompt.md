Mục tiêu: Flask API phục vụ suy luận.

Hãy tạo:
1) `src/api/app.py`: 
   - `GET /health` → {"status": "ok"}
   - `POST /predict` nhận PNG/JPG/DICOM/NIfTI (multipart), optional `model`.
   - Trả JSON (runtime_ms, optional dice_est) + mask/overlay (base64 PNG).
2) `tests/test_api.py`: dùng pytest + flask client test /health và /predict (mẫu nhỏ).
3) Thêm README đoạn hướng dẫn chạy Flask cục bộ.

