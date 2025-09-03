---
applyTo: "src/api/**/*.py"
---

- Flask app phải có `/health`, `/predict`.
- Validator input (kiểm tra MIME, kích thước file, modality).
- Model nạp sẵn khi app khởi động; giới hạn số worker hợp lý; log tối giản.
- Trả mask dạng ảnh (PNG) + JSON (runtime_ms, optional dice_est).
- Viết test route bằng pytest + client fixture.
