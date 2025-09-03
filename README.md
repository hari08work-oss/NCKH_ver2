# Dự án: MFWOA tối ưu tiền xử lý ảnh cho phân đoạn X-quang/CT

Tài liệu ngắn bằng tiếng Việt. Skeleton này minh họa một cách tiếp cận trong đó MFWOA
được dùng để TỐI ƯU các tham số TIỀN XỬ LÝ / ADJUSTMENT ảnh (brightness, contrast, gamma,
CLAHE, denoise, blur, sharpen, hậu xử lý như threshold/min_area/NMS) để cải thiện
kết quả phân đoạn của một mô hình (UNet/Transformer). Mô hình vẫn được huấn luyện theo
quy trình thông thường; MFWOA giúp tìm pipeline ảnh + hậu xử lý tốt nhất cho Dice/IoU.

Skeleton này cung cấp:

- Flask API: `src/api/app.py` (endpoints `/health`, `/predict`)
- Mô hình Transformer segmentation (stub) `src/models/transformer_seg.py`
- MFWOA tối giản: `src/optim/mfwoa.py` và không gian tìm kiếm `src/optim/search_spaces.py` (mặc định tập trung tiền xử lý ảnh)
- Trainer rút gọn `src/train/train.py` dùng làm objective cho MFWOA
- Predictor để suy luận `src/infer/predictor.py`
- Loader, metrics, seed utilities

Hướng dẫn nhanh:

1. Tạo môi trường Python 3.10+
2. Cài đặt: `pip install -r requirements.txt`
3. Chạy API: `python -m src.api.app`
4. Chạy MFWOA demo (search preprocessing params): `python -m src.train.train --demo_search`

Chi tiết về tiền xử lý được tối ưu:

- Các tham số tiền xử lý được MFWOA tối ưu có tiền tố `pre_` trong `SEARCH_SPACE`.
	Ví dụ: `pre_brightness`, `pre_contrast`, `pre_gamma`, `pre_clahe`, `pre_denoise`,
	`pre_blur_sigma`, `pre_sharpen`.
- Khi MFWOA đánh giá một cấu hình, runner sẽ gắn `task['preproc_cfg']` và
	`SegDataset` trong `src/train/trainer.py` sẽ áp dụng pipeline `src/utils/preprocess.py`
	trước khi chuyển ảnh sang tensor. Điều này cho phép MFWOA tối ưu trực tiếp các
	bước làm sáng / điều chỉnh ảnh để tối đa hóa Dice/IoU trên tập validation.

Lưu ý:
- Thư viện khuyến nghị: `opencv-python`, `scikit-image` giúp nâng cao chất lượng
	các bước morphology/regionprops; đã được đưa vào `requirements.txt`.
- Để chạy trên dữ liệu thực, chuẩn hoá manifest `train.csv`/`val.csv` theo format
	`image_path,mask_path` hoặc sử dụng `manifest.csv` như trong runner demo.

Ghi chú: Đây là skeleton để phát triển tiếp. Các mô-đun huấn luyện và dataset là ví dụ, cần thay dữ liệu thực và tham số để đạt hiệu quả.
