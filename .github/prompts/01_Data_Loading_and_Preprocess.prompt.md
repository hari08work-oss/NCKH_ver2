Mục tiêu: Loader + tiền xử lý ảnh y khoa.

Hãy tạo:
1) `src/data/loaders.py`
   - Hàm đọc PNG/JPG bằng OpenCV/PIL.
   - Hàm đọc DICOM series & NIfTI bằng SimpleITK (trả np.ndarray, giữ thứ tự lát cắt đúng).
2) `src/data/transforms.py`
   - Chuẩn hoá cường độ (z-score/min-max), resize (bội số 32), optional CLAHE (X-quang).
   - Augment cơ bản: flip, rotate, shift/scale, elastic (ưu tiên torchvision hoặc albumentations).
3) `tests/test_data_io.py`: unit test giả lập (ảnh nhỏ) cho cả 2 nhánh 2D/3D.
Trả lời bằng tiếng Việt.
