# Repository Instructions — MFWOA + UNet/Transformer (Medical Image Segmentation)

## Ngôn ngữ & phong cách
- Viết **Python 3.10+**. Tuân thủ **PEP8**, **type hints**, **docstring kiểu Google**, hàm/class **đơn nhiệm** (Clean Code).
- **Luôn phản hồi bằng tiếng Việt** trong Copilot Chat, commit message, và bình luận code do Copilot tạo.

## Phạm vi & mục tiêu
- Bài toán: phân đoạn ảnh y khoa (X-quang/CT) để hỗ trợ phát hiện bệnh.
- Mô hình chính: **UNet/UNet++/UNETR/ViT-UNet** (PyTorch ưu tiên; hỗ trợ TF/Keras nếu được yêu cầu).
- **MFWOA** dùng để **tối ưu siêu tham số** (lr, batch size, depth, filters, loss mix, augment strength, threshold hậu xử lý…).
- Mục tiêu: Dice/IoU cao, huấn luyện tái lập, đóng gói suy luận (Flask), CI/CD với GitHub Actions + AWS.

## Thư viện phải ưu tiên
- DL/ML: **PyTorch**, **TensorFlow/Keras**, **scikit-learn** (metrics, split, model utils).
- Xử lý ảnh: **OpenCV**, **Pillow (PIL)**, **scikit-image**, **Mahotas**, **SimpleITK** (DICOM/NIfTI).
- Tiện ích: `numpy`, `pandas`, `albumentations` (nếu cần augment), `matplotlib` cho debug hình.

## Ràng buộc kiến trúc & tài liệu
- **BẮT BUỘC** tuân thủ `docs/detailed-design.md`. Nếu mâu thuẫn giữa yêu cầu chat và thiết kế, **ưu tiên thiết kế**.
- Cấu trúc mã chuẩn (tham khảo, giữ đúng đường dẫn khi sinh code):
  - `src/data/` (loaders SimpleITK cho DICOM/NIfTI, OpenCV/PIL cho PNG/JPG; transforms/augment/CLAHE)
  - `src/models/` (UNet/Transformer cho PyTorch & TF; `losses.py`)
  - `src/train/` (trainer_torch/trainer_tf; `metrics.py` cho Dice, IoU; early-stop, checkpoint)
  - `src/optim/` (MFWOA, `search_spaces.py`)
  - `src/infer/` (predictor, hậu xử lý morphology/CRF, `export.py` ONNX/TorchScript/SavedModel)
  - `src/api/` (Flask app: `/health`, `/predict`)
  - `src/utils/` (seed, viz overlay, I/O S3)
  - `tests/` (pytest cho loader, transforms, losses/metrics, trainer, MFWOA, API)
- Ghi log TensorBoard; không log dữ liệu nhạy cảm; loại bỏ DICOM tags nhạy cảm khi debug.

## Huấn luyện & đánh giá
- Loss: Dice, BCE, Focal, Combo (theo cấu hình).
- Metrics bắt buộc: **Dice, IoU**; có thể bổ sung Precision/Recall, HD95.
- Hỗ trợ: k-fold CV, AMP, gradient clipping, early-stop, best-checkpoint theo Dice/IoU.

## MFWOA
- `optim/mfwoa.py`: triển khai MFWOA đa nhiệm (skill factor), API: `optimize(objective_fn, search_space, n_iters, seed, ...)`.
- `optim/search_spaces.py`: định nghĩa tham số và miền giá trị; cho phép ràng buộc/quan hệ giữa tham số.
- `objective_fn`: train rút gọn (few epochs / low-res) để ước lượng nhanh; trả về Dice/IoU val.

## Suy luận & Flask
- `api/app.py` (Flask): 
  - `GET /health` → `{"status":"ok"}`
  - `POST /predict` nhận PNG/JPG/DICOM/NIfTI, tham số `model=unet|transformer`, trả mask (PNG) + JSON (Dice ước lượng, thời gian).
- Hậu xử lý: morphology (open/close), CRF, threshold từ config.

## DevOps (GitHub Actions + AWS)
- `.github/workflows/ci.yml`: ruff/flake8, mypy (mức cơ bản), pytest (coverage ≥ 80% cho optim/infer/api), cache pip; (tuỳ chọn) build Docker.
- `.github/workflows/deploy.yml`: build & push Docker lên **AWS ECR** (OIDC), triển khai **ECS Fargate** (hoặc Lambda/API Gateway nếu app nhỏ). Artefacts mô hình trên **S3**, secrets qua **AWS SSM Parameter Store**. Không commit secrets.

## Chất lượng & test
- Bắt buộc unit test cho: loaders (DICOM/NIfTI), transforms, losses/metrics, predictor, MFWOA (determinism, biên), Flask `/predict`.
- Thêm docstring, type hints, và ví dụ tối thiểu cho mỗi public function/class.

