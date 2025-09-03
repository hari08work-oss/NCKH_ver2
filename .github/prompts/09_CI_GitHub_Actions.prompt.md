Mục tiêu: CI cơ bản.

Hãy tạo `.github/workflows/ci.yml`:
- Triggers: push, pull_request.
- Python 3.10; cache pip.
- Chạy ruff/flake8, mypy (strict tối thiểu cho src/optim, src/infer, src/api), pytest -q.
- Lưu báo cáo coverage làm artifact.
- Thêm README đoạn giải thích CI.