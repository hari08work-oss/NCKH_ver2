---
applyTo: ".github/workflows/*.yml"
---

- CI: ruff/flake8, mypy (basic), pytest, cache pip; chạy trên ubuntu-latest; Python 3.10.
- CD: login ECR (OIDC), build & push image, cập nhật ECS service; biến môi trường từ SSM; mô hình lấy từ S3; không commit secrets.
