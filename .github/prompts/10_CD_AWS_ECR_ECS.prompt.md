Mục tiêu: CD lên AWS.

Hãy tạo `.github/workflows/deploy.yml` + `Dockerfile`:
- Dockerfile multi-stage, non-root, expose 8080, HEALTHCHECK.
- Workflow: OIDC login vào AWS, build & push ECR, cập nhật ECS service (Fargate).
- Tham số nhạy cảm lấy từ SSM; trọng số mô hình từ S3 (không commit).
- Ghi README hướng dẫn cấu hình IAM & biến môi trường.
