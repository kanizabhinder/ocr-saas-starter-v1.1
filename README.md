# OCR SaaS v1.1 (FastAPI + Tesseract + OpenCV + MinIO)

**What’s new:** better OCR accuracy, ad slots for monetization, and a per-session conversion limit (3 per page refresh).

## Quick Start
```bash
unzip ocr-saas-starter-v1.1.zip && cd ocr-saas-starter-v1.1
copy .env.example .env  # Windows PowerShell: cp .env.example .env
docker compose up -d --build
# Web UI: http://localhost:8080
# MinIO : http://localhost:9001
```

## Notes
- Replace ad placeholders in `backend/app/templates/base.html` (or include your network script before </body>).
- Accuracy upgrades use OpenCV pre-processing + Tesseract `--oem 3 --psm 6` and pick the best variant by confidence.
- The demo throttle gives **3 conversions** per page view. Refresh to get a new session token.
- For other languages, install `tesseract-ocr-<lang>` in Dockerfile and pass `lang` to `ocr_image()`.
