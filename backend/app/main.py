import io
import os
import json
import uuid
from datetime import datetime
from typing import List, Dict

from fastapi import FastAPI, Request, UploadFile, File, HTTPException, status, Form
from fastapi.responses import RedirectResponse, HTMLResponse, PlainTextResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.templating import Jinja2Templates

from .config import settings
from .storage import S3Storage
from .ocr import ocr_image, allowed_image

app = FastAPI(title="OCR SaaAS", version="1.1.0")

# === Simple in-memory session credits (reset on page refresh) ===
import time
from collections import OrderedDict

SESSION_TTL = 3600  # seconds
SESSIONS = OrderedDict()

def _purge_sessions():
    now = time.time()
    for sid in list(SESSIONS.keys()):
        if now - SESSIONS[sid]["ts"] > SESSION_TTL:
            SESSIONS.pop(sid, None)

def new_session_id():
    _purge_sessions()
    sid = uuid.uuid4().hex
    SESSIONS[sid] = {"remaining": 3, "ts": time.time()}
    return sid

def use_credit(sid: str) -> bool:
    _purge_sessions()
    obj = SESSIONS.get(sid)
    if not obj:
        return False
    if obj["remaining"] <= 0:
        return False
    obj["remaining"] -= 1
    obj["ts"] = time.time()
    return True

# Templates & Static
templates = Jinja2Templates(directory=str(os.path.join(os.path.dirname(__file__), "templates")))
static_path = os.path.join(os.path.dirname(__file__), "static")
app.mount("/static", StaticFiles(directory=static_path), name="static")

# Storage
storage = S3Storage(
    bucket=settings.S3_BUCKET,
    endpoint_url=settings.S3_ENDPOINT_URL,
    region_name=settings.S3_REGION,
)

@app.get("/healthz", response_class=PlainTextResponse)
async def healthz():
    return "ok"

@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    items = storage.list_items(limit=50)
    sid = new_session_id()
    return templates.TemplateResponse("index.html", {"request": request, "items": items, "bucket": settings.S3_BUCKET, "sid": sid})

@app.post("/upload", response_class=RedirectResponse, status_code=status.HTTP_302_FOUND)
async def upload_image(sid: str = Form(...), file: UploadFile = File(...)):
    if not allowed_image(file.content_type):
        raise HTTPException(status_code=400, detail="Unsupported file type. Please upload a PNG or JPEG image.")
    content = await file.read()
    if len(content) == 0:
        raise HTTPException(status_code=400, detail="Empty file.")
    # Enforce per-session limit (3). Refreshing the page issues a new session id.
    if not use_credit(sid):
        raise HTTPException(status_code=429, detail="Limit reached: You have used all 3 conversions. Refresh the page to start a new session.")
    # OCR
    text = ocr_image(content)
    # S3 Keys
    item_id = uuid.uuid4().hex
    safe_name = os.path.basename(file.filename) or "upload.png"
    base = f"items/{item_id}/"
    image_key = base + safe_name
    text_key = base + "ocr.txt"
    meta_key = base + "meta.json"
    storage.upload_bytes(image_key, content, content_type=file.content_type or "application/octet-stream")
    storage.upload_text(text_key, text, content_type="text/plain; charset=utf-8")
    meta = {
        "id": item_id,
        "filename": safe_name,
        "content_type": file.content_type,
        "size": len(content),
        "created_at": datetime.utcnow().isoformat() + "Z",
        "image_key": image_key,
        "text_key": text_key,
        "lang": "eng",
        "text_length": len(text),
        "excerpt": (text[:240] + "…") if len(text) > 240 else text,
    }
    storage.upload_text(meta_key, json.dumps(meta, ensure_ascii=False, indent=2), content_type="application/json")
    url = f"/item/{item_id}"
    return RedirectResponse(url=url, status_code=status.HTTP_302_FOUND)

@app.get("/item/{item_id}", response_class=HTMLResponse)
async def item_detail(item_id: str, request: Request):
    meta = storage.get_item_meta(item_id)
    if meta is None:
        raise HTTPException(status_code=404, detail="Item not found")
    img_url = storage.presign(meta["image_key"], expires_in=3600)
    txt_url = storage.presign(meta["text_key"], expires_in=3600)
    return templates.TemplateResponse("detail.html", {"request": request, "meta": meta, "img_url": img_url, "txt_url": txt_url, "bucket": settings.S3_BUCKET})

@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    if exc.status_code == 429:
        return templates.TemplateResponse("limit.html", {"request": request, "message": exc.detail}, status_code=429)
    return JSONResponse({"detail": exc.detail}, status_code=exc.status_code)
