"""API HTTP: POST /ocr nhận file ảnh/PDF → trả JSON trích xuất.

Chạy: python run_api.py   (hoặc uvicorn api:app --host 0.0.0.0 --port 8002)
Gọi:  curl -F "file=@a.jpg" http://localhost:8002/ocr
"""

from functools import lru_cache
from pathlib import Path
import shutil
import tempfile
import time

from fastapi import FastAPI, File, HTTPException, Query, UploadFile

from logger import logger, request_id_context
from main import SUPPORTED_SUFFIXES, load_templates, run_flow
from qwen_ocr import QwenOCR

app = FastAPI(title="OCR GPKD")


@lru_cache(maxsize=1)
def _resources():
    """Dùng chung engine OCR và template cho mọi request."""
    return QwenOCR(), load_templates()


@app.get("/health")
def health():
    return {"status": "ok"}


# def (không async): run_flow chạy đồng bộ, FastAPI tự đưa vào threadpool.
@app.post("/ocr")
def ocr(file: UploadFile = File(...),
        include_text: bool = Query(False, description="Trả kèm câu trả lời thô của model")):
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise HTTPException(400, f"Định dạng không hỗ trợ: {suffix or '(không có đuôi)'}; "
                                 f"chấp nhận {sorted(SUPPORTED_SUFFIXES)}")
    engine, templates = _resources()
    started = time.perf_counter()
    req_token = request_id_context.set(Path(file.filename or "upload").name)
    try:
        with tempfile.TemporaryDirectory(prefix="ocr_api_") as tmp:
            # Giữ tên file gốc: run_flow dùng tên file làm idRequest trong log.
            source = Path(tmp) / (Path(file.filename).name or f"upload{suffix}")
            with source.open("wb") as f:
                shutil.copyfileobj(file.file, f)
            size_bytes = source.stat().st_size
            size_str = f"{size_bytes / 1_048_576:.2f} MB" if size_bytes >= 1_048_576 else f"{size_bytes / 1024:.1f} KB"
            logger.info(f"API nhận file {file.filename} ({size_str}, model={engine.model})")
            try:
                result = run_flow(source, Path(tmp) / "out", engine, templates)
            except ValueError as e:
                raise HTTPException(422, str(e)) from e
            except Exception as e:  # noqa: BLE001 - đã ghi log trong run_flow
                raise HTTPException(500, f"Xử lý thất bại: {e}") from e
        elapsed = round(time.perf_counter() - started, 2)
        logger.info(f"API hoàn tất {file.filename} ({result['pages']} trang, model={engine.model}) trong {elapsed:.2f}s")
    finally:
        request_id_context.reset(req_token)
    body = {
        "filename": file.filename,
        "pages": result["pages"],
        "seconds": elapsed,
        "extracted": result["extracted"],
    }
    if include_text:
        body["text"] = result["text"]
    return body
