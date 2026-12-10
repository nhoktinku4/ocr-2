"""Đọc ảnh và render từng trang PDF trong giới hạn kích thước."""

import math
import os
from pathlib import Path

import cv2
import numpy as np

PDF_DPI = int(os.getenv("PDF_DPI", "300"))
MAX_PREPROCESS_PIXELS = int(os.getenv("MAX_PREPROCESS_PIXELS", "40000000"))  # giới hạn khi render trang PDF


def iter_pdf_images(pdf_path, dpi=PDF_DPI, max_pixels=MAX_PREPROCESS_PIXELS):
    """Giới hạn kích thước ngay khi render từng trang PDF bằng PyMuPDF."""
    if not math.isfinite(dpi) or dpi <= 0:
        raise ValueError("dpi phải là số hữu hạn lớn hơn 0.")
    if not isinstance(max_pixels, int) or max_pixels <= 0:
        raise ValueError("max_pixels phải là số nguyên dương.")
    import pymupdf

    with pymupdf.open(str(pdf_path)) as document:
        if not document.is_pdf:
            raise ValueError(f"File không phải PDF: {pdf_path}")
        if document.needs_pass:
            raise ValueError("PDF có mật khẩu. Hãy mở khóa PDF trước khi xử lý.")
        for page_number, page in enumerate(document, 1):
            rect = page.rect
            if rect.is_empty or rect.width <= 0 or rect.height <= 0:
                raise ValueError(f"Trang PDF {page_number} có kích thước không hợp lệ.")
            px_w = max(1, math.ceil(rect.width * dpi / 72))
            px_h = max(1, math.ceil(rect.height * dpi / 72))
            if px_w * px_h <= max_pixels:
                zoom = dpi / 72
                matrix = pymupdf.Matrix(zoom, zoom)
                width, height = px_w, px_h
            else:
                scale = math.sqrt(max_pixels / (px_w * px_h))
                width = min(max_pixels, max(1, int(px_w * scale)))
                height = min(max_pixels // width, max(1, int(px_h * scale)))
                matrix = pymupdf.Matrix(width / rect.width, height / rect.height)
            pix = page.get_pixmap(matrix=matrix, colorspace=pymupdf.csRGB, alpha=False)
            arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, 3)
            image = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
            if image.shape[0] * image.shape[1] > max_pixels:
                image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
            yield image


def iter_images(source):
    """Đọc một file ảnh hoặc render lần lượt từng trang PDF."""
    path = Path(source).expanduser().resolve()
    if not path.is_file():
        raise ValueError(f"Không tìm thấy file ảnh/PDF: {path}")
    if path.suffix.lower() == ".pdf":
        for index, image in enumerate(iter_pdf_images(str(path)), 1):
            yield f"{path.stem}_page_{index}", image
        return
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Không thể đọc ảnh: {path}")
    yield path.stem, image
 