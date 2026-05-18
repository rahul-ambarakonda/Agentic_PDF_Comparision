from __future__ import annotations

import base64
import io

import fitz
from PIL import Image

from pdf_compare.serialize_util import quiet_mupdf_warnings

quiet_mupdf_warnings()


def page_to_png_bytes(page: fitz.Page, dpi: int, max_side: int = 1536) -> bytes:
    mat = fitz.Matrix(dpi / 72, dpi / 72)
    pix = page.get_pixmap(matrix=mat, alpha=False, annots=False)
    img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    w, h = img.size
    side = max(w, h)
    if side > max_side:
        scale = max_side / side
        img = img.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def page_to_data_url(page: fitz.Page, dpi: int, max_side: int = 1536) -> str:
    raw = page_to_png_bytes(page, dpi=dpi, max_side=max_side)
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:image/png;base64,{b64}"


def crop_page_to_png_bytes(
    page: fitz.Page,
    rect: fitz.Rect,
    dpi: int,
    max_side: int = 768,
) -> bytes:
    """Rasterize a PDF region (points) to PNG."""
    r = rect & page.rect
    if r.is_empty:
        r = fitz.Rect(0, 0, min(200, page.rect.width), min(200, page.rect.height))
    mat = fitz.Matrix(dpi / 72, dpi / 72)
    pix = page.get_pixmap(matrix=mat, clip=r, alpha=False)
    img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    w, h = img.size
    side = max(w, h)
    if side > max_side:
        scale = max_side / side
        img = img.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def dual_crop_png_bytes(
    input_page: fitz.Page,
    creo_page: fitz.Page,
    rect_input: fitz.Rect,
    rect_creo: fitz.Rect,
    dpi: int,
    max_side: int = 768,
) -> bytes:
    """Side-by-side PNG: reference (left) | Creo (right)."""
    left = Image.open(io.BytesIO(crop_page_to_png_bytes(input_page, rect_input, dpi, max_side)))
    right = Image.open(io.BytesIO(crop_page_to_png_bytes(creo_page, rect_creo, dpi, max_side)))
    h = max(left.height, right.height)

    def pad_to_height(im: Image.Image) -> Image.Image:
        if im.height == h:
            return im
        canvas = Image.new("RGB", (im.width, h), (255, 255, 255))
        canvas.paste(im, (0, (h - im.height) // 2))
        return canvas

    left = pad_to_height(left)
    right = pad_to_height(right)
    combo = Image.new("RGB", (left.width + right.width + 4, h), (200, 200, 200))
    combo.paste(left, (0, 0))
    combo.paste(right, (left.width + 4, 0))
    buf = io.BytesIO()
    combo.save(buf, format="PNG", optimize=True)
    return buf.getvalue()
