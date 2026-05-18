from __future__ import annotations

import base64
import io
import json
from typing import Any

import fitz
import httpx
from PIL import Image

from pdf_compare.config import Settings
from pdf_compare.render import page_to_png_bytes
from pdf_compare.vlm_prompt import VLM_SYSTEM, VLM_USER_TEMPLATE, parse_vlm_issues, pixels_rect_to_pdf_rect


def _png_b64(page: fitz.Page, dpi: int, max_side: int) -> tuple[str, int, int]:
    raw = page_to_png_bytes(page, dpi=dpi, max_side=max_side)
    img = Image.open(io.BytesIO(raw))
    w, h = img.size
    return base64.b64encode(raw).decode("ascii"), w, h


def call_ollama_vision(
    page: fitz.Page,
    page_index: int,
    settings: Settings,
    max_side: int = 1536,
) -> list[dict[str, Any]]:
    b64, iw, ih = _png_b64(page, settings.render_dpi, max_side)
    url = f"{settings.ollama_host}/api/chat"
    payload = {
        "model": settings.ollama_model,
        "stream": False,
        "messages": [
            {"role": "system", "content": VLM_SYSTEM},
            {
                "role": "user",
                "content": VLM_USER_TEMPLATE,
                "images": [b64],
            },
        ],
    }
    with httpx.Client(timeout=600.0) as client:
        r = client.post(url, json=payload)
        r.raise_for_status()
        data = r.json()
    msg = data.get("message") or {}
    content = msg.get("content") or ""
    raw_items = parse_vlm_issues(content, page_index=page_index, img_w=iw, img_h=ih)
    out: list[dict[str, Any]] = []
    for it in raw_items:
        pr = it["pixel_rect"]
        pdf_r = pixels_rect_to_pdf_rect(pr, page, settings.render_dpi, max_side)
        it["pdf_rect"] = pdf_r
        out.append(it)
    return out
