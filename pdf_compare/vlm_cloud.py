from __future__ import annotations

import base64
import io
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


def call_cloud_vision(
    page: fitz.Page,
    page_index: int,
    settings: Settings,
    max_side: int = 1536,
) -> list[dict[str, Any]]:
    if not settings.cloud_api_key:
        raise RuntimeError("CLOUD_VLM_API_KEY is not set. Copy .env.example to .env and configure.")
    b64, iw, ih = _png_b64(page, settings.render_dpi, max_side)
    url = f"{settings.cloud_base_url}/chat/completions"
    headers = {
        "Authorization": f"Bearer {settings.cloud_api_key}",
        "Content-Type": "application/json",
    }
    body = {
        "model": settings.cloud_model,
        "temperature": 0.1,
        "messages": [
            {"role": "system", "content": VLM_SYSTEM},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": VLM_USER_TEMPLATE},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{b64}"},
                    },
                ],
            },
        ],
    }
    with httpx.Client(timeout=600.0) as client:
        r = client.post(url, headers=headers, json=body)
        r.raise_for_status()
        data = r.json()
    choices = data.get("choices") or []
    if not choices:
        return []
    msg = choices[0].get("message") or {}
    content = msg.get("content") or ""
    raw_items = parse_vlm_issues(content, page_index=page_index, img_w=iw, img_h=ih)
    out: list[dict[str, Any]] = []
    for it in raw_items:
        pr = it["pixel_rect"]
        pdf_r = pixels_rect_to_pdf_rect(pr, page, settings.render_dpi, max_side)
        it["pdf_rect"] = pdf_r
        out.append(it)
    return out
