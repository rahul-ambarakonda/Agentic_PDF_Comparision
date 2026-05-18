"""Cloud VLM: compare reference + Creo PDF pages (no geometry pipeline)."""

from __future__ import annotations

import base64
import io
from typing import Any

import fitz
import httpx
from PIL import Image

from pdf_compare.config import Settings
from pdf_compare.render import page_to_png_bytes
from pdf_compare.serialize_util import rect_to_dict
from pdf_compare.vlm_prompt import (
    VLM_PAIR_SYSTEM,
    VLM_PAIR_USER_TEMPLATE,
    loads_vlm_json,
    parse_vlm_issues,
    pixels_rect_to_pdf_rect,
)

ANTHROPIC_API_URL = "https://api.anthropic.com/v1/messages"
ANTHROPIC_VERSION = "2023-06-01"


def uses_anthropic_api(settings: Settings) -> bool:
    key = (settings.cloud_api_key or "").strip()
    model = (settings.cloud_model or "").lower()
    base = (settings.cloud_base_url or "").lower()
    if key.startswith("sk-ant-"):
        return True
    if "anthropic" in base:
        return True
    if model.startswith("claude"):
        return True
    return False


def _png_b64(page: fitz.Page, dpi: int, max_side: int) -> tuple[str, int, int]:
    raw = page_to_png_bytes(page, dpi=dpi, max_side=max_side)
    img = Image.open(io.BytesIO(raw))
    w, h = img.size
    return base64.b64encode(raw).decode("ascii"), w, h


def _anthropic_image_block(b64: str) -> dict[str, Any]:
    return {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/png", "data": b64},
    }


def _call_anthropic(
    b64_ref: str,
    b64_creo: str,
    settings: Settings,
) -> str:
    headers = {
        "x-api-key": settings.cloud_api_key,
        "anthropic-version": ANTHROPIC_VERSION,
        "content-type": "application/json",
    }
    body = {
        "model": settings.cloud_model,
        "max_tokens": 8192,
        "temperature": 0.1,
        "system": VLM_PAIR_SYSTEM,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": VLM_PAIR_USER_TEMPLATE},
                    _anthropic_image_block(b64_ref),
                    _anthropic_image_block(b64_creo),
                ],
            },
            {"role": "assistant", "content": "{"},
        ],
    }
    with httpx.Client(timeout=600.0) as client:
        r = client.post(ANTHROPIC_API_URL, headers=headers, json=body)
        r.raise_for_status()
        data = r.json()
    parts = data.get("content") or []
    texts: list[str] = []
    for block in parts:
        if isinstance(block, dict) and block.get("type") == "text":
            texts.append(str(block.get("text", "")))
    joined = "\n".join(texts).strip()
    if joined and not joined.lstrip().startswith("{"):
        return "{" + joined
    return joined or "{}"


def _call_openai(
    b64_ref: str,
    b64_creo: str,
    settings: Settings,
) -> str:
    url = f"{settings.cloud_base_url}/chat/completions"
    headers = {
        "Authorization": f"Bearer {settings.cloud_api_key}",
        "Content-Type": "application/json",
    }
    body = {
        "model": settings.cloud_model,
        "temperature": 0.1,
        "messages": [
            {"role": "system", "content": VLM_PAIR_SYSTEM},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": VLM_PAIR_USER_TEMPLATE},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{b64_ref}"},
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{b64_creo}"},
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
        return ""
    return (choices[0].get("message") or {}).get("content") or ""


def compare_page_pair_cloud(
    input_page: fitz.Page,
    creo_page: fitz.Page,
    page_index: int,
    settings: Settings,
    max_side: int = 2048,
) -> list[dict[str, Any]]:
    """
    Send reference page + Creo page to the cloud vision model.
    Returns parsed issue dicts with pdf_rect on the Creo page.
    """
    if not settings.cloud_api_key:
        raise RuntimeError(
            "CLOUD_VLM_API_KEY is not set. Copy .env.example to .env and add your API key."
        )

    b64_ref, _, _ = _png_b64(input_page, settings.render_dpi, max_side)
    b64_creo, iw, ih = _png_b64(creo_page, settings.render_dpi, max_side)

    if uses_anthropic_api(settings):
        content = _call_anthropic(b64_ref, b64_creo, settings)
    else:
        content = _call_openai(b64_ref, b64_creo, settings)

    if not loads_vlm_json(content):
        import os

        dbg_dir = settings.output_dir
        os.makedirs(dbg_dir, exist_ok=True)
        dbg_path = os.path.join(dbg_dir, f"_vlm_raw_page{page_index}.txt")
        with open(dbg_path, "w", encoding="utf-8") as f:
            f.write(content or "")

    raw_items = parse_vlm_issues(content, page_index=page_index, img_w=iw, img_h=ih)
    out: list[dict[str, Any]] = []
    for it in raw_items:
        pr = it["pixel_rect"]
        pdf_r = pixels_rect_to_pdf_rect(pr, creo_page, settings.render_dpi, max_side)
        it["pdf_rect"] = rect_to_dict(pdf_r)
        out.append(it)
    return out
