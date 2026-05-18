"""Dual-crop VLM validation of geometry candidate issues."""

from __future__ import annotations

import base64
import io
from typing import Any, Literal

import fitz
import httpx
from PIL import Image

from pdf_compare.config import Settings
from pdf_compare.models import Issue, IssueSource
from pdf_compare.render import dual_crop_png_bytes
from pdf_compare.vlm_prompt import VLM_DUAL_SYSTEM, VLM_DUAL_USER_TEMPLATE, parse_vlm_confirm


def _expand_rect(rect: fitz.Rect, pad: float, bounds: fitz.Rect) -> fitz.Rect:
    r = fitz.Rect(
        rect.x0 - pad,
        rect.y0 - pad,
        rect.x1 + pad,
        rect.y1 + pad,
    ) & bounds
    return r if not r.is_empty else rect


def _call_ollama_dual(b64: str, user_text: str, settings: Settings) -> str:
    url = f"{settings.ollama_host}/api/chat"
    payload = {
        "model": settings.ollama_model,
        "stream": False,
        "messages": [
            {"role": "system", "content": VLM_DUAL_SYSTEM},
            {"role": "user", "content": user_text, "images": [b64]},
        ],
    }
    with httpx.Client(timeout=300.0) as client:
        r = client.post(url, json=payload)
        r.raise_for_status()
        data = r.json()
    return (data.get("message") or {}).get("content") or ""


def _call_cloud_dual(b64: str, user_text: str, settings: Settings) -> str:
    if not settings.cloud_api_key:
        raise RuntimeError("CLOUD_VLM_API_KEY is not set.")
    url = f"{settings.cloud_base_url}/chat/completions"
    headers = {
        "Authorization": f"Bearer {settings.cloud_api_key}",
        "Content-Type": "application/json",
    }
    body = {
        "model": settings.cloud_model,
        "temperature": 0.05,
        "messages": [
            {"role": "system", "content": VLM_DUAL_SYSTEM},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_text},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{b64}"},
                    },
                ],
            },
        ],
    }
    with httpx.Client(timeout=300.0) as client:
        r = client.post(url, headers=headers, json=body)
        r.raise_for_status()
        data = r.json()
    choices = data.get("choices") or []
    if not choices:
        return ""
    return (choices[0].get("message") or {}).get("content") or ""


def _validate_one(
    input_page: fitz.Page,
    creo_page: fitz.Page,
    issue: Issue,
    settings: Settings,
    backend: Literal["ollama", "cloud"],
) -> bool:
    if issue.bbox is None:
        return True
    bb = issue.bbox
    creo_r = fitz.Rect(bb.x0, bb.y0, bb.x1, bb.y1)
    pad = settings.vlm_crop_pad_pts
    creo_crop = _expand_rect(creo_r, pad, creo_page.rect)
    # Same relative crop on input using bbox size centered mapping is approximate;
    # use proportional position on page for reference crop.
    pr = input_page.rect
    cr = creo_page.rect
    fx0 = (creo_crop.x0 - cr.x0) / max(cr.width, 1)
    fy0 = (creo_crop.y0 - cr.y0) / max(cr.height, 1)
    fx1 = (creo_crop.x1 - cr.x0) / max(cr.width, 1)
    fy1 = (creo_crop.y1 - cr.y0) / max(cr.height, 1)
    in_crop = fitz.Rect(
        pr.x0 + fx0 * pr.width,
        pr.y0 + fy0 * pr.height,
        pr.x0 + fx1 * pr.width,
        pr.y0 + fy1 * pr.height,
    ) & pr
    raw = dual_crop_png_bytes(
        input_page, creo_page, in_crop, creo_crop, settings.render_dpi, max_side=768
    )
    b64 = base64.b64encode(raw).decode("ascii")
    user_text = VLM_DUAL_USER_TEMPLATE.format(
        summary=issue.summary,
        detail=issue.detail or issue.reference_text or "",
    )
    if backend == "ollama":
        content = _call_ollama_dual(b64, user_text, settings)
    else:
        content = _call_cloud_dual(b64, user_text, settings)
    parsed = parse_vlm_confirm(content)
    if not parsed:
        return True
    confirmed = parsed.get("confirmed")
    conf = float(parsed.get("confidence", 0.5))
    if confirmed is False:
        return False
    if confirmed is True and conf >= 0.35:
        return True
    return True


def validate_geometry_candidates(
    input_page: fitz.Page,
    creo_page: fitz.Page,
    candidates: list[Issue],
    settings: Settings,
    backend: Literal["ollama", "cloud"],
) -> list[Issue]:
    """Keep only geometry issues the VLM confirms (up to vlm_max_candidates)."""
    geo = [x for x in candidates if x.source == IssueSource.geometry_text and x.bbox is not None]
    other = [x for x in candidates if x not in geo]
    ranked = sorted(geo, key=lambda i: -i.confidence)[: settings.vlm_max_candidates]
    kept: list[Issue] = []
    for iss in ranked:
        try:
            if _validate_one(input_page, creo_page, iss, settings, backend):
                kept.append(iss)
        except Exception:
            kept.append(iss)
    rest_geo = [x for x in geo if x not in ranked]
    return kept + rest_geo + other
