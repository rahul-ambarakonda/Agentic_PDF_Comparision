from __future__ import annotations

import re
import unicodedata

import fitz  # PyMuPDF


def normalize_text(s: str) -> str:
    s = unicodedata.normalize("NFKC", s)
    s = s.replace("\u00a0", " ")
    s = re.sub(r"\s+", " ", s).strip().lower()
    return s


def extract_text_spans(page: fitz.Page) -> list[dict]:
    """Return merged line-level boxes with text from a page (good for drawings)."""
    spans_out: list[dict] = []
    try:
        td = page.get_text("dict")
    except Exception:
        return spans_out
    for block in td.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            parts: list[str] = []
            min_x = min_y = 1e18
            max_x = max_y = -1e18
            for sp in line.get("spans", []):
                t = (sp.get("text") or "").strip()
                if not t:
                    continue
                bbox = sp.get("bbox")
                if not bbox or len(bbox) < 4:
                    continue
                x0, y0, x1, y1 = bbox
                min_x = min(min_x, x0)
                min_y = min(min_y, y0)
                max_x = max(max_x, x1)
                max_y = max(max_y, y1)
                parts.append(t)
            if not parts:
                continue
            text = " ".join(parts)
            if len(normalize_text(text)) < 1:
                continue
            spans_out.append(
                {
                    "text": text,
                    "norm": normalize_text(text),
                    "rect": fitz.Rect(min_x, min_y, max_x, max_y),
                }
            )
    return spans_out


def page_size_pts(page: fitz.Page) -> tuple[float, float]:
    r = page.rect
    return float(r.width), float(r.height)
