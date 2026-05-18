"""JSON-safe serialization helpers."""

from __future__ import annotations

from typing import Any

import fitz


def quiet_mupdf_warnings() -> None:
    try:
        fitz.TOOLS.mupdf_warnings(False)
        fitz.TOOLS.mupdf_display_warnings(False)
        fitz.TOOLS.mupdf_display_errors(False)
    except Exception:
        pass


def rect_to_dict(r: fitz.Rect) -> dict[str, float]:
    return {"x0": float(r.x0), "y0": float(r.y0), "x1": float(r.x1), "y1": float(r.y1)}


def pdf_rect_from_item(it: dict[str, Any]) -> fitz.Rect | None:
    pr = it.get("pdf_rect")
    if isinstance(pr, fitz.Rect):
        return pr
    if isinstance(pr, dict):
        try:
            return fitz.Rect(pr["x0"], pr["y0"], pr["x1"], pr["y1"])
        except (KeyError, TypeError, ValueError):
            return None
    return None


def sanitize_for_json(obj: Any) -> Any:
    if isinstance(obj, fitz.Rect):
        return rect_to_dict(obj)
    if isinstance(obj, dict):
        return {str(k): sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_for_json(v) for v in obj]
    return obj
