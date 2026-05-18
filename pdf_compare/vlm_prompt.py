from __future__ import annotations

import json
import re
from typing import Any

import fitz

VLM_SYSTEM = """You are a senior QA lead reviewing Creo-exported technical drawings against a reference CAD export (SolidWorks/SolidEdge/Inventor). Your job is to find ONLY defects that would fail a production drawing review.

IGNORE completely:
- Font family, weight, color, anti-aliasing, line thickness style
- Sub-pixel shifts when text is still readable and correct
- Grid zone letters/numbers (A,B,C,1,2,3) unless wrong character
- Cosmetic PDF rendering differences

REPORT only engineering-critical issues:
- Wrong balloon/callout number at a part (e.g. shows 6 but should be 16)
- Wrong dimension value at the same geometry location
- Missing or extra text that changes meaning (part number, qty, description)
- Illegible overlapping/stacked text on the drawing
- Missing table row or wrong item line in PARTS LIST

Be conservative: when unsure, do NOT report. Typical good drawings have 0–8 issues per sheet.
Respond ONLY with valid JSON."""

VLM_USER_TEMPLATE = """This image is the Creo-export page. The reference drawing is the same part from another CAD system (different scale/position is expected).

List ONLY engineering-critical defects visible on this Creo page.

Return JSON:
{"issues":[{"category":"wrong_callout|wrong_dimension|missing_text|extra_text|overlapped_text|parts_list_error|other","summary":"short label","detail":"source vs creo if known","bbox_1000":{"x0":0,"y0":0,"x1":1000,"y1":1000},"confidence":0.0}]}

bbox_1000: origin top-left, 0–1000 relative to this image. Tight box on the defect only.
If no critical defects: {"issues":[]}"""

VLM_PAIR_SYSTEM = """You are a senior QA lead comparing a reference engineering drawing against a Creo export of the same part.

You receive TWO page images in order:
1. REFERENCE — SolidWorks, Solid Edge, or Inventor PDF export.
2. CREO — Creo PDF export to review.

Your task: list ONLY defects that would fail production drawing QA on the CREO sheet.

IGNORE (do not report):
- Font, color, line weight, anti-aliasing, PDF rendering noise
- Small shifts when text is readable and the engineering meaning is unchanged
- Grid zone letters (A,B,C) or frame cosmetics unless the wrong character is shown
- Identical content that merely moved on the page

REPORT (examples):
- Wrong balloon/callout number at the same part location (e.g. reference shows 16, Creo shows 6)
- Wrong dimension value at the same geometry
- Wrong or missing PARTS LIST row (ITEM, QTY, part number, description)
- Missing or extra meaningful text on the drawing
- Illegible overlapping text on Creo

Be conservative: typical sheets have 0–8 real issues. When unsure, omit.
All bounding boxes must be on the CREO image (second image), tight on the defect.
Respond ONLY with valid JSON."""

VLM_PAIR_USER_TEMPLATE = """Compare REFERENCE (image 1) vs CREO (image 2) for this drawing page.

Reply with a single JSON object only (no markdown, no commentary).
Use plain ASCII in string values (no unescaped double quotes inside strings).

Schema:
{"issues":[{"severity":"critical|major|minor","category":"wrong_callout|wrong_dimension|parts_list_error|missing_text|extra_text|overlapped_text|other","summary":"short label","detail":"what differs","reference_value":"ref text","creo_value":"creo text","bbox_1000":{"x0":0,"y0":0,"x1":100,"y1":100},"confidence":0.9}]}

bbox_1000 is on the CREO image (image 2) only, 0-1000 scale, origin top-left.
If no defects: {"issues":[]}"""

VLM_DUAL_SYSTEM = """You validate a single suspected engineering defect on a technical drawing.
You receive TWO crops side by side: LEFT = reference CAD export, RIGHT = Creo export.
Confirm ONLY if the Creo side shows a real engineering error vs the reference (wrong callout, wrong dimension, wrong BOM text).
Ignore font, color, anti-aliasing, and small position shifts when the text/value is the same.
Respond ONLY with valid JSON."""

VLM_DUAL_USER_TEMPLATE = """Suspected issue: {summary}
Script detail: {detail}

LEFT = reference. RIGHT = Creo.
Is this a real engineering defect?

Return JSON:
{{"confirmed":true|false,"category":"wrong_callout|wrong_dimension|parts_list_error|missing_text|other","summary":"short label","confidence":0.0,"reason":"one sentence"}}"""


def parse_vlm_confirm(raw_text: str) -> dict[str, Any] | None:
    data = loads_vlm_json(raw_text)
    return data if isinstance(data, dict) else None


def strip_json_fence(text: str) -> str:
    t = text.strip()
    if t.startswith("```"):
        t = re.sub(r"^```[a-zA-Z0-9]*\s*", "", t)
        t = re.sub(r"\s*```\s*$", "", t)
    return t.strip()


def _repair_json_text(s: str) -> str:
    s = s.replace("\u201c", '"').replace("\u201d", '"').replace("\u2018", "'").replace("\u2019", "'")
    s = s.replace("\u2014", "-").replace("\u2013", "-")
    s = re.sub(r",\s*([\]}])", r"\1", s)
    return s


def _extract_balanced_object(s: str) -> str | None:
    start = s.find("{")
    if start < 0:
        return None
    depth = 0
    in_string = False
    escape = False
    for i in range(start, len(s)):
        ch = s[i]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return s[start : i + 1]
    return None


def loads_vlm_json(raw_text: str) -> dict[str, Any] | None:
    """Parse model JSON; never raises."""
    if not raw_text or not raw_text.strip():
        return None
    t = strip_json_fence(raw_text)
    if not t.startswith("{"):
        t = "{" + t
    candidates = [t, _repair_json_text(t)]
    blob = _extract_balanced_object(t)
    if blob:
        candidates.append(_repair_json_text(blob))
    for cand in candidates:
        try:
            data = json.loads(cand)
            if isinstance(data, dict):
                return data
        except json.JSONDecodeError:
            continue
    m = re.search(r"\{[\s\S]*\}", t)
    if m:
        try:
            data = json.loads(_repair_json_text(m.group(0)))
            if isinstance(data, dict):
                return data
        except json.JSONDecodeError:
            pass
    return _parse_issues_regex_fallback(t)


def _parse_issues_regex_fallback(text: str) -> dict[str, Any] | None:
    """Last resort: pull issue objects by bbox_1000 blocks."""
    issues: list[dict[str, Any]] = []
    bbox_pat = re.compile(
        r'"bbox_1000"\s*:\s*\{\s*"x0"\s*:\s*([\d.]+)\s*,\s*"y0"\s*:\s*([\d.]+)\s*,'
        r'\s*"x1"\s*:\s*([\d.]+)\s*,\s*"y1"\s*:\s*([\d.]+)\s*\}',
        re.IGNORECASE,
    )
    for m in bbox_pat.finditer(text):
        chunk_start = max(0, text.rfind("{", 0, m.start()))
        chunk_end = text.find("}", m.end()) + 1
        if chunk_end <= 0:
            continue
        chunk = text[chunk_start:chunk_end]
        try:
            obj = json.loads(_repair_json_text(chunk))
            if isinstance(obj, dict) and "bbox_1000" in obj:
                issues.append(obj)
        except json.JSONDecodeError:
            issues.append(
                {
                    "category": "other",
                    "summary": "QA finding",
                    "detail": "",
                    "bbox_1000": {
                        "x0": float(m.group(1)),
                        "y0": float(m.group(2)),
                        "x1": float(m.group(3)),
                        "y1": float(m.group(4)),
                    },
                    "confidence": 0.5,
                }
            )
    if issues:
        return {"issues": issues}
    if re.search(r'"issues"\s*:\s*\[\s*\]', text):
        return {"issues": []}
    return None


def parse_vlm_issues(raw_text: str, page_index: int, img_w: int, img_h: int) -> list[dict[str, Any]]:
    data = loads_vlm_json(raw_text)
    if not data:
        return []
    items = data.get("issues") if isinstance(data, dict) else None
    if not isinstance(items, list):
        return []
    out: list[dict[str, Any]] = []
    for it in items:
        if not isinstance(it, dict):
            continue
        bb = it.get("bbox_1000")
        if not isinstance(bb, dict):
            continue
        try:
            x0 = float(bb["x0"]) / 1000.0 * img_w
            y0 = float(bb["y0"]) / 1000.0 * img_h
            x1 = float(bb["x1"]) / 1000.0 * img_w
            y1 = float(bb["y1"]) / 1000.0 * img_h
        except (KeyError, TypeError, ValueError):
            continue
        conf = float(it.get("confidence", 0.5))
        if conf < 0.35:
            continue
        out.append(
            {
                "category": str(it.get("category", "other")),
                "severity": str(it.get("severity", "")),
                "summary": str(it.get("summary", "")),
                "detail": str(it.get("detail", "")),
                "reference_value": str(it.get("reference_value", "")),
                "creo_value": str(it.get("creo_value", "")),
                "page": page_index,
                "pixel_rect": (x0, y0, x1, y1),
                "confidence": conf,
            }
        )
    return out


def pixels_rect_to_pdf_rect(
    pixel_rect: tuple[float, float, float, float],
    page: fitz.Page,
    dpi: int,
    max_side: int,
) -> fitz.Rect:
    mat = fitz.Matrix(dpi / 72, dpi / 72)
    pix = page.get_pixmap(matrix=mat, alpha=False)
    iw, ih = pix.width, pix.height
    side = max(iw, ih)
    scale_img = 1.0
    if side > max_side:
        scale_img = max_side / side
    x0, y0, x1, y1 = pixel_rect
    x0p = x0 / scale_img
    y0p = y0 / scale_img
    x1p = x1 / scale_img
    y1p = y1 / scale_img
    inv = fitz.Matrix(72 / dpi, 72 / dpi)
    r = fitz.Rect(x0p, y0p, x1p, y1p) * inv
    return r & page.rect
