"""
QA lead rules for technical drawing PDF comparison.
Filters geometric candidates to engineering-significant issues only.
"""

from __future__ import annotations

import math
import re

import fitz
from rapidfuzz import fuzz

from pdf_compare.compare_engine import Span
from pdf_compare.numerics import extract_floats

_TABLE_HEADERS = frozenset(
    {
        "item",
        "qty",
        "part number",
        "description",
        "parts list",
        "part no",
        "partnumber",
    }
)
_NOISE_EXACT = frozenset({"a", "b", "c", "d", "1", "2", "3", "4", "5", "rev", "scale"})
_TITLE_NOISE = frozenset({"approved", "mfg", "checked", "drawn", "released", "date"})
_PUNCT_RE = re.compile(r"[^\w\s.]+", re.UNICODE)
_WS_RE = re.compile(r"\s+")


def normalize_engineering(s: str) -> str:
    t = s.lower().strip()
    t = _PUNCT_RE.sub(" ", t)
    t = _WS_RE.sub(" ", t)
    return t.strip()


def is_table_header(norm: str) -> bool:
    return norm in _TABLE_HEADERS or any(h in norm for h in ("parts list", "part number"))


def is_title_block_noise(norm: str) -> bool:
    return norm in _TITLE_NOISE or any(t in norm for t in ("approved", "checked", "drawn by"))


def is_engineering_equivalent(norm_a: str, norm_b: str, settings) -> bool:
    """Treat as same for QA when strings match after normalization or differ only cosmetically."""
    if not norm_a or not norm_b:
        return norm_a == norm_b
    if norm_a == norm_b:
        return True
    if norm_a in _NOISE_EXACT or norm_b in _NOISE_EXACT:
        return norm_a == norm_b
    fz = float(fuzz.token_sort_ratio(norm_a, norm_b))
    if fz >= settings.qa_text_equivalent_fuzz:
        return True
    ra = normalize_engineering(norm_a)
    rb = normalize_engineering(norm_b)
    if ra == rb:
        return True
    if float(fuzz.token_set_ratio(ra, rb)) >= settings.qa_text_equivalent_fuzz:
        return True
    fa, fb = extract_floats(norm_a), extract_floats(norm_b)
    if fa and fb and len(fa) == len(fb):
        ok = True
        for a, b in zip(fa, fb, strict=True):
            lim = max(settings.qa_dim_abs_tol, settings.qa_dim_rel_tol * max(abs(a), abs(b), 1.0))
            if abs(a - b) > lim:
                ok = False
                break
        if ok:
            return True
    return False


def numeric_significant_diff(norm_a: str, norm_b: str, settings) -> bool:
    fa, fb = extract_floats(norm_a), extract_floats(norm_b)
    if not fa and not fb:
        return False
    if not fa or not fb:
        return True
    if len(fa) != len(fb):
        return True
    for a, b in zip(fa, fb, strict=True):
        lim = max(settings.qa_dim_abs_tol, settings.qa_dim_rel_tol * max(abs(a), abs(b), 1.0))
        if abs(a - b) > lim:
            return True
    return False


def is_balloon_or_callout(norm: str) -> bool:
    return bool(re.match(r"^\d{1,2}$", norm.strip()))


def is_dimension_like(norm: str) -> bool:
    return bool(extract_floats(norm)) and len(norm) <= 24


def detect_parts_list_rect(spans: list[Span], page_rect: fitz.Rect) -> fitz.Rect | None:
    """Union bbox of PARTS LIST table from header + row spans (right-side band)."""
    header = None
    header_cy = 1e9
    for sp in spans:
        if "parts list" not in sp.norm:
            continue
        cy = (sp.rect.y0 + sp.rect.y1) / 2
        cx = (sp.rect.x0 + sp.rect.x1) / 2
        if cx < page_rect.width * 0.45 or cy > page_rect.height * 0.58:
            continue
        if cy < header_cy:
            header_cy = cy
            header = sp
    if header is None:
        cols = [sp for sp in spans if sp.norm in ("item", "qty", "part number", "description")]
        cols = [
            sp
            for sp in cols
            if sp.rect.x0 > page_rect.width * 0.45 and sp.rect.y0 < page_rect.height * 0.58
        ]
        if len(cols) < 2:
            return None
        header = min(cols, key=lambda s: s.rect.y0)

    y_top = header.rect.y0 - 12
    y_bot = min(page_rect.y1, header.rect.y1 + page_rect.height * 0.48)
    row_spans = [
        sp
        for sp in spans
        if sp.rect.y0 >= y_top
        and sp.rect.y1 <= y_bot + 8
        and (sp.rect.x0 + sp.rect.x1) / 2 > page_rect.width * 0.42
    ]
    if not row_spans:
        row_spans = [header]
    x0 = min(sp.rect.x0 for sp in row_spans) - 12
    x1 = page_rect.x1 - page_rect.width * 0.015
    y0 = y_top
    y1 = max(sp.rect.y1 for sp in row_spans) + 8
    r = fitz.Rect(x0, y0, x1, y1) & page_rect
    return r if not r.is_empty else None


def region_kind_for_span(
    sp: Span,
    page_w: float,
    page_h: float,
    table_rect: fitz.Rect | None = None,
) -> str:
    cx, cy = (sp.rect.x0 + sp.rect.x1) / 2, (sp.rect.y0 + sp.rect.y1) / 2
    if table_rect is not None:
        tr = fitz.Rect(table_rect)
        if tr.x0 <= cx <= tr.x1 and tr.y0 <= cy <= tr.y1:
            return "parts_list"
    elif cx > page_w * 0.58 and cy < page_h * 0.35:
        return "parts_list"
    if cx > page_w * 0.9 or cy > page_h * 0.94 or cx < page_w * 0.04:
        return "border"
    return "drawing"


def should_report_pair(
    spi: Span,
    spc: Span,
    spatial_norm_dist: float,
    fuzz: float,
    region: str,
    settings,
) -> tuple[bool, str]:
    """
    Return (report?, reason). QA lead: only engineering-critical differences.
    """
    na, nb = spi.norm, spc.norm
    if is_table_header(na) or is_table_header(nb):
        return False, "table_header"
    if is_title_block_noise(na) or is_title_block_noise(nb):
        return False, "title_block"
    if is_engineering_equivalent(na, nb, settings):
        return False, "equivalent"

    if region == "border":
        return False, "border"

    one_digit = is_balloon_or_callout(na) != is_balloon_or_callout(nb)
    if one_digit:
        return False, "mixed_callout"

    if region == "parts_list":
        if is_balloon_or_callout(na) and is_balloon_or_callout(nb):
            if na != nb:
                return True, "wrong_item_number"
            return False, "item_ok"
        if numeric_significant_diff(na, nb, settings):
            if fuzz < settings.qa_table_numeric_fuzz_max:
                return True, "table_value"
        if (
            fuzz < settings.text_mismatch_threshold
            and len(na) >= 8
            and len(nb) >= 8
            and extract_floats(na) == extract_floats(nb)
        ):
            if float(fuzz.token_set_ratio(na, nb)) < settings.qa_table_text_fuzz_max:
                return True, "table_text"
        return False, "table_cosmetic"

    if region == "drawing":
        if spatial_norm_dist > settings.spatial_match_max_norm_dist:
            return False, "not_colocated"

        if is_balloon_or_callout(na) and is_balloon_or_callout(nb):
            if na != nb and spatial_norm_dist <= settings.spatial_match_short_norm_dist:
                return True, "wrong_callout"
            return False, "callout_ok"

        if is_dimension_like(na) and is_dimension_like(nb):
            if numeric_significant_diff(na, nb, settings):
                if spatial_norm_dist <= settings.dimension_match_max_norm_dist:
                    return True, "wrong_dimension"
            return False, "dimension_ok"

        if fuzz < settings.text_mismatch_threshold and len(na) >= 3 and len(nb) >= 3:
            if spatial_norm_dist <= settings.spatial_match_short_norm_dist * 1.5:
                return True, "drawing_text"
        return False, "drawing_minor"

    return False, "other"


def row_item_number(spans: list[Span]) -> str | None:
    """First isolated 1-2 digit item index in a table row band."""
    for sp in sorted(spans, key=lambda s: s.rect.x0):
        n = sp.norm.strip()
        if re.match(r"^\d{1,2}$", n):
            return n
    return None
