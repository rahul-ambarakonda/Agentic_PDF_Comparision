"""Drawing-canvas dimension and note comparison (excludes BOM/title block)."""

from __future__ import annotations

import math

import fitz
from rapidfuzz import fuzz

from pdf_compare.alignment import Similarity2D
from pdf_compare.compare_engine import Span, _page_diag
from pdf_compare.config import Settings
from pdf_compare.geometry import rect_center
from pdf_compare.models import BBox, Issue, IssueCategory, IssueSource
from pdf_compare.page_regions import PageLayout, filter_drawing_spans
from pdf_compare.qa_expert import is_dimension_like, should_report_pair
from pdf_compare.zoning import zone_index_for_point, zone_label


def compare_drawing_dimensions(
    ins: list[Span],
    crs: list[Span],
    layout_in: PageLayout,
    layout_cr: PageLayout,
    T: Similarity2D,
    page_index: int,
    creo_page: fitz.Page,
    cols: int,
    rows: int,
    settings: Settings,
) -> list[Issue]:
    ins_d = [sp for sp in filter_drawing_spans(ins, layout_in) if is_dimension_like(sp.norm)]
    cr_d = [sp for sp in filter_drawing_spans(crs, layout_cr) if is_dimension_like(sp.norm)]
    if not ins_d or not cr_d:
        return []
    diag = _page_diag(layout_in.inner_rect.width, layout_in.inner_rect.height)
    issues: list[Issue] = []
    used_cr: set[int] = set()
    rcr = layout_cr.inner_rect

    for spi in ins_d:
        pin = rect_center(spi.rect)
        best_j, best_d, best_fz = -1, 1e9, -1.0
        for j, spc in enumerate(cr_d):
            if j in used_cr:
                continue
            pred = T.apply(rect_center(spc.rect))
            d = math.hypot(pred[0] - pin[0], pred[1] - pin[1]) / diag
            if d > settings.dimension_match_max_norm_dist:
                continue
            fz = float(fuzz.token_sort_ratio(spi.norm, spc.norm))
            if d < best_d:
                best_d, best_fz, best_j = d, fz, j
        if best_j < 0:
            continue
        used_cr.add(best_j)
        spc = cr_d[best_j]
        ok, reason = should_report_pair(spi, spc, best_d, best_fz, "drawing", settings)
        if not ok:
            continue
        r = fitz.Rect(spc.rect)
        cx, cy = (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2
        ci, ri = zone_index_for_point(cx, cy, rcr, cols, rows)
        issues.append(
            Issue(
                category=IssueCategory.dimension_value_mismatch,
                source=IssueSource.geometry_text,
                summary=f"[{zone_label(ci, ri)}] Dimension value differs on drawing",
                detail=f"source={spi.text!r} | creo={spc.text!r} | dist={best_d:.4f}",
                bbox=BBox(page=page_index, x0=r.x0, y0=r.y0, x1=r.x1, y1=r.y1),
                reference_text=f"src:{spi.text} | creo:{spc.text}",
                confidence=0.9,
                zone_path=zone_label(ci, ri),
                raw={"qa_reason": reason},
            )
        )
    return issues
