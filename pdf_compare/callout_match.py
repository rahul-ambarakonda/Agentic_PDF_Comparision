"""Drawing-only balloon/callout matching (never pairs to BOM table)."""

from __future__ import annotations

import math

import fitz
from rapidfuzz import fuzz

from pdf_compare.alignment import Similarity2D, map_input_rect_to_creo
from pdf_compare.compare_engine import Span, _page_diag
from pdf_compare.config import Settings
from pdf_compare.geometry import rect_center
from pdf_compare.models import BBox, Issue, IssueCategory, IssueSource
from pdf_compare.page_regions import PageLayout, filter_drawing_spans, filter_table_spans
from pdf_compare.qa_expert import is_balloon_or_callout, is_engineering_equivalent
from pdf_compare.zoning import zone_index_for_point, zone_label


def drawing_callout_spans(spans: list[Span], layout: PageLayout) -> list[Span]:
    return [sp for sp in filter_drawing_spans(spans, layout) if is_balloon_or_callout(sp.norm)]


def _table_digit_spans(spans: list[Span], layout: PageLayout) -> list[Span]:
    return [
        sp
        for sp in filter_table_spans(spans, layout)
        if is_balloon_or_callout(sp.norm)
    ]


def callout_pool_drawing(spans: list[Span], layout: PageLayout) -> list[Span]:
    return drawing_callout_spans(spans, layout)


def _pick_aligned_callout(
    spi: Span,
    candidates: list[tuple[float, Span]],
) -> tuple[Span | None, float]:
    if not candidates:
        return None, 1e9
    candidates.sort(key=lambda t: t[0])
    mism = [(d, s) for d, s in candidates if s.norm != spi.norm]
    if not mism:
        return None, candidates[0][0]
    best_d = mism[0][0]
    band = [s for d, s in mism if abs(d - best_d) <= 0.0015]
    if len(spi.norm) == 2 and len(band) > 1:
        suffix = [s for s in band if len(s.norm) == 1 and spi.norm[1] == s.norm]
        if suffix:
            dmap = {id(s): d for d, s in mism}
            pick = min(suffix, key=lambda s: dmap.get(id(s), best_d))
            return pick, dmap.get(id(pick), best_d)
    return mism[0][1], mism[0][0]


def _mutual_callout_pairs(
    ins: list[Span],
    crs: list[Span],
    T: Similarity2D,
    diag: float,
    settings: Settings,
) -> list[tuple[int, int, float, float]]:
    n_in, n_cr = len(ins), len(crs)
    best_for_in: list[tuple[int, float, float] | None] = [None] * n_in
    max_d = settings.callout_match_max_norm_dist
    for i, spi in enumerate(ins):
        pin = rect_center(spi.rect)
        bj, bd, bf = -1, 1e9, -1.0
        for j, spc in enumerate(crs):
            pred = T.apply(rect_center(spc.rect))
            d = math.hypot(pred[0] - pin[0], pred[1] - pin[1]) / diag
            if d > max_d:
                continue
            fz = float(fuzz.ratio(spi.norm, spc.norm))
            if d < bd or (abs(d - bd) < 1e-9 and fz > bf):
                bd, bf, bj = d, fz, j
        if bj >= 0:
            best_for_in[i] = (bj, bd, bf)

    pairs: list[tuple[int, int, float, float]] = []
    for i, tup in enumerate(best_for_in):
        if tup is None:
            continue
        j, d, fz = tup
        pred = T.apply(rect_center(crs[j].rect))
        back_best = -1
        back_d = 1e9
        for ii, spi in enumerate(ins):
            if best_for_in[ii] is None:
                continue
            p2 = rect_center(spi.rect)
            dist = math.hypot(pred[0] - p2[0], pred[1] - p2[1]) / diag
            if dist < back_d:
                back_d, back_best = dist, ii
        if back_best == i:
            pairs.append((i, j, d, fz))
    return pairs


def _issue_bbox_on_creo(
    spi: Span,
    spc: Span | None,
    T: Similarity2D,
    creo_page: fitz.Page,
) -> fitz.Rect:
    if spc is not None:
        return fitz.Rect(spc.rect)
    return map_input_rect_to_creo(spi.rect, T, creo_page.rect)


def match_callouts(
    ins: list[Span],
    crs: list[Span],
    layout_in: PageLayout,
    layout_cr: PageLayout,
    T: Similarity2D,
    T_table: Similarity2D,
    page_index: int,
    creo_page: fitz.Page,
    cols: int,
    rows: int,
    settings: Settings,
) -> list[Issue]:
    ins_c = callout_pool_drawing(ins, layout_in)
    cr_draw = callout_pool_drawing(crs, layout_cr)
    cr_table = _table_digit_spans(crs, layout_cr)
    if not ins_c:
        return []
    diag = _page_diag(layout_in.inner_rect.width, layout_in.inner_rect.height)
    issues: list[Issue] = []
    pairs = _mutual_callout_pairs(ins_c, cr_draw, T, diag, settings) if cr_draw else []
    used_in: set[int] = set()
    used_cr: set[int] = set()
    rcr = layout_cr.inner_rect

    for i, j, d, fz in pairs:
        spi, spc = ins_c[i], cr_draw[j]
        used_in.add(i)
        used_cr.add(j)
        if spi.norm == spc.norm or is_engineering_equivalent(spi.norm, spc.norm, settings):
            continue
        r = _issue_bbox_on_creo(spi, spc, T, creo_page)
        cx, cy = (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2
        ci, ri = zone_index_for_point(cx, cy, rcr, cols, rows)
        issues.append(
            Issue(
                category=IssueCategory.text_mismatch,
                source=IssueSource.geometry_text,
                summary=f"[{zone_label(ci, ri)}] Wrong balloon / callout on drawing",
                detail=(
                    f"qa=wrong_callout | dist={d:.4f} | source={spi.text!r} | creo={spc.text!r}"
                ),
                bbox=BBox(page=page_index, x0=r.x0, y0=r.y0, x1=r.x1, y1=r.y1),
                reference_text=f"src:{spi.text} | creo:{spc.text}",
                confidence=0.95,
                zone_path=zone_label(ci, ri),
                raw={"qa_reason": "wrong_callout"},
            )
        )

    for i, spi in enumerate(ins_c):
        if i in used_in:
            continue
        pin = rect_center(spi.rect)
        near: list[tuple[float, Span]] = []
        for spc in cr_draw:
            pred = T.apply(rect_center(spc.rect))
            d = math.hypot(pred[0] - pin[0], pred[1] - pin[1]) / diag
            if d <= settings.callout_match_max_norm_dist:
                near.append((d, spc))
        for spc in cr_table:
            pred = T_table.apply(rect_center(spc.rect))
            d = math.hypot(pred[0] - pin[0], pred[1] - pin[1]) / diag
            if d <= settings.callout_match_max_norm_dist:
                near.append((d, spc))
        best_sp, best_d = _pick_aligned_callout(spi, near)
        if best_sp is None or best_d > settings.callout_match_max_norm_dist:
            continue
        if is_engineering_equivalent(spi.norm, best_sp.norm, settings):
            continue
        from_table = best_sp in cr_table
        suffix_ok = (
            len(spi.norm) == 2
            and len(best_sp.norm) == 1
            and spi.norm[1] == best_sp.norm
        )
        if from_table and not suffix_ok and best_d > 0.006:
            continue
        if (
            best_sp is not None
        ):
            r = map_input_rect_to_creo(spi.rect, T, creo_page.rect)
            cx, cy = (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2
            ci, ri = zone_index_for_point(cx, cy, rcr, cols, rows)
            issues.append(
                Issue(
                    category=IssueCategory.text_mismatch,
                    source=IssueSource.geometry_text,
                    summary=f"[{zone_label(ci, ri)}] Wrong balloon / callout on drawing",
                    detail=(
                        f"qa=wrong_callout | dist={best_d:.4f} | "
                        f"source={spi.text!r} | creo={best_sp.text!r}"
                    ),
                    bbox=BBox(page=page_index, x0=r.x0, y0=r.y0, x1=r.x1, y1=r.y1),
                    reference_text=f"src:{spi.text} | creo:{best_sp.text}",
                    confidence=0.9,
                    zone_path=zone_label(ci, ri),
                    raw={
                        "qa_reason": "wrong_callout",
                        "creo_text_from": "table"
                        if id(best_sp) in {id(s) for s in cr_table}
                        else "drawing",
                    },
                )
            )
    return issues
