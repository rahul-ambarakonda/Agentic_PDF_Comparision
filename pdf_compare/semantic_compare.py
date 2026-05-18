"""
Semantics-first page comparison: drawing mask, ITEM-keyed BOM, drawing-only callouts.
"""

from __future__ import annotations

import math

import fitz
import numpy as np
from rapidfuzz import fuzz

from pdf_compare.alignment import Similarity2D, fit_similarity_from_pairs
from pdf_compare.bom_diff import diff_bom, extract_bom
from pdf_compare.callout_match import match_callouts
from pdf_compare.compare_engine import Span, _page_diag, _to_spans, align_phases_and_match
from pdf_compare.config import Settings
from pdf_compare.drawing_compare import compare_drawing_dimensions
from pdf_compare.geometry import rect_center
from pdf_compare.page_regions import (
    build_page_layout,
    filter_drawing_spans,
    filter_table_spans,
)
from pdf_compare.issue_util import dedupe_issues, suppress_subset_issues
from pdf_compare.textutil import page_size_pts
from pdf_compare.zoning import content_inner_rect


def align_from_drawing_anchors(
    ins: list[Span],
    crs: list[Span],
    layout_in,
    layout_cr,
    iw: float,
    ih: float,
    cw: float,
    ch: float,
    settings: Settings,
) -> Similarity2D:
    """Similarity transform using drawing-canvas spans only (excludes BOM/title block)."""
    ins_d = filter_drawing_spans(ins, layout_in)
    cr_d = filter_drawing_spans(crs, layout_cr)
    T, _ = align_phases_and_match(ins_d, cr_d, iw, ih, cw, ch, settings)
    diag = _page_diag(iw, ih)
    pts_c: list[list[float]] = []
    pts_i: list[list[float]] = []
    for spi in ins_d:
        if len(spi.norm) < 2:
            continue
        pin = rect_center(spi.rect)
        best_j, best_d, best_fz = -1, 1e9, -1.0
        for j, spc in enumerate(cr_d):
            pred = T.apply(rect_center(spc.rect))
            d = math.hypot(pred[0] - pin[0], pred[1] - pin[1]) / diag
            if d > settings.anchor_gate_norm_dist:
                continue
            fz = float(fuzz.token_sort_ratio(spi.norm, spc.norm))
            if fz > best_fz or (fz == best_fz and d < best_d):
                best_fz, best_d, best_j = fz, d, j
        if best_j >= 0 and best_fz >= settings.anchor_min_fuzz and best_d <= settings.anchor_gate_norm_dist:
            pts_c.append(list(rect_center(cr_d[best_j].rect)))
            pts_i.append(list(pin))
    if len(pts_c) >= settings.align_min_pairs:
        import numpy as np

        T = fit_similarity_from_pairs(
            np.asarray(pts_c, dtype=np.float64),
            np.asarray(pts_i, dtype=np.float64),
        )
    return T


def align_global_page(
    ins: list[Span],
    crs: list[Span],
    iw: float,
    ih: float,
    cw: float,
    ch: float,
    settings: Settings,
) -> Similarity2D:
    """Page-wide alignment for callout↔table fallback (when drawing-only fit is too tight)."""
    T, _ = align_phases_and_match(ins, crs, iw, ih, cw, ch, settings)
    diag = _page_diag(iw, ih)
    pts_c: list[list[float]] = []
    pts_i: list[list[float]] = []
    for spi in ins:
        pin = rect_center(spi.rect)
        best_j, best_d, best_fz = -1, 1e9, -1.0
        for j, spc in enumerate(crs):
            pred = T.apply(rect_center(spc.rect))
            d = math.hypot(pred[0] - pin[0], pred[1] - pin[1]) / diag
            if d > settings.anchor_gate_norm_dist:
                continue
            fz = float(fuzz.token_sort_ratio(spi.norm, spc.norm))
            if fz > best_fz or (fz == best_fz and d < best_d):
                best_fz, best_d, best_j = fz, d, j
        if best_j >= 0 and best_fz >= settings.anchor_min_fuzz and best_d <= settings.anchor_gate_norm_dist:
            pts_c.append(list(rect_center(crs[best_j].rect)))
            pts_i.append(list(pin))
    if len(pts_c) >= settings.align_min_pairs:
        T = fit_similarity_from_pairs(
            np.asarray(pts_c, dtype=np.float64),
            np.asarray(pts_i, dtype=np.float64),
        )
    return T


def compare_pages_semantic(
    input_page: fitz.Page,
    creo_page: fitz.Page,
    page_index: int,
    settings: Settings,
) -> list:
    from pdf_compare.models import Issue

    iw, ih = page_size_pts(input_page)
    cw, ch = page_size_pts(creo_page)
    ins = _to_spans(input_page)
    crs = _to_spans(creo_page)
    rin = content_inner_rect(input_page, settings.ignore_edge_margin_frac)
    rcr = content_inner_rect(creo_page, settings.ignore_edge_margin_frac)
    layout_in = build_page_layout(input_page, rin, ins)
    layout_cr = build_page_layout(creo_page, rcr, crs)

    T = align_from_drawing_anchors(ins, crs, layout_in, layout_cr, iw, ih, cw, ch, settings)
    T_table = align_global_page(ins, crs, iw, ih, cw, ch, settings)
    cols = max(1, settings.zone_grid_cols)
    rows = max(1, settings.zone_grid_rows)

    issues: list[Issue] = []

    bom_in = extract_bom(ins, layout_in, settings)
    bom_cr = extract_bom(crs, layout_cr, settings)
    issues.extend(diff_bom(bom_in, bom_cr, page_index, layout_cr, cols, rows, settings))

    issues.extend(
        match_callouts(
            ins,
            crs,
            layout_in,
            layout_cr,
            T,
            T_table,
            page_index,
            creo_page,
            cols,
            rows,
            settings,
        )
    )

    issues.extend(
        compare_drawing_dimensions(
            ins, crs, layout_in, layout_cr, T, page_index, creo_page, cols, rows, settings
        )
    )

    return suppress_subset_issues(dedupe_issues(issues), settings.subset_contain_frac)
