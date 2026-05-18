from __future__ import annotations

import math
from dataclasses import dataclass

import fitz
import numpy as np
from rapidfuzz import fuzz

from pdf_compare.alignment import (
    Similarity2D,
    fit_similarity_from_pairs,
    initial_similarity_from_page_rects,
    map_input_rect_to_creo,
)
from pdf_compare.config import Settings
from pdf_compare.geometry import rect_center, rect_iou
from pdf_compare.models import BBox, Issue, IssueCategory, IssueSource
from pdf_compare.numerics import numbers_pairing_compatible, numbers_value_mismatch
from pdf_compare.textutil import extract_text_spans, page_size_pts


@dataclass
class Span:
    text: str
    norm: str
    rect: fitz.Rect


def _to_spans(page: fitz.Page) -> list[Span]:
    raw = extract_text_spans(page)
    return [Span(text=x["text"], norm=x["norm"], rect=x["rect"]) for x in raw]


def _page_diag(w: float, h: float) -> float:
    return math.hypot(w, h) if w > 0 and h > 0 else 1.0


def _centroid_in_content(cx: float, cy: float, w: float, h: float, margin_frac: float) -> bool:
    mx = w * margin_frac
    my = h * margin_frac
    return mx <= cx <= w - mx and my <= cy <= h - my


def _filter_issue_bbox(bb: BBox | None, cw: float, ch: float, margin_frac: float) -> bool:
    """Return True to keep issue (centroid inside content area on Creo page)."""
    if bb is None or margin_frac <= 0:
        return True
    cx = (bb.x0 + bb.x1) / 2
    cy = (bb.y0 + bb.y1) / 2
    return _centroid_in_content(cx, cy, cw, ch, margin_frac)


def detect_overlaps_creo(
    creo_page: fitz.Page,
    page_index: int,
    settings: Settings,
) -> list[Issue]:
    cw, ch = page_size_pts(creo_page)
    spans = _to_spans(creo_page)
    issues: list[Issue] = []
    for i in range(len(spans)):
        for j in range(i + 1, len(spans)):
            ra, rb = spans[i].rect, spans[j].rect
            iou = rect_iou(ra, rb)
            if iou < settings.overlap_iou_min:
                continue
            if spans[i].norm == spans[j].norm:
                continue
            a1, a2 = ra.get_area(), rb.get_area()
            if a1 <= 0 or a2 <= 0:
                continue
            inter = (ra & rb).get_area()
            cover = inter / min(a1, a2)
            if cover < settings.overlap_min_cover_frac:
                continue
            na, nb = spans[i].norm, spans[j].norm
            if len(na) >= 4 and len(nb) >= 4 and (na in nb or nb in na):
                continue
            union = ra | rb
            issues.append(
                Issue(
                    category=IssueCategory.overlapped_text,
                    source=IssueSource.geometry_text,
                    summary="Overlapping text regions (Creo PDF)",
                    detail=f"A: {spans[i].text[:200]!r} | B: {spans[j].text[:200]!r}",
                    bbox=BBox(
                        page=page_index,
                        x0=union.x0,
                        y0=union.y0,
                        x1=union.x1,
                        y1=union.y1,
                    ),
                    reference_text=spans[i].text[:500],
                    confidence=min(1.0, cover),
                )
            )
    return [x for x in issues if _filter_issue_bbox(x.bbox, cw, ch, settings.ignore_edge_margin_frac)]


def _pair_score(
    sp_in: Span,
    sp_cr: Span,
    T: Similarity2D,
    diag_in: float,
    settings: Settings,
) -> tuple[float, float, float]:
    """Returns (score, fuzz, norm_dist) higher is better."""
    cin = rect_center(sp_cr.rect)
    pred = T.apply(cin)
    pin = rect_center(sp_in.rect)
    d = math.hypot(pred[0] - pin[0], pred[1] - pin[1]) / diag_in
    fz = float(fuzz.token_sort_ratio(sp_in.norm, sp_cr.norm))
    if not numbers_pairing_compatible(
        sp_in.norm,
        sp_cr.norm,
        settings.numeric_pair_rel_tol,
        settings.numeric_pair_abs_tol,
    ):
        fz *= 0.35
    score = fz - settings.match_dist_penalty * d
    return score, fz, d


def _hungarian_match(
    ins: list[Span],
    crs: list[Span],
    T: Similarity2D,
    iw: float,
    ih: float,
    settings: Settings,
    gate_norm: float | None = None,
) -> dict[int, tuple[int, float, float, float]]:
    """Optimal one-to-one matching; slack columns allow unmatched input rows."""
    from collections import Counter
    from scipy.optimize import linear_sum_assignment

    gate = settings.align_gate_norm_dist if gate_norm is None else gate_norm
    n, m = len(ins), len(crs)
    if n == 0:
        return {}
    cols = m + n
    big = 1e7
    cost = np.full((n, cols), big, dtype=np.float64)
    for i in range(n):
        cost[i, m + i] = 0.001
    diag = _page_diag(iw, ih)
    base = settings.assignment_cost_base
    pen = settings.assignment_dist_penalty
    cnt_in = Counter(s.norm for s in ins)
    cnt_cr = Counter(s.norm for s in crs)
    for i in range(n):
        ni = ins[i].norm
        for j in range(m):
            nj = crs[j].norm
            _, fz, d = _pair_score(ins[i], crs[j], T, diag, settings)
            if d > gate:
                continue
            dup_pen = 0.0
            if cnt_in[ni] > 2 or cnt_cr[nj] > 2:
                dup_pen = settings.duplicate_norm_penalty * (
                    (min(cnt_in[ni], 8) - 1) / 7.0 + (min(cnt_cr[nj], 8) - 1) / 7.0
                ) * 0.45
            cost[i, j] = base - fz + pen * d + dup_pen
    ri, cj = linear_sum_assignment(cost)
    mapping: dict[int, tuple[int, float, float, float]] = {}
    for i, c in zip(ri, cj, strict=True):
        if c >= m:
            continue
        if cost[i, c] >= big / 2:
            continue
        _, fz, d = _pair_score(ins[i], crs[c], T, diag, settings)
        sc = fz - settings.match_dist_penalty * d
        mapping[i] = (c, sc, fz, d)
    return mapping


def _adaptive_misalign_threshold(
    mapping: dict[int, tuple[int, float, float, float]],
    settings: Settings,
) -> float:
    """
    Tolerate typical jitter from the whole assignment: threshold near upper tail of
    centroid residuals (diag-normalized), clamped by user floor/ceiling.
    """
    ds = [tup[3] for tup in mapping.values()]
    if len(ds) < 5:
        return settings.misalign_norm_distance
    arr = np.asarray(ds, dtype=np.float64)
    adaptive = float(np.percentile(arr, 90)) + 0.012
    return max(settings.misalign_norm_distance, min(settings.misalign_norm_max, adaptive))


def _greedy_match_with_transform(
    ins: list[Span],
    crs: list[Span],
    T: Similarity2D,
    iw: float,
    ih: float,
    settings: Settings,
    gate_norm: float | None = None,
) -> dict[int, tuple[int, float, float, float]]:
    return _hungarian_match(ins, crs, T, iw, ih, settings, gate_norm=gate_norm)


def _refit_transform(
    ins: list[Span],
    crs: list[Span],
    mapping: dict[int, tuple[int, float, float, float]],
    settings: Settings,
) -> Similarity2D | None:
    pts_c: list[list[float]] = []
    pts_i: list[list[float]] = []
    for i, tup in mapping.items():
        j, _sc, fz, _d = tup
        if fz < settings.align_refit_min_fuzz:
            continue
        spi, spc = ins[i], crs[j]
        if not numbers_pairing_compatible(
            spi.norm,
            spc.norm,
            settings.numeric_pair_rel_tol,
            settings.numeric_pair_abs_tol,
        ):
            continue
        pts_c.append(list(rect_center(spc.rect)))
        pts_i.append(list(rect_center(spi.rect)))
    if len(pts_c) < settings.align_min_pairs:
        return None
    c_np = np.asarray(pts_c, dtype=np.float64)
    i_np = np.asarray(pts_i, dtype=np.float64)
    return fit_similarity_from_pairs(c_np, i_np)


def align_phases_and_match(
    ins: list[Span],
    crs: list[Span],
    iw: float,
    ih: float,
    cw: float,
    ch: float,
    settings: Settings,
    T_initial: Similarity2D | None = None,
) -> tuple[Similarity2D, dict[int, tuple[int, float, float, float]]]:
    if not ins or not crs:
        t0 = T_initial if T_initial is not None else initial_similarity_from_page_rects(iw, ih, cw, ch)
        return t0, {}
    T = T_initial if T_initial is not None else initial_similarity_from_page_rects(iw, ih, cw, ch)
    mapping: dict[int, tuple[int, float, float, float]] = {}
    user_gate = settings.align_gate_norm_dist
    n_it = max(1, settings.align_refit_iters)
    base_gates = [
        min(user_gate + 0.1, 0.38),
        min(user_gate + 0.05, 0.32),
        user_gate,
    ]
    phase_gates = (base_gates + [user_gate] * n_it)[:n_it]
    for gate in phase_gates:
        mapping = _greedy_match_with_transform(ins, crs, T, iw, ih, settings, gate_norm=gate)
        refit = _refit_transform(ins, crs, mapping, settings)
        if refit is not None:
            T = refit
    return T, mapping


def build_issues_from_match(
    ins: list[Span],
    crs: list[Span],
    T: Similarity2D,
    mapping: dict[int, tuple[int, float, float, float]],
    page_index: int,
    creo_page: fitz.Page,
    settings: Settings,
) -> list[Issue]:
    issues: list[Issue] = []
    cw, ch = page_size_pts(creo_page)
    used_creo: set[int] = {tup[0] for tup in mapping.values()}
    misalign_thr = _adaptive_misalign_threshold(mapping, settings)

    for i, sp_in in enumerate(ins):
        if len(sp_in.norm) < settings.min_span_norm_len:
            continue
        if i not in mapping:
            pr = creo_page.rect
            r = map_input_rect_to_creo(sp_in.rect, T, pr)
            issues.append(
                Issue(
                    category=IssueCategory.missing_in_creo,
                    source=IssueSource.geometry_text,
                    summary="Text on source PDF with no aligned match on Creo PDF",
                    detail=f"After per-page similarity alignment: {sp_in.text[:300]!r}",
                    bbox=BBox(page=page_index, x0=r.x0, y0=r.y0, x1=r.x1, y1=r.y1),
                    reference_text=sp_in.text[:500],
                    confidence=0.75,
                )
            )
            continue

        j, _sc, fz, d = mapping[i]
        sp_cr = crs[j]

        strict_mismatch = numbers_value_mismatch(
            sp_in.norm,
            sp_cr.norm,
            settings.numeric_strict_rel_tol,
            settings.numeric_strict_abs_tol,
        )
        if (
            strict_mismatch
            and fz >= settings.text_match_threshold - 8
            and d < settings.dimension_match_max_norm_dist
        ):
            bb = BBox(
                page=page_index,
                x0=sp_cr.rect.x0,
                y0=sp_cr.rect.y0,
                x1=sp_cr.rect.x1,
                y1=sp_cr.rect.y1,
            )
            issues.append(
                Issue(
                    category=IssueCategory.dimension_value_mismatch,
                    source=IssueSource.geometry_text,
                    summary="Matched callout location but numeric / dimension text differs",
                    detail=f"Source: {sp_in.text[:220]!r} | Creo: {sp_cr.text[:220]!r}",
                    bbox=bb,
                    reference_text=sp_cr.text[:500],
                    confidence=min(1.0, 0.55 + fz / 200.0),
                )
            )
            continue

        if d > misalign_thr:
            issues.append(
                Issue(
                    category=IssueCategory.misaligned_text,
                    source=IssueSource.geometry_text,
                    summary="Matched text after alignment but centroid still shifted",
                    detail=f"norm_dist={d:.4f} (diag-normalized), fuzz={fz:.0f}. Source: {sp_in.text[:180]!r} | Creo: {sp_cr.text[:180]!r}",
                    bbox=BBox(
                        page=page_index,
                        x0=sp_cr.rect.x0,
                        y0=sp_cr.rect.y0,
                        x1=sp_cr.rect.x1,
                        y1=sp_cr.rect.y1,
                    ),
                    reference_text=sp_cr.text[:500],
                    confidence=min(1.0, d / max(misalign_thr, 1e-6)),
                )
            )

    for j, sp_cr in enumerate(crs):
        if j in used_creo:
            continue
        if len(sp_cr.norm) < settings.min_span_norm_len:
            continue
        bb = BBox(
            page=page_index,
            x0=sp_cr.rect.x0,
            y0=sp_cr.rect.y0,
            x1=sp_cr.rect.x1,
            y1=sp_cr.rect.y1,
        )
        issues.append(
            Issue(
                category=IssueCategory.extra_in_creo,
                source=IssueSource.geometry_text,
                summary="Text on Creo PDF with no aligned match on source PDF",
                detail=f"Creo-only (after alignment): {sp_cr.text[:300]!r}",
                bbox=bb,
                reference_text=sp_cr.text[:500],
                confidence=0.72,
            )
        )

    return [x for x in issues if _filter_issue_bbox(x.bbox, cw, ch, settings.ignore_edge_margin_frac)]


def compare_pages_input_vs_creo(
    input_page: fitz.Page,
    creo_page: fitz.Page,
    page_index: int,
    settings: Settings,
) -> list[Issue]:
    if settings.use_zoned_compare:
        from pdf_compare.zone_pipeline import compare_pages_zoned

        return compare_pages_zoned(input_page, creo_page, page_index, settings)

    return compare_pages_flat(input_page, creo_page, page_index, settings)


def compare_pages_flat(
    input_page: fitz.Page,
    creo_page: fitz.Page,
    page_index: int,
    settings: Settings,
) -> list[Issue]:
    iw, ih = page_size_pts(input_page)
    cw, ch = page_size_pts(creo_page)

    ins = _to_spans(input_page)
    crs = _to_spans(creo_page)

    T, mapping = align_phases_and_match(ins, crs, iw, ih, cw, ch, settings)
    return build_issues_from_match(ins, crs, T, mapping, page_index, creo_page, settings)
