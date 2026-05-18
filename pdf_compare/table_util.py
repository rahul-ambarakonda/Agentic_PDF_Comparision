"""Helpers for parts-list table row/column clustering."""

from __future__ import annotations

from pdf_compare.compare_engine import Span
from pdf_compare.geometry import rect_center
from pdf_compare.qa_expert import is_table_header


def row_bands(spans: list[Span], tol: float) -> list[list[int]]:
    if not spans:
        return []
    order = sorted(range(len(spans)), key=lambda i: rect_center(spans[i].rect)[1])
    bands: list[list[int]] = []
    cur: list[int] = [order[0]]
    cur_y = rect_center(spans[order[0]].rect)[1]
    for idx in order[1:]:
        y = rect_center(spans[idx].rect)[1]
        if abs(y - cur_y) <= tol:
            cur.append(idx)
        else:
            bands.append(cur)
            cur = [idx]
            cur_y = y
    bands.append(cur)
    return bands


def table_col_centers(spans: list[Span]) -> list[float]:
    headers = [s for s in spans if is_table_header(s.norm)]
    if len(headers) >= 2:
        return sorted((s.rect.x0 + s.rect.x1) / 2 for s in headers)
    xs = sorted((s.rect.x0 + s.rect.x1) / 2 for s in spans)
    if len(xs) < 2:
        return xs
    tol = max(8.0, (xs[-1] - xs[0]) / max(len(xs), 8))
    clusters: list[float] = []
    for x in xs:
        if not clusters or abs(x - clusters[-1]) > tol:
            clusters.append(x)
        else:
            clusters[-1] = (clusters[-1] + x) / 2
    return clusters


def span_col_index(sp: Span, col_centers: list[float], tol: float) -> int:
    cx = (sp.rect.x0 + sp.rect.x1) / 2
    best_i, best_dx = -1, 1e9
    for i, xc in enumerate(col_centers):
        dx = abs(cx - xc)
        if dx < best_dx:
            best_dx, best_i = dx, i
    return best_i if best_dx <= tol else -1
