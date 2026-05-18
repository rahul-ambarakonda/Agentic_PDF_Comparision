from __future__ import annotations

import math
from collections import defaultdict

import fitz

from pdf_compare.compare_engine import Span
from pdf_compare.geometry import rect_center


def content_inner_rect(page: fitz.Page, margin_frac: float) -> fitz.Rect:
    """Inner content rectangle excluding relative margin from each edge."""
    r = page.rect
    if margin_frac <= 0:
        return r
    mx = r.width * margin_frac
    my = r.height * margin_frac
    inner = fitz.Rect(r.x0 + mx, r.y0 + my, r.x1 - mx, r.y1 - my)
    return inner if not inner.is_empty else r


def cell_rect(parent: fitz.Rect, ci: int, ri: int, cols: int, rows: int) -> fitz.Rect:
    w = parent.width / cols
    h = parent.height / rows
    return fitz.Rect(
        parent.x0 + ci * w,
        parent.y0 + ri * h,
        parent.x0 + (ci + 1) * w,
        parent.y0 + (ri + 1) * h,
    )


def expand_rect(r: fitz.Rect, pad_frac: float) -> fitz.Rect:
    dx = r.width * pad_frac
    dy = r.height * pad_frac
    return fitz.Rect(r.x0 - dx, r.y0 - dy, r.x1 + dx, r.y1 + dy)


def centroid_in_rect(rect: fitz.Rect, zone: fitz.Rect) -> bool:
    cx, cy = rect_center(rect)
    return zone.x0 <= cx <= zone.x1 and zone.y0 <= cy <= zone.y1


def filter_spans_in_rect(spans: list[Span], zone: fitz.Rect) -> list[Span]:
    return [s for s in spans if centroid_in_rect(s.rect, zone)]


def zone_index_for_point(px: float, py: float, parent: fitz.Rect, cols: int, rows: int) -> tuple[int, int]:
    nx = (px - parent.x0) / parent.width * cols
    ny = (py - parent.y0) / parent.height * rows
    ci = int(math.floor(nx))
    ri = int(math.floor(ny))
    ci = max(0, min(cols - 1, ci))
    ri = max(0, min(rows - 1, ri))
    return ci, ri


def zone_label(ci: int, ri: int, sub: int | None = None) -> str:
    base = f"R{ri}C{ci}"
    if sub is None:
        return base
    return f"{base}/S{sub}"


def sub_zone_path(parent_path: str, sk: int) -> str:
    return f"{parent_path}/S{sk}"


def quarter_rects(
    rin_parent: fitz.Rect,
    rcr_parent: fitz.Rect,
    sk: int,
) -> tuple[fitz.Rect, fitz.Rect]:
    """Return (input_rect, creo_rect) for quadrant sk in 0..3 (TL, TR, BL, BR)."""
    si = sk % 2
    rj = sk // 2
    rw_in = rin_parent.width / 2
    rh_in = rin_parent.height / 2
    rw_cr = rcr_parent.width / 2
    rh_cr = rcr_parent.height / 2
    rin = fitz.Rect(
        rin_parent.x0 + si * rw_in,
        rin_parent.y0 + rj * rh_in,
        rin_parent.x0 + (si + 1) * rw_in,
        rin_parent.y0 + (rj + 1) * rh_in,
    )
    rcr = fitz.Rect(
        rcr_parent.x0 + si * rw_cr,
        rcr_parent.y0 + rj * rh_cr,
        rcr_parent.x0 + (si + 1) * rw_cr,
        rcr_parent.y0 + (rj + 1) * rh_cr,
    )
    return rin, rcr


def partition_issues_by_quad(
    issues: list,
    rcr_cell: fitz.Rect,
) -> dict[int, list]:
    """Assign each issue to quadrant 0..3 by Creo bbox centroid within rcr_cell."""
    buckets: dict[int, list] = defaultdict(list)
    mid_x = rcr_cell.x0 + rcr_cell.width / 2
    mid_y = rcr_cell.y0 + rcr_cell.height / 2
    for iss in issues:
        if getattr(iss, "bbox", None) is None:
            buckets[0].append(iss)
            continue
        bb = iss.bbox
        cx = (bb.x0 + bb.x1) / 2
        cy = (bb.y0 + bb.y1) / 2
        si = 0 if cx < mid_x else 1
        rj = 0 if cy < mid_y else 1
        buckets[rj * 2 + si].append(iss)
    return buckets
