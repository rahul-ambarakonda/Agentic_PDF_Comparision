from __future__ import annotations

import math

import fitz  # PyMuPDF


def rect_iou(a: fitz.Rect, b: fitz.Rect) -> float:
    inter = a & b
    if inter.is_empty:
        return 0.0
    ia = inter.get_area()
    ua = a.get_area() + b.get_area() - ia
    if ua <= 0:
        return 0.0
    return ia / ua


def rect_center(r: fitz.Rect) -> tuple[float, float]:
    return (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2


def norm_distance(
    r1: fitz.Rect,
    r2: fitz.Rect,
    w1: float,
    h1: float,
    w2: float,
    h2: float,
) -> float:
    """Normalized Euclidean distance between rect centers (each in its own page space)."""
    c1 = rect_center(r1)
    c2 = rect_center(r2)
    n1 = (c1[0] / w1, c1[1] / h1)
    n2 = (c2[0] / w2, c2[1] / h2)
    return math.hypot(n1[0] - n2[0], n1[1] - n2[1])


def map_rect_to_page(
    r: fitz.Rect,
    src_w: float,
    src_h: float,
    dst_w: float,
    dst_h: float,
) -> fitz.Rect:
    sx = dst_w / src_w
    sy = dst_h / src_h
    return fitz.Rect(r.x0 * sx, r.y0 * sy, r.x1 * sx, r.y1 * sy)
