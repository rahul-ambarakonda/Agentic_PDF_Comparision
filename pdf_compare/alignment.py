from __future__ import annotations

from dataclasses import dataclass

import fitz
import numpy as np


@dataclass
class Similarity2D:
    """Maps Creo page coordinates (x, y) to source (input) page space: p_in ≈ s * R @ p_creo + t."""

    scale: float
    r: np.ndarray  # 2x2
    t: np.ndarray  # shape (2,)

    def apply(self, xy: tuple[float, float]) -> tuple[float, float]:
        p = np.array([xy[0], xy[1]], dtype=np.float64)
        q = self.scale * (self.r @ p) + self.t
        return float(q[0]), float(q[1])

    def apply_inverse(self, xy_input: tuple[float, float]) -> tuple[float, float]:
        """Map a point from input page space back to Creo page space."""
        p = np.array([xy_input[0], xy_input[1]], dtype=np.float64)
        q = self.r.T @ ((p - self.t) / self.scale)
        return float(q[0]), float(q[1])


def map_input_rect_to_creo(rect: fitz.Rect, T: Similarity2D, page_rect: fitz.Rect) -> fitz.Rect:
    corners = [
        (rect.x0, rect.y0),
        (rect.x1, rect.y0),
        (rect.x1, rect.y1),
        (rect.x0, rect.y1),
    ]
    xs: list[float] = []
    ys: list[float] = []
    for c in corners:
        x, y = T.apply_inverse(c)
        xs.append(x)
        ys.append(y)
    r = fitz.Rect(min(xs), min(ys), max(xs), max(ys)) & page_rect
    return r if not r.is_empty else fitz.Rect(min(xs), min(ys), max(xs), max(ys))


def umeyama_similarity_2d(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """
    Least-squares similarity transform: dst ≈ scale * R @ src + t (src, dst column vectors).
    src, dst: shape (N, 2) row-wise points.
    """
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 2:
        raise ValueError("src and dst must be (N, 2)")
    n = src.shape[0]
    if n < 2:
        raise ValueError("need at least 2 points")

    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    xs = src - mu_s
    xd = dst - mu_d
    cov = (xs.T @ xd) / n
    u, svals, vt = np.linalg.svd(cov)
    r = u @ vt
    if np.linalg.det(r) < 0:
        vt[1, :] *= -1
        r = u @ vt
    var_s = np.mean(np.sum(xs**2, axis=1))
    if var_s < 1e-14:
        return 1.0, np.eye(2), mu_d - mu_s
    scale = np.sum(svals) / var_s
    t = mu_d - scale * (r @ mu_s)
    return float(scale), r.astype(np.float64), t.astype(np.float64)


def fit_similarity_from_pairs(
    creo_xy: np.ndarray,
    input_xy: np.ndarray,
) -> Similarity2D:
    s, r, t = umeyama_similarity_2d(creo_xy, input_xy)
    return Similarity2D(scale=s, r=r, t=t)


def initial_similarity_from_page_rects(
    iw: float,
    ih: float,
    cw: float,
    ch: float,
) -> Similarity2D:
    """Uniform scale + translation aligning page centers (handles different sheet sizes, no rotation)."""
    sx = iw / cw if cw > 0 else 1.0
    sy = ih / ch if ch > 0 else 1.0
    s = float((sx + sy) / 2.0)
    r = np.eye(2, dtype=np.float64)
    ci = np.array([cw / 2, ch / 2], dtype=np.float64)
    ii = np.array([iw / 2, ih / 2], dtype=np.float64)
    t = ii - s * (r @ ci)
    return Similarity2D(scale=s, r=r, t=t)
