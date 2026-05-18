"""Issue list deduplication helpers."""

from __future__ import annotations

import fitz

from pdf_compare.models import BBox, Issue


def dedupe_issues(issues: list[Issue]) -> list[Issue]:
    seen: set[tuple[str, str, str]] = set()
    out: list[Issue] = []
    for iss in issues:
        key = (iss.category.value, iss.zone_path or "", iss.reference_text or "")
        if key in seen:
            continue
        seen.add(key)
        out.append(iss)
    return out


def suppress_subset_issues(issues: list[Issue], contain_frac: float = 0.85) -> list[Issue]:
    with_bb = [x for x in issues if x.bbox is not None]
    rest = [x for x in issues if x.bbox is None]
    if len(with_bb) <= 1:
        return issues

    def area(bb: BBox) -> float:
        return max(0.0, (bb.x1 - bb.x0) * (bb.y1 - bb.y0))

    def contained(inner: BBox, outer: BBox) -> bool:
        if inner.page != outer.page:
            return False
        ri = fitz.Rect(inner.x0, inner.y0, inner.x1, inner.y1)
        ro = fitz.Rect(outer.x0, outer.y0, outer.x1, outer.y1)
        inter = ri & ro
        if inter.is_empty:
            return False
        ia = area(inner)
        return ia > 0 and inter.get_area() / ia >= contain_frac

    ranked = sorted(with_bb, key=lambda x: (-area(x.bbox), -x.confidence))  # type: ignore[arg-type]
    kept: list[Issue] = []
    for cand in ranked:
        cb = cand.bbox
        assert cb is not None
        if any(contained(cb, k.bbox) for k in kept if k.bbox is not None):  # type: ignore[arg-type]
            continue
        kept.append(cand)
    return kept + rest
