"""Zone-wise comparison entry — delegates to two-stage staged_compare."""

from __future__ import annotations

import fitz

from pdf_compare.config import Settings
from pdf_compare.models import Issue, IssueCategory
from pdf_compare.staged_compare import compare_pages_staged, suppress_subset_issues


def consolidate_overlap_issues(issues: list[Issue], settings: Settings) -> list[Issue]:
    """Keep overlap checks; merge only when many overlap boxes stack."""
    from collections import defaultdict

    by_page: dict[int, list[Issue]] = defaultdict(list)
    rest: list[Issue] = []
    for iss in issues:
        if iss.category == IssueCategory.overlapped_text and iss.bbox is not None:
            by_page[iss.bbox.page].append(iss)
        else:
            rest.append(iss)
    out = list(rest)
    for p, lst in sorted(by_page.items()):
        if len(lst) <= 1:
            out.extend(lst)
        else:
            bbs = [i.bbox for i in lst if i.bbox is not None]
            if not bbs:
                continue
            u = fitz.Rect(
                min(b.x0 for b in bbs),
                min(b.y0 for b in bbs),
                max(b.x1 for b in bbs),
                max(b.y1 for b in bbs),
            )
            out.append(
                Issue(
                    category=IssueCategory.overlapped_text,
                    source=lst[0].source,
                    summary=f"Overlapping text ({len(lst)} regions)",
                    detail="; ".join(i.reference_text[:60] for i in lst[:6]),
                    bbox=lst[0].bbox.model_copy() if lst[0].bbox else None,
                    reference_text=lst[0].reference_text,
                    confidence=max(i.confidence for i in lst),
                    zone_path=f"page{p}-overlap",
                )
            )
    return suppress_subset_issues(out, settings.subset_contain_frac)


def compare_pages_zoned(
    input_page: fitz.Page,
    creo_page: fitz.Page,
    page_index: int,
    settings: Settings,
) -> list[Issue]:
    return compare_pages_staged(input_page, creo_page, page_index, settings)
