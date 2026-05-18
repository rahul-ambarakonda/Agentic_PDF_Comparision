from __future__ import annotations

import fitz

from pdf_compare.models import BBox, Issue


def annotate_issues_on_pdf(
    creo_pdf_path: str,
    issues: list[Issue],
    output_pdf_path: str,
) -> None:
    doc = fitz.open(creo_pdf_path)
    try:
        for idx, issue in enumerate(issues, start=1):
            if issue.bbox is None:
                continue
            bb = issue.bbox
            if bb.page >= len(doc):
                continue
            page = doc[bb.page]
            r = fitz.Rect(bb.x0, bb.y0, bb.x1, bb.y1)
            r = r & page.rect
            if r.is_empty:
                continue
            if issue.category.value in ("text_mismatch", "dimension_value_mismatch"):
                color = (0.85, 0.1, 0.75)
            elif issue.category.value == "missing_in_creo":
                color = (0.95, 0.55, 0.1)
            elif issue.category.value == "extra_in_creo":
                color = (0.2, 0.45, 1.0)
            else:
                color = (1, 0.2, 0.1)
            page.draw_rect(r, color=color, width=1.2)
            tip = fitz.Rect(r.x0, max(0, r.y0 - 14), r.x0 + 36, r.y0 + 2)
            tip &= page.rect
            if not tip.is_empty:
                page.draw_rect(tip, color=color, fill=color)
                page.insert_text(
                    fitz.Point(tip.x0 + 3, tip.y1 - 3),
                    str(idx),
                    fontsize=8,
                    fontname="helv",
                    color=(1, 1, 1),
                )
            if issue.reference_text and "| creo:" in issue.reference_text:
                page.insert_text(
                    fitz.Point(r.x0, min(page.rect.y1 - 8, r.y1 + 10)),
                    issue.reference_text[:70],
                    fontsize=6,
                    fontname="helv",
                    color=color,
                )
        doc.save(output_pdf_path, garbage=4, deflate=True)
    finally:
        doc.close()


def issues_to_geojson_features(issues: list[Issue]) -> list[dict]:
    feats: list[dict] = []
    for i, issue in enumerate(issues, start=1):
        if issue.bbox is None:
            continue
        bb = issue.bbox
        feats.append(
            {
                "id": i,
                "category": issue.category.value,
                "source": issue.source.value,
                "summary": issue.summary,
                "detail": issue.detail,
                "page": bb.page,
                "bbox_pts": {"x0": bb.x0, "y0": bb.y0, "x1": bb.x1, "y1": bb.y1},
                "reference_text": issue.reference_text,
                "confidence": issue.confidence,
                "zone_path": issue.zone_path,
            }
        )
    return feats
