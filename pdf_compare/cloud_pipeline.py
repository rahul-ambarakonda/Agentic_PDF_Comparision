"""Cloud-only QA pipeline: pass reference + Creo PDF pages to the vision model."""

from __future__ import annotations

import json
import os

import fitz

from pdf_compare.annotate import annotate_issues_on_pdf, issues_to_geojson_features
from pdf_compare.config import Settings
from pdf_compare.models import BBox, Issue, IssueCategory, IssueSource
from pdf_compare.pipeline import _map_vlm_category, pair_pdf_paths
from pdf_compare.serialize_util import pdf_rect_from_item, quiet_mupdf_warnings, sanitize_for_json
from pdf_compare.vlm_cloud_pair import compare_page_pair_cloud


def _vlm_items_to_issues(items: list[dict], page_index: int) -> list[Issue]:
    out: list[Issue] = []
    for it in items:
        pr = pdf_rect_from_item(it)
        if pr is None:
            continue
        cat = _map_vlm_category(str(it.get("category", "")))
        ref_v = str(it.get("reference_value", "") or "")
        creo_v = str(it.get("creo_value", "") or "")
        detail = str(it.get("detail", "") or "")
        if ref_v or creo_v:
            detail = detail or f"reference={ref_v!s} | creo={creo_v!s}"
        sev = str(it.get("severity", "") or "")
        summary = str(it.get("summary", "QA finding"))
        if sev:
            summary = f"[{sev}] {summary}"
        out.append(
            Issue(
                category=cat,
                source=IssueSource.vlm,
                summary=summary,
                detail=detail,
                bbox=BBox(
                    page=page_index,
                    x0=float(pr.x0),
                    y0=float(pr.y0),
                    x1=float(pr.x1),
                    y1=float(pr.y1),
                ),
                reference_text=(
                    f"ref:{ref_v[:80]} | creo:{creo_v[:80]}"
                    if (ref_v or creo_v)
                    else summary[:160]
                ),
                confidence=float(it.get("confidence", 0.5)),
                raw=sanitize_for_json(it),
            )
        )
    return out


def _issue_to_json(issue: Issue) -> dict:
    data = issue.model_dump(mode="json")
    if data.get("raw") is not None:
        data["raw"] = sanitize_for_json(data["raw"])
    return data


def run_pair_cloud_qa(
    stem: str,
    input_pdf: str,
    creo_pdf: str,
    settings: Settings,
) -> dict:
    quiet_mupdf_warnings()
    in_doc = fitz.open(input_pdf)
    cr_doc = fitz.open(creo_pdf)
    try:
        issues: list[Issue] = []
        n = min(len(in_doc), len(cr_doc))
        if len(in_doc) != len(cr_doc):
            issues.append(
                Issue(
                    category=IssueCategory.other,
                    source=IssueSource.vlm,
                    summary="Page count mismatch between reference and Creo PDFs",
                    detail=f"reference pages={len(in_doc)}, creo pages={len(cr_doc)}",
                    bbox=BBox(page=0, x0=12, y0=12, x1=280, y1=36),
                    confidence=1.0,
                )
            )
        for p in range(n):
            try:
                raw = compare_page_pair_cloud(in_doc[p], cr_doc[p], p, settings)
                issues.extend(_vlm_items_to_issues(raw, p))
            except Exception as ex:
                issues.append(
                    Issue(
                        category=IssueCategory.other,
                        source=IssueSource.vlm,
                        summary=f"[page {p}] Cloud VLM call failed",
                        detail=str(ex)[:500],
                        bbox=BBox(page=p, x0=12, y0=12, x1=400, y1=40),
                        confidence=0.5,
                    )
                )

        out_pdf = os.path.join(settings.output_dir, f"{stem}_annotated_creo.pdf")
        out_json = os.path.join(settings.output_dir, f"{stem}_issues.json")
        annotate_issues_on_pdf(creo_pdf, issues, out_pdf)
        serial = {
            "stem": stem,
            "input_pdf": input_pdf,
            "creo_pdf": creo_pdf,
            "annotated_pdf": out_pdf,
            "issues_json": out_json,
            "issue_count": len(issues),
            "mode": "cloud_vlm_qa_only",
            "issues": [_issue_to_json(m) for m in issues],
            "geojson_style": issues_to_geojson_features(issues),
        }
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(serial, f, indent=2, ensure_ascii=False)
        return serial
    finally:
        in_doc.close()
        cr_doc.close()


def run_all_cloud_qa(settings: Settings) -> list[dict]:
    pairs = pair_pdf_paths(settings)
    if not pairs:
        raise RuntimeError(
            "No matching PDF pairs found. Use the same filename in Input_PDFs and Creo_PDFs."
        )
    return [run_pair_cloud_qa(stem, inp, creo, settings) for stem, inp, creo in pairs]
