from __future__ import annotations

import json
import os
from typing import Callable, Literal

import fitz

from pdf_compare.annotate import annotate_issues_on_pdf, issues_to_geojson_features
from pdf_compare.compare_engine import compare_pages_input_vs_creo, detect_overlaps_creo
from pdf_compare.issue_util import suppress_subset_issues
from pdf_compare.zone_pipeline import consolidate_overlap_issues
from pdf_compare.config import Settings
from pdf_compare.geometry import rect_iou
from pdf_compare.models import BBox, Issue, IssueCategory, IssueSource


Backend = Literal["ollama", "cloud", "none"]


def _map_vlm_category(s: str) -> IssueCategory:
    x = (s or "").lower()
    if "overlap" in x:
        return IssueCategory.overlapped_text
    if "callout" in x or "balloon" in x:
        return IssueCategory.text_mismatch
    if "dimension" in x:
        return IssueCategory.dimension_value_mismatch
    if "parts" in x or "list" in x:
        return IssueCategory.text_mismatch
    if "missing" in x:
        return IssueCategory.missing_in_creo
    if "extra" in x:
        return IssueCategory.extra_in_creo
    if "misalign" in x:
        return IssueCategory.misaligned_text
    if "clip" in x or "garbl" in x or "wrong" in x or "illeg" in x:
        return IssueCategory.visual_anomaly
    return IssueCategory.other


def _vlm_dicts_to_issues(items: list[dict], page_index: int) -> list[Issue]:
    out: list[Issue] = []
    for it in items:
        pr = it.get("pdf_rect")
        if pr is None:
            continue
        if not isinstance(pr, fitz.Rect):
            continue
        cat = _map_vlm_category(str(it.get("category", "")))
        out.append(
            Issue(
                category=cat,
                source=IssueSource.vlm,
                summary=str(it.get("summary", "VLM finding")),
                detail=str(it.get("detail", "")),
                bbox=BBox(
                    page=page_index,
                    x0=float(pr.x0),
                    y0=float(pr.y0),
                    x1=float(pr.x1),
                    y1=float(pr.y1),
                ),
                confidence=float(it.get("confidence", 0.5)),
                raw=it,
            )
        )
    return out


def _iou_bboxes(a: BBox, b: BBox) -> float:
    ra = fitz.Rect(a.x0, a.y0, a.x1, a.y1)
    rb = fitz.Rect(b.x0, b.y0, b.x1, b.y1)
    return rect_iou(ra, rb)


def merge_dedupe(issues: list[Issue], iou_merge: float = 0.45) -> list[Issue]:
    """Prefer geometry_text over overlapping VLM boxes on same page."""
    geo = [x for x in issues if x.source == IssueSource.geometry_text and x.bbox is not None]
    vlm = [x for x in issues if x.source == IssueSource.vlm and x.bbox is not None]
    kept_vlm: list[Issue] = []
    for v in vlm:
        vb = v.bbox
        assert vb is not None
        drop = False
        for g in geo:
            gb = g.bbox
            assert gb is not None
            if gb.page != vb.page:
                continue
            if _iou_bboxes(gb, vb) >= iou_merge:
                drop = True
                break
        if not drop:
            kept_vlm.append(v)
    rest = [x for x in issues if x.bbox is None]
    by_page_geo: dict[int, list[Issue]] = {}
    for g in geo:
        p = g.bbox.page  # type: ignore[union-attr]
        by_page_geo.setdefault(p, []).append(g)
    merged_geo: list[Issue] = []
    for p, lst in by_page_geo.items():
        lst_sorted = sorted(lst, key=lambda i: (i.category.value, -i.confidence))
        picked: list[Issue] = []
        for cand in lst_sorted:
            cb = cand.bbox
            assert cb is not None
            dup = False
            for ex in picked:
                eb = ex.bbox
                assert eb is not None
                if cand.category == ex.category and _iou_bboxes(cb, eb) >= iou_merge:
                    dup = True
                    break
            if not dup:
                picked.append(cand)
        merged_geo.extend(picked)
    return merged_geo + kept_vlm + rest


def pair_pdf_paths(settings: Settings) -> list[tuple[str, str, str]]:
    """Return list of (stem, input_path, creo_path)."""
    if not os.path.isdir(settings.input_dir):
        raise FileNotFoundError(settings.input_dir)
    if not os.path.isdir(settings.creo_dir):
        raise FileNotFoundError(settings.creo_dir)
    os.makedirs(settings.output_dir, exist_ok=True)
    pairs: list[tuple[str, str, str]] = []
    for name in sorted(os.listdir(settings.input_dir)):
        if not name.lower().endswith(".pdf"):
            continue
        stem = os.path.splitext(name)[0]
        inp = os.path.join(settings.input_dir, name)
        creo_name = name
        creo = os.path.join(settings.creo_dir, creo_name)
        if not os.path.isfile(creo):
            alt = os.path.join(settings.creo_dir, f"{stem}.PDF")
            if os.path.isfile(alt):
                creo = alt
        if not os.path.isfile(creo):
            continue
        pairs.append((stem, inp, creo))
    return pairs


def run_pair(
    stem: str,
    input_pdf: str,
    creo_pdf: str,
    settings: Settings,
    backend: Backend,
    vision_fn: Callable[[fitz.Page, int, Settings], list[dict]] | None,
) -> dict:
    in_doc = fitz.open(input_pdf)
    cr_doc = fitz.open(creo_pdf)
    try:
        issues: list[Issue] = []
        n_in = len(in_doc)
        n_cr = len(cr_doc)
        if n_in != n_cr:
            issues.append(
                Issue(
                    category=IssueCategory.other,
                    source=IssueSource.geometry_text,
                    summary="Page count mismatch between source and Creo PDFs",
                    detail=f"Source pages={n_in}, Creo pages={n_cr}",
                    bbox=BBox(page=0, x0=12, y0=12, x1=240, y1=36),
                    confidence=1.0,
                )
            )
        n = min(n_in, n_cr)
        for p in range(n):
            ip = in_doc[p]
            cp = cr_doc[p]
            page_issues = compare_pages_input_vs_creo(ip, cp, p, settings)
            if settings.detect_creo_overlaps:
                page_issues.extend(detect_overlaps_creo(cp, p, settings))
            if backend != "none" and settings.vlm_validate_candidates:
                from pdf_compare.vlm_dual import validate_geometry_candidates

                page_issues = validate_geometry_candidates(
                    ip, cp, page_issues, settings, backend  # type: ignore[arg-type]
                )
            elif backend != "none" and vision_fn is not None:
                raw = vision_fn(cp, p, settings)
                page_issues.extend(_vlm_dicts_to_issues(raw, p))
            issues.extend(page_issues)
        issues = consolidate_overlap_issues(issues, settings)
        merged = merge_dedupe(issues)
        merged = suppress_subset_issues(merged, settings.subset_contain_frac)
        out_pdf = os.path.join(settings.output_dir, f"{stem}_annotated_creo.pdf")
        out_json = os.path.join(settings.output_dir, f"{stem}_issues.json")
        annotate_issues_on_pdf(creo_pdf, merged, out_pdf)
        serial = {
            "stem": stem,
            "input_pdf": input_pdf,
            "creo_pdf": creo_pdf,
            "annotated_pdf": out_pdf,
            "issues_json": out_json,
            "issue_count": len(merged),
            "issues": [m.model_dump(mode="json") for m in merged],
            "geojson_style": issues_to_geojson_features(merged),
        }
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(serial, f, indent=2, ensure_ascii=False)
        return serial
    finally:
        in_doc.close()
        cr_doc.close()


def run_all(settings: Settings, backend: Backend) -> list[dict]:
    vision_fn = None
    if backend == "ollama":
        from pdf_compare.vlm_ollama import call_ollama_vision

        vision_fn = call_ollama_vision
    elif backend == "cloud":
        from pdf_compare.vlm_cloud import call_cloud_vision

        vision_fn = call_cloud_vision
    summaries: list[dict] = []
    pairs = pair_pdf_paths(settings)
    if not pairs:
        raise RuntimeError(
            "No matching PDF pairs found. Expected same filename in Input_PDFs and Creo_PDFs.",
        )
    for stem, inp, creo in pairs:
        summaries.append(run_pair(stem, inp, creo, settings, backend, vision_fn))
    return summaries
