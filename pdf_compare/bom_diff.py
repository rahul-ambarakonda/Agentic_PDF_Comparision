"""ITEM-keyed parts list (BOM) extraction and diff."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import fitz
from rapidfuzz import fuzz

from pdf_compare.compare_engine import Span
from pdf_compare.config import Settings
from pdf_compare.geometry import rect_center
from pdf_compare.models import BBox, Issue, IssueCategory, IssueSource
from pdf_compare.page_regions import PageLayout
from pdf_compare.qa_expert import (
    is_engineering_equivalent,
    is_table_header,
    row_item_number,
    should_report_pair,
)
from pdf_compare.table_util import row_bands, span_col_index, table_col_centers
from pdf_compare.zoning import zone_index_for_point, zone_label


@dataclass
class BomRow:
    item: str
    qty: str = ""
    part_number: str = ""
    description: str = ""
    cells: dict[str, Span] = field(default_factory=dict)

    def cell_text(self, key: str) -> str:
        sp = self.cells.get(key)
        return sp.text.strip() if sp else ""


def _assign_row_cells(
    row_spans: list[Span],
    col_centers: list[float],
    col_tol: float,
) -> dict[str, Span]:
    keys = ("item", "qty", "part_number", "description")
    cells: dict[str, Span] = {}
    for sp in sorted(row_spans, key=lambda s: s.rect.x0):
        if is_table_header(sp.norm):
            continue
        ci = span_col_index(sp, col_centers, col_tol)
        if ci < 0 or ci >= len(keys):
            continue
        key = keys[ci]
        if key not in cells:
            cells[key] = sp
    return cells


def extract_bom(spans: list[Span], layout: PageLayout, settings: Settings) -> dict[str, BomRow]:
    table_spans = [s for s in spans if layout.contains_table(s)]
    if not table_spans:
        return {}
    col_centers = table_col_centers(table_spans)
    col_tol = (
        max(12.0, (col_centers[-1] - col_centers[0]) / max(len(col_centers), 4) * 0.55)
        if len(col_centers) >= 2
        else 40.0
    )
    bands = row_bands(table_spans, settings.row_band_tol_pts)
    bom: dict[str, BomRow] = {}
    for band in bands:
        row_spans = [table_spans[i] for i in band]
        cells = _assign_row_cells(row_spans, col_centers, col_tol)
        item = cells["item"].norm.strip() if "item" in cells else row_item_number(row_spans)
        if not item:
            continue
        bom[item] = BomRow(
            item=item,
            qty=cells["qty"].text.strip() if "qty" in cells else "",
            part_number=cells["part_number"].text.strip() if "part_number" in cells else "",
            description=cells["description"].text.strip() if "description" in cells else "",
            cells=cells,
        )
        if "item" in cells:
            bom[item].cells["item"] = cells["item"]
    return bom


def _bom_issue(
    page_index: int,
    zone_path: str,
    reason: str,
    src_row: BomRow | None,
    creo_row: BomRow | None,
    field: str,
    settings: Settings,
) -> Issue | None:
    src_sp = src_row.cells.get(field) if src_row else None
    creo_sp = creo_row.cells.get(field) if creo_row else None
    if creo_sp is None and src_sp is None:
        return None
    if creo_sp is None:
        r = fitz.Rect(src_sp.rect) if src_sp else fitz.Rect(0, 0, 1, 1)
        return Issue(
            category=IssueCategory.missing_in_creo,
            source=IssueSource.geometry_text,
            summary=f"[{zone_path}] BOM row missing on Creo (ITEM {src_row.item if src_row else '?'})",
            detail=f"field={field} | source={src_sp.text[:80]!r}" if src_sp else "",
            bbox=BBox(page=page_index, x0=r.x0, y0=r.y0, x1=r.x1, y1=r.y1),
            reference_text=src_sp.text[:120] if src_sp else "",
            confidence=0.9,
            zone_path=zone_path,
            raw={"qa_reason": "bom_missing_row", "bom_field": field},
        )
    if src_sp is None:
        bb = creo_sp.rect
        return Issue(
            category=IssueCategory.extra_in_creo,
            source=IssueSource.geometry_text,
            summary=f"[{zone_path}] Extra BOM row on Creo (ITEM {creo_row.item if creo_row else '?'})",
            detail=f"field={field} | creo={creo_sp.text[:80]!r}",
            bbox=BBox(page=page_index, x0=bb.x0, y0=bb.y0, x1=bb.x1, y1=bb.y1),
            reference_text=creo_sp.text[:120],
            confidence=0.85,
            zone_path=zone_path,
            raw={"qa_reason": "bom_extra_row", "bom_field": field},
        )
    na, nb = src_sp.norm, creo_sp.norm
    if is_engineering_equivalent(na, nb, settings):
        return None
    ok, qa_reason = should_report_pair(src_sp, creo_sp, 0.0, float(fuzz.token_sort_ratio(na, nb)), "parts_list", settings)
    if not ok:
        return None
    bb = creo_sp.rect
    src_t = src_sp.text[:80]
    return Issue(
        category=(
            IssueCategory.dimension_value_mismatch
            if qa_reason in ("table_value", "wrong_item_number")
            else IssueCategory.text_mismatch
        ),
        source=IssueSource.geometry_text,
        summary=f"[{zone_path}] Parts list {field} mismatch (ITEM {src_row.item})",
        detail=f"ITEM={src_row.item} | field={field} | source={src_t!r} | creo={creo_sp.text[:80]!r}",
        bbox=BBox(page=page_index, x0=bb.x0, y0=bb.y0, x1=bb.x1, y1=bb.y1),
        reference_text=f"src:{src_t} | creo:{creo_sp.text[:80]}",
        confidence=0.92,
        zone_path=zone_path,
        raw={"qa_reason": qa_reason, "bom_field": field, "bom_item": src_row.item},
    )


def diff_bom(
    bom_in: dict[str, BomRow],
    bom_cr: dict[str, BomRow],
    page_index: int,
    layout_cr: PageLayout,
    cols: int,
    rows: int,
    settings: Settings,
) -> list[Issue]:
    issues: list[Issue] = []
    if not bom_in or not bom_cr:
        return issues
    table_rect = layout_cr.table_rect or layout_cr.inner_rect
    shared = sorted(set(bom_in) & set(bom_cr), key=lambda x: (len(x), x))
    only_in = set(bom_in) - set(bom_cr)
    only_cr = set(bom_cr) - set(bom_in)
    # Skip row add/remove noise when extraction likely incomplete
    if len(only_in) + len(only_cr) <= 2:
        for item in sorted(only_in, key=lambda x: (len(x), x)):
            src_row = bom_in[item]
            cy = sum(rect_center(s.rect)[1] for s in src_row.cells.values()) / max(len(src_row.cells), 1)
            ci, ri = zone_index_for_point((table_rect.x0 + table_rect.x1) / 2, cy, table_rect, cols, rows)
            iss = _bom_issue(page_index, zone_label(ci, ri), "missing", src_row, None, "item", settings)
            if iss:
                issues.append(iss)
        for item in sorted(only_cr, key=lambda x: (len(x), x)):
            creo_row = bom_cr[item]
            cy = sum(rect_center(s.rect)[1] for s in creo_row.cells.values()) / max(len(creo_row.cells), 1)
            ci, ri = zone_index_for_point((table_rect.x0 + table_rect.x1) / 2, cy, table_rect, cols, rows)
            iss = _bom_issue(page_index, zone_label(ci, ri), "extra", None, creo_row, "item", settings)
            if iss:
                issues.append(iss)

    for item in shared:
        src_row = bom_in[item]
        creo_row = bom_cr[item]
        cy = sum(rect_center(s.rect)[1] for s in creo_row.cells.values()) / max(len(creo_row.cells), 1)
        ci, ri = zone_index_for_point((table_rect.x0 + table_rect.x1) / 2, cy, table_rect, cols, rows)
        zid = zone_label(ci, ri)
        for field in ("qty", "part_number", "description"):
            iss = _bom_issue(page_index, zid, "diff", src_row, creo_row, field, settings)
            if iss:
                issues.append(iss)
    return issues
