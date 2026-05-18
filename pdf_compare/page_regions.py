"""Semantic page layout: drawing canvas, parts list, title block."""

from __future__ import annotations

from dataclasses import dataclass

import fitz

from pdf_compare.compare_engine import Span
from pdf_compare.geometry import rect_center
from pdf_compare.qa_expert import detect_parts_list_rect, is_title_block_noise


@dataclass(frozen=True)
class PageLayout:
    page_rect: fitz.Rect
    inner_rect: fitz.Rect
    table_rect: fitz.Rect | None
    title_rect: fitz.Rect
    drawing_rect: fitz.Rect

    def contains_table(self, sp: Span) -> bool:
        if self.table_rect is None:
            return False
        cx, cy = rect_center(sp.rect)
        tr = self.table_rect
        return tr.x0 <= cx <= tr.x1 and tr.y0 <= cy <= tr.y1

    def contains_drawing(self, sp: Span) -> bool:
        cx, cy = rect_center(sp.rect)
        dr = self.drawing_rect
        if not (dr.x0 <= cx <= dr.x1 and dr.y0 <= cy <= dr.y1):
            return False
        if self.contains_table(sp) or self.contains_title(sp):
            return False
        return True

    def contains_title(self, sp: Span) -> bool:
        cx, cy = rect_center(sp.rect)
        tr = self.title_rect
        return tr.x0 <= cx <= tr.x1 and tr.y0 <= cy <= tr.y1


def detect_title_block_rect(page_rect: fitz.Rect, table_rect: fitz.Rect | None) -> fitz.Rect:
    """Bottom-right title block band (typical engineering border)."""
    w, h = page_rect.width, page_rect.height
    x0 = page_rect.x0 + w * 0.55
    y0 = page_rect.y0 + h * 0.84
    x1 = page_rect.x1 - w * 0.01
    y1 = page_rect.y1 - h * 0.01
    return fitz.Rect(x0, y0, x1, y1) & page_rect


def fallback_table_rect(inner_rect: fitz.Rect) -> fitz.Rect:
    """Right-upper band when PARTS LIST header is not extracted."""
    w, h = inner_rect.width, inner_rect.height
    return fitz.Rect(
        inner_rect.x0 + w * 0.42,
        inner_rect.y0 + h * 0.02,
        inner_rect.x1 - w * 0.01,
        inner_rect.y0 + h * 0.48,
    ) & inner_rect


def build_page_layout(page: fitz.Page, inner_rect: fitz.Rect, spans: list[Span]) -> PageLayout:
    table = detect_parts_list_rect(spans, inner_rect)
    if table is None:
        right_band = [s for s in spans if (s.rect.x0 + s.rect.x1) / 2 > inner_rect.width * 0.48]
        if len(right_band) >= 12:
            table = fallback_table_rect(inner_rect)
    title = detect_title_block_rect(inner_rect, table)
    drawing = fitz.Rect(inner_rect)
    return PageLayout(
        page_rect=page.rect,
        inner_rect=inner_rect,
        table_rect=table,
        title_rect=title,
        drawing_rect=drawing,
    )


def spans_for_region(
    spans: list[Span],
    layout: PageLayout,
    region: str,
) -> list[Span]:
    out: list[Span] = []
    for sp in spans:
        if region == "drawing" and layout.contains_drawing(sp):
            out.append(sp)
        elif region == "table" and layout.contains_table(sp):
            out.append(sp)
        elif region == "title" and layout.contains_title(sp):
            out.append(sp)
    return out


def filter_drawing_spans(spans: list[Span], layout: PageLayout) -> list[Span]:
    return [
        sp
        for sp in spans_for_region(spans, layout, "drawing")
        if not is_title_block_noise(sp.norm)
        and sp.norm not in {"a", "b", "c", "d", "1", "2", "3", "4", "5"}
    ]


def filter_table_spans(spans: list[Span], layout: PageLayout) -> list[Span]:
    return spans_for_region(spans, layout, "table")
