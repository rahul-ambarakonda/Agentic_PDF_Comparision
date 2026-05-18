from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class IssueSource(str, Enum):
    """Where the issue was detected."""

    geometry_text = "geometry_text"
    vlm = "vlm"


class IssueCategory(str, Enum):
    missing_in_creo = "missing_in_creo"
    extra_in_creo = "extra_in_creo"
    misaligned_text = "misaligned_text"
    text_mismatch = "text_mismatch"
    dimension_value_mismatch = "dimension_value_mismatch"
    overlapped_text = "overlapped_text"
    visual_anomaly = "visual_anomaly"
    other = "other"


class BBox(BaseModel):
    """PDF coordinates in points (origin top-left), page index 0-based."""

    page: int = Field(ge=0)
    x0: float
    y0: float
    x1: float
    y1: float

    def as_tuple(self) -> tuple[float, float, float, float]:
        return (self.x0, self.y0, self.x1, self.y1)

    def normalized_center(self, page_w: float, page_h: float) -> tuple[float, float]:
        cx = (self.x0 + self.x1) / 2 / page_w
        cy = (self.y0 + self.y1) / 2 / page_h
        return cx, cy


class Issue(BaseModel):
    category: IssueCategory
    source: IssueSource
    summary: str
    detail: str = ""
    bbox: BBox | None = None
    reference_text: str = ""
    confidence: float = 1.0
    zone_path: str = ""
    raw: dict[str, Any] | None = None
