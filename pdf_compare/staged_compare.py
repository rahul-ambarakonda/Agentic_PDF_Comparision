"""
Comparison entry point (delegates to semantic_compare).
"""

from __future__ import annotations

import fitz

from pdf_compare.config import Settings
from pdf_compare.issue_util import dedupe_issues, suppress_subset_issues
from pdf_compare.models import Issue
from pdf_compare.semantic_compare import compare_pages_semantic

# Re-export for pipeline imports
_dedupe_issues = dedupe_issues


def compare_pages_staged(
    input_page: fitz.Page,
    creo_page: fitz.Page,
    page_index: int,
    settings: Settings,
) -> list[Issue]:
    return compare_pages_semantic(input_page, creo_page, page_index, settings)
