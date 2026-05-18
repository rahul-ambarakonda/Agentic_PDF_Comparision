from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


def _f(name: str, default: float) -> float:
    v = os.getenv(name)
    if v is None or v.strip() == "":
        return default
    return float(v)


def _i(name: str, default: int) -> int:
    v = os.getenv(name)
    if v is None or v.strip() == "":
        return default
    return int(v)


def _b(name: str, default: bool) -> bool:
    v = os.getenv(name)
    if v is None or v.strip() == "":
        return default
    return v.strip().lower() in ("1", "true", "yes", "y", "on")


@dataclass(frozen=True)
class Settings:
    input_dir: str
    creo_dir: str
    output_dir: str
    render_dpi: int
    # Matching / alignment (per drawing page)
    text_match_threshold: int
    misalign_norm_distance: float
    misalign_norm_max: float
    align_gate_norm_dist: float
    align_refit_iters: int
    align_min_pairs: int
    align_refit_min_fuzz: int
    match_dist_penalty: float
    assignment_cost_base: float
    assignment_dist_penalty: float
    duplicate_norm_penalty: float
    numeric_pair_rel_tol: float
    numeric_pair_abs_tol: float
    numeric_strict_rel_tol: float
    numeric_strict_abs_tol: float
    dimension_match_max_norm_dist: float
    # Noise control
    ignore_edge_margin_frac: float
    min_span_norm_len: int
    overlap_iou_min: float
    overlap_min_cover_frac: float
    # Zone-based consolidation
    use_zoned_compare: bool
    zone_grid_cols: int
    zone_grid_rows: int
    zone_drill_threshold: int
    zone_drill_pad_frac: float
    zone_max_drill_depth: int
    zone_min_cell_pts: float
    # Staged compare (spatial-first per zone)
    spatial_match_max_norm_dist: float
    spatial_match_short_norm_dist: float
    text_match_same_threshold: int
    text_mismatch_threshold: int
    orphan_max_norm_dist: float
    anchor_gate_norm_dist: float
    anchor_min_fuzz: int
    subset_contain_frac: float
    short_reconcile_norm_dist: float
    row_band_tol_pts: float
    zone_label_drill_depth: int
    issue_cluster_merge_pt: float
    max_consolidated_issues: int
    # QA expert filters
    qa_text_equivalent_fuzz: int
    qa_dim_rel_tol: float
    qa_dim_abs_tol: float
    qa_table_numeric_fuzz_max: int
    qa_table_text_fuzz_max: int
    table_col_max_norm_dist: float
    table_row_max_norm_dist: float
    detect_creo_overlaps: bool
    callout_match_max_norm_dist: float
    vlm_validate_candidates: bool
    vlm_max_candidates: int
    vlm_crop_pad_pts: float
    # VLM
    ollama_host: str
    ollama_model: str
    cloud_base_url: str
    cloud_api_key: str
    cloud_model: str


def load_settings(
    input_dir: str | None = None,
    creo_dir: str | None = None,
    output_dir: str | None = None,
) -> Settings:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return Settings(
        input_dir=input_dir or os.path.join(root, "Input_PDFs"),
        creo_dir=creo_dir or os.path.join(root, "Creo_PDFs"),
        output_dir=output_dir or os.path.join(root, "Output_Annotated_PDFs"),
        render_dpi=_i("PDF_RENDER_DPI", 120),
        text_match_threshold=_i("TEXT_MATCH_THRESHOLD", 76),
        misalign_norm_distance=_f("MISALIGN_NORM_DISTANCE", 0.028),
        misalign_norm_max=_f("MISALIGN_NORM_MAX", 0.18),
        align_gate_norm_dist=_f("ALIGN_GATE_NORM_DIST", 0.28),
        align_refit_iters=_i("ALIGN_REFIT_ITERS", 3),
        align_min_pairs=_i("ALIGN_MIN_PAIRS", 4),
        align_refit_min_fuzz=_i("ALIGN_REFIT_MIN_FUZZ", 82),
        match_dist_penalty=_f("MATCH_DIST_PENALTY", 145.0),
        assignment_cost_base=_f("ASSIGNMENT_COST_BASE", 66.0),
        assignment_dist_penalty=_f("ASSIGNMENT_DIST_PENALTY", 88.0),
        duplicate_norm_penalty=_f("DUPLICATE_NORM_PENALTY", 6.0),
        numeric_pair_rel_tol=_f("NUMERIC_PAIR_REL_TOL", 0.012),
        numeric_pair_abs_tol=_f("NUMERIC_PAIR_ABS_TOL", 0.35),
        numeric_strict_rel_tol=_f("NUMERIC_STRICT_REL_TOL", 0.0015),
        numeric_strict_abs_tol=_f("NUMERIC_STRICT_ABS_TOL", 0.12),
        dimension_match_max_norm_dist=_f("DIMENSION_MATCH_MAX_NORM_DIST", 0.042),
        ignore_edge_margin_frac=_f("IGNORE_EDGE_MARGIN_FRAC", 0.035),
        min_span_norm_len=_i("MIN_SPAN_NORM_LEN", 1),
        overlap_iou_min=_f("OVERLAP_IOU_MIN", 0.14),
        overlap_min_cover_frac=_f("OVERLAP_MIN_COVER_FRAC", 0.28),
        use_zoned_compare=_b("USE_ZONED_COMPARE", True),
        zone_grid_cols=_i("ZONE_GRID_COLS", 3),
        zone_grid_rows=_i("ZONE_GRID_ROWS", 2),
        zone_drill_threshold=_i("ZONE_DRILL_THRESHOLD", 10),
        zone_drill_pad_frac=_f("ZONE_DRILL_PAD_FRAC", 0.06),
        zone_max_drill_depth=_i("ZONE_MAX_DRILL_DEPTH", 8),
        zone_min_cell_pts=_f("ZONE_MIN_CELL_PTS", 18.0),
        spatial_match_max_norm_dist=_f("SPATIAL_MATCH_MAX_NORM_DIST", 0.048),
        spatial_match_short_norm_dist=_f("SPATIAL_MATCH_SHORT_NORM_DIST", 0.036),
        text_match_same_threshold=_i("TEXT_MATCH_SAME_THRESHOLD", 93),
        text_mismatch_threshold=_i("TEXT_MISMATCH_THRESHOLD", 92),
        orphan_max_norm_dist=_f("ORPHAN_MAX_NORM_DIST", 0.058),
        anchor_gate_norm_dist=_f("ANCHOR_GATE_NORM_DIST", 0.26),
        anchor_min_fuzz=_i("ANCHOR_MIN_FUZZ", 78),
        subset_contain_frac=_f("SUBSET_CONTAIN_FRAC", 0.85),
        short_reconcile_norm_dist=_f("SHORT_RECONCILE_NORM_DIST", 0.055),
        row_band_tol_pts=_f("ROW_BAND_TOL_PTS", 14.0),
        zone_label_drill_depth=_i("ZONE_LABEL_DRILL_DEPTH", 3),
        issue_cluster_merge_pt=_f("ISSUE_CLUSTER_MERGE_PT", 220.0),
        max_consolidated_issues=_i("MAX_CONSOLIDATED_ISSUES", 0),
        qa_text_equivalent_fuzz=_i("QA_TEXT_EQUIVALENT_FUZZ", 96),
        qa_dim_rel_tol=_f("QA_DIM_REL_TOL", 0.008),
        qa_dim_abs_tol=_f("QA_DIM_ABS_TOL", 2.0),
        qa_table_numeric_fuzz_max=_i("QA_TABLE_NUMERIC_FUZZ_MAX", 88),
        qa_table_text_fuzz_max=_i("QA_TABLE_TEXT_FUZZ_MAX", 82),
        table_col_max_norm_dist=_f("TABLE_COL_MAX_NORM_DIST", 0.065),
        table_row_max_norm_dist=_f("TABLE_ROW_MAX_NORM_DIST", 0.04),
        detect_creo_overlaps=_b("DETECT_CREO_OVERLAPS", False),
        callout_match_max_norm_dist=_f("CALLOUT_MATCH_MAX_NORM_DIST", 0.038),
        vlm_validate_candidates=_b("VLM_VALIDATE_CANDIDATES", True),
        vlm_max_candidates=_i("VLM_MAX_CANDIDATES", 12),
        vlm_crop_pad_pts=_f("VLM_CROP_PAD_PTS", 28.0),
        ollama_host=os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/"),
        ollama_model=os.getenv("OLLAMA_VLM_MODEL", "llava"),
        cloud_base_url=os.getenv("CLOUD_VLM_BASE_URL", "https://api.openai.com/v1").rstrip("/"),
        cloud_api_key=os.getenv("CLOUD_VLM_API_KEY", ""),
        cloud_model=os.getenv("CLOUD_VLM_MODEL", "claude-opus-4-6"),
    )
