# PDF Comparator — Architecture

## Goals

Compare **reference** PDFs (SolidWorks / Solid Edge / Inventor) with **Creo** exports of the same drawing. Report engineering-significant differences only. Output annotated Creo PDFs and JSON.

## Semantics-first pipeline (default)

```mermaid
flowchart TB
  subgraph align [1. Register]
    A[Drawing-only similarity transform]
  end
  subgraph regions [2. Segment]
    D[Drawing canvas]
    T[Parts list table]
    TB[Title block ignored]
  end
  subgraph compare [3. Compare]
    B[ITEM-keyed BOM diff]
    C[Drawing callout match]
    DIM[Drawing dimension match]
  end
  subgraph optional [4. Optional VLM]
    V[Dual-crop confirm top candidates]
  end
  align --> regions --> compare --> optional
```

| Module | Role |
|--------|------|
| `page_regions.py` | `PageLayout`: drawing / table / title rects; filters spans |
| `semantic_compare.py` | Orchestrator: align, BOM, callouts, dimensions |
| `bom_diff.py` | Extract BOM by ITEM; diff qty / part number / description |
| `callout_match.py` | Balloons on drawing only; Creo table digits only as aligned fallback; annotate on **drawing** bbox |
| `drawing_compare.py` | Dimension values on drawing canvas |
| `issue_util.py` | Dedupe and subset suppression |
| `vlm_dual.py` | Side-by-side reference\|Creo crops to confirm script candidates |
| `vlm_prompt.py` | QA-lead prompts (full page + dual-crop confirm) |

Entry: `compare_pages_staged` → `compare_pages_semantic` (`zone_pipeline.py`).

## Alignment

- Similarity transform (scale, rotation, translation) fit from **drawing-canvas** spans only.
- BOM and title block excluded from anchor pairs.

## BOM diff

- Rows keyed by **ITEM** column.
- Compare shared items only for field diffs (`qty`, `part_number`, `description`).
- Row add/remove reported only when ≤2 rows differ (avoids extraction noise).

## Callouts

- Source balloons: digits on **drawing** (not table).
- Creo: drawing balloons first; if none, nearest aligned table digit for pairing only.
- Issue box drawn at **mapped balloon position** on Creo (not in the parts list).

## VLM

- With `VLM_VALIDATE_CANDIDATES=true` (default), cloud/Ollama validates up to `VLM_MAX_CANDIDATES` geometry hits using dual crops.
- `--no-vision` skips VLM entirely.

## CLI

```powershell
.\.venv\Scripts\python scripts\compare_local.py --no-vision
.\.venv\Scripts\python scripts\compare_cloud.py
```
