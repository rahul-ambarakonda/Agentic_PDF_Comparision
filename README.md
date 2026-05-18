# PDF Comparator (SolidWorks / Solid Edge / Inventor vs Creo)

This project compares **reference PDFs** (exported from SolidWorks, Solid Edge, Inventor, or similar) with **Creo PDFs** of the same drawing after translation. It detects **missing text**, **misalignment**, **overlapping text** (and related layout problems), assigns **PDF coordinates** (points, top-left origin), writes a **JSON report**, and produces an **annotated Creo PDF** with numbered callouts.

**Ignored by design:** font family and color differences.

## Folder layout

| Folder | Purpose |
|--------|--------|
| `Input_PDFs/` | Reference platform PDFs (same basename as Creo) |
| `Creo_PDFs/` | Creo-export PDFs |
| `Output_Annotated_PDFs/` | `*_annotated_creo.pdf` and `*_issues.json` |

Matching rule: for each `Something.pdf` in `Input_PDFs`, the tool looks for `Creo_PDFs/Something.pdf` (case-sensitive on some systems; `.PDF` is also tried).

## Approach (two-layer)

1. **Geometry / text (always on):** PyMuPDF extracts text spans and bounding boxes. For each page pair, a **2D similarity** (scale, rotation, translation) maps Creo coordinates into source space using inlier matches, refit over several **phases** (wider spatial gate first, user gate last). One-to-one assignment uses **Hungarian (linear-sum) minimization** plus a **duplicate-label penalty** so repeated strings (for example many `"1"` cells) prefer spatially nearest partners. **Misalignment** uses an **adaptive threshold** from the residual distribution (90th percentile), clamped by `MISALIGN_NORM_DISTANCE` (floor) and `MISALIGN_NORM_MAX` (ceiling). **dimension_value_mismatch** flags paired text whose numeric tokens differ beyond strict tolerances while still co-located. Overlaps require IoU and **coverage of the smaller box**. An optional **edge margin** drops issues centered in the outer frame.
2. **Vision (optional, two backends):** Each Creo page is rasterized and sent to a VLM with a strict JSON schema. Bounding boxes are returned in 0–1000 normalized image coordinates and mapped back to PDF space. Duplicates overlapping geometry findings are merged out.

Run vision **locally** with Ollama or **in the cloud** with any **OpenAI-compatible** Chat Completions API that supports images (OpenAI, Azure OpenAI in chat mode, compatible gateways, etc.).

## Setup

```powershell
cd PDF_Comparator
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
```

Edit `.env`:

- **Ollama:** `OLLAMA_HOST`, `OLLAMA_VLM_MODEL` (e.g. `llava`, `llama3.2-vision`, or another vision model you have pulled).
- **Cloud:** `CLOUD_VLM_BASE_URL`, `CLOUD_VLM_API_KEY`, `CLOUD_VLM_MODEL`.

Optional tuning: see `.env.example` (alignment gates, Hungarian costs, misalignment floor/ceiling, numeric tolerances, overlap thresholds, `IGNORE_EDGE_MARGIN_FRAC`).

### Ollama

Install [Ollama](https://ollama.com), pull a vision model, e.g.:

```bash
ollama pull llava
```

### Run

**Local (geometry + Ollama):**

```powershell
.\.venv\Scripts\python scripts\compare_local.py
```

**Cloud (geometry + API):**

```powershell
.\.venv\Scripts\python scripts\compare_cloud.py
```

**Geometry only (no VLM, fast):**

```powershell
.\.venv\Scripts\python scripts\compare_local.py --no-vision
```

**Alternative entrypoint:**

```powershell
python -m pdf_compare local
python -m pdf_compare cloud --no-vision
```

CLI prints a short JSON summary; full findings are in `Output_Annotated_PDFs/<stem>_issues.json` (including `bbox_pts` per issue).

## Outputs

- **`<stem>_annotated_creo.pdf`:** Creo PDF copy with red rectangles and issue indices.
- **`<stem>_issues.json`:** Machine-readable list: category, source (`geometry_text` | `vlm`), summary, detail, `bbox` (`page`, `x0`, `y0`, `x1`, `y1` in PDF points), `geojson_style` feature list for GIS tools.

## Limits and tuning

- Text that is **only** represented as vectors or embedded as outlines may not appear in the text layer; the VLM pass helps surface visual defects there.
- If misalignment callouts are still too noisy, **raise** `MISALIGN_NORM_MAX` or increase `ALIGN_GATE_NORM_DIST` slightly; if real shifts are missed, **lower** `MISALIGN_NORM_MAX` or tighten `ALIGN_GATE_NORM_DIST`.
- If duplicate table values still swap, **raise** `DUPLICATE_NORM_PENALTY` a few points.
- VLMs can hallucinate; geometry-backed issues are preferred when they overlap the same region.

## License

Use and modify as needed for your organization.
