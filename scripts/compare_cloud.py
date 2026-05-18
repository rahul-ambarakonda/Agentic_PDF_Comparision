#!/usr/bin/env python3
"""Compare Input vs Creo PDFs using cloud vision only (QA lead review)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from pdf_compare.cloud_pipeline import run_all_cloud_qa
from pdf_compare.config import load_settings
from pdf_compare.serialize_util import quiet_mupdf_warnings

quiet_mupdf_warnings()


def main() -> int:
    p = argparse.ArgumentParser(
        description=(
            "Send each reference + Creo PDF page pair to the cloud vision model. "
            "No geometry/text pipeline — the model performs QA-style difference review."
        ),
    )
    p.add_argument("--input-dir", default=None, help="Reference PDF folder (default: Input_PDFs)")
    p.add_argument("--creo-dir", default=None, help="Creo PDF folder (default: Creo_PDFs)")
    p.add_argument("--output-dir", default=None, help="Output folder (default: Output_Annotated_PDFs)")
    args = p.parse_args()
    settings = load_settings(
        input_dir=args.input_dir,
        creo_dir=args.creo_dir,
        output_dir=args.output_dir,
    )
    try:
        summaries = run_all_cloud_qa(settings)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    brief = [
        {
            "stem": s["stem"],
            "issue_count": s["issue_count"],
            "mode": s.get("mode", "cloud_vlm_qa_only"),
            "annotated_pdf": s["annotated_pdf"],
            "issues_json": s["issues_json"],
        }
        for s in summaries
    ]
    print(json.dumps({"pairs_processed": len(summaries), "results": brief}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
