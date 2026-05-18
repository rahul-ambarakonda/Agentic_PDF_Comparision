#!/usr/bin/env python3
"""Run full comparison: geometric/text analysis + local VLM (Ollama)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from pdf_compare.config import load_settings
from pdf_compare.pipeline import run_all


def main() -> int:
    p = argparse.ArgumentParser(description="Compare Input vs Creo PDFs using geometry + Ollama VLM.")
    p.add_argument("--no-vision", action="store_true", help="Skip VLM; geometry/text only.")
    p.add_argument("--input-dir", default=None)
    p.add_argument("--creo-dir", default=None)
    p.add_argument("--output-dir", default=None)
    args = p.parse_args()
    settings = load_settings(
        input_dir=args.input_dir,
        creo_dir=args.creo_dir,
        output_dir=args.output_dir,
    )
    backend = "none" if args.no_vision else "ollama"
    try:
        summaries = run_all(settings, backend=backend)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    brief = [
        {
            "stem": s["stem"],
            "issue_count": s["issue_count"],
            "annotated_pdf": s["annotated_pdf"],
            "issues_json": s["issues_json"],
        }
        for s in summaries
    ]
    print(json.dumps({"pairs_processed": len(summaries), "results": brief}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
