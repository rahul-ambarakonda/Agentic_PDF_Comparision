"""Allow: python -m pdf_compare local|cloud [--no-vision] ..."""

from __future__ import annotations

import argparse
import json
import sys

from pdf_compare.config import load_settings
from pdf_compare.pipeline import run_all


def main() -> int:
    p = argparse.ArgumentParser(prog="python -m pdf_compare")
    sub = p.add_subparsers(dest="cmd", required=True)
    pl = sub.add_parser("local", help="Geometry + Ollama VLM")
    pl.add_argument("--no-vision", action="store_true")
    pl.add_argument("--input-dir", default=None)
    pl.add_argument("--creo-dir", default=None)
    pl.add_argument("--output-dir", default=None)
    pc = sub.add_parser("cloud", help="Geometry + cloud vision API")
    pc.add_argument("--no-vision", action="store_true")
    pc.add_argument("--input-dir", default=None)
    pc.add_argument("--creo-dir", default=None)
    pc.add_argument("--output-dir", default=None)
    args = p.parse_args()
    settings = load_settings(
        input_dir=getattr(args, "input_dir", None),
        creo_dir=getattr(args, "creo_dir", None),
        output_dir=getattr(args, "output_dir", None),
    )
    if args.cmd == "local":
        backend = "none" if args.no_vision else "ollama"
    else:
        backend = "none" if args.no_vision else "cloud"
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
