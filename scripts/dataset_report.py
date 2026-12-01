#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import _paths

from targdiff.data.prepare import dataset_manifest_summary
from targdiff.validation import validate_manifest_main_method


def main() -> None:
    p = argparse.ArgumentParser(description="Summarize and audit a prepared point-cloud dataset manifest.")
    p.add_argument("--manifest", required=True)
    p.add_argument("--output")
    p.add_argument("--require-main-method", action="store_true")
    args = p.parse_args()

    summary = dataset_manifest_summary(args.manifest)
    summary["main_method_audit"] = validate_manifest_main_method(args.manifest)
    text = json.dumps(summary, indent=2, sort_keys=True)
    print(text)
    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text + "\n", encoding="utf-8")
    if args.require_main_method and not summary["main_method_audit"]["valid_main_method_manifest"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
