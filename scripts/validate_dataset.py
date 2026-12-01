#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import _paths

from targdiff.validation import validate_manifest_main_method, validate_prepared_dataset


def main() -> None:
    p = argparse.ArgumentParser(description="Validate prepared point-cloud datasets.")
    p.add_argument("--data-root", required=True, help="A severity/split root, e.g. prepared/remove_50/train")
    p.add_argument("--num-partial", type=int, default=2048)
    p.add_argument("--num-structure", type=int, default=256)
    p.add_argument("--num-full", type=int, default=2048)
    p.add_argument("--classes", nargs="*")
    p.add_argument("--require-structure-subset", action="store_true", help="Verify every S point exists in P (main method).")
    p.add_argument("--manifest", help="Optional preparation manifest.csv")
    p.add_argument("--require-main-method", action="store_true")
    p.add_argument("--output-json")
    args = p.parse_args()

    if args.require_main_method and not args.manifest:
        p.error("--require-main-method requires --manifest")
    report = validate_prepared_dataset(
        args.data_root,
        num_partial=args.num_partial,
        num_structure=args.num_structure,
        num_full=args.num_full,
        classes=args.classes,
        require_structure_subset=args.require_structure_subset,
    )
    if args.manifest:
        report["manifest"] = validate_manifest_main_method(args.manifest)
        if args.require_main_method and not report["manifest"]["valid_main_method_manifest"]:
            report["valid"] = False
    print(json.dumps(report, indent=2, sort_keys=True))
    if args.output_json:
        output = Path(args.output_json)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, sort_keys=True)
    if not report["valid"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
