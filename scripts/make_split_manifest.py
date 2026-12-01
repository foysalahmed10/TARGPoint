#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections import Counter

import _paths

from targdiff.data.prepare import collect_source_items, deterministic_split, write_split_manifest


def main() -> None:
    p = argparse.ArgumentParser(description="Create a deterministic source-object split manifest before crop generation.")
    p.add_argument("--input-roots", nargs="+", required=True, help="One source directory per class.")
    p.add_argument("--output", required=True, help="CSV manifest path.")
    p.add_argument("--train", type=float, default=0.8)
    p.add_argument("--val", type=float, default=0.1)
    p.add_argument("--test", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    items = collect_source_items(args.input_roots)
    assignments = deterministic_split(items, args.train, args.val, args.test, args.seed)
    write_split_manifest(assignments, args.output)
    counts = Counter(split for _, split in assignments)
    class_counts = Counter(item.class_name for item, _ in assignments)
    print(f"Wrote {len(assignments)} source objects to {args.output}")
    print(f"Split counts: {dict(counts)}")
    print(f"Class counts: {dict(class_counts)}")


if __name__ == "__main__":
    main()
