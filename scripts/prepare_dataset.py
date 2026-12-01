#!/usr/bin/env python3
from __future__ import annotations

import argparse

import _paths

from targdiff.data.prepare import (
    collect_source_items,
    deterministic_split,
    prepare_controlled_dataset,
    read_split_manifest,
    write_split_manifest,
)


def main() -> None:
    p = argparse.ArgumentParser(description="Prepare controlled point-cloud completion datasets.")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--split-manifest", help="Recommended: source-level split CSV created before cropping.")
    source.add_argument("--input-roots", nargs="+", help="One class directory per root; a split manifest will be generated.")
    p.add_argument("--output-root", required=True)
    p.add_argument("--remove-ratios", type=float, nargs="+", default=[0.25, 0.50, 0.75])
    p.add_argument("--full-points", type=int, default=2048)
    p.add_argument("--partial-points", type=int, default=2048)
    p.add_argument("--structure-points", type=int, default=256)
    p.add_argument("--views-per-ratio", type=int, default=1)
    p.add_argument("--sampler", choices=["fps", "random"], default="fps")
    p.add_argument("--structure-source", choices=["partial"], default="partial")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--train", type=float, default=0.8, help="Used only with --input-roots.")
    p.add_argument("--val", type=float, default=0.1, help="Used only with --input-roots.")
    p.add_argument("--test", type=float, default=0.1, help="Used only with --input-roots.")
    args = p.parse_args()

    if args.split_manifest:
        assignments = read_split_manifest(args.split_manifest)
    else:
        items = collect_source_items(args.input_roots)
        assignments = deterministic_split(items, args.train, args.val, args.test, args.seed)
        write_split_manifest(assignments, f"{args.output_root}/source_split.csv")
        print("Generated source-level split manifest at source_split.csv.")

    manifest = prepare_controlled_dataset(
        assignments=assignments,
        output_root=args.output_root,
        remove_ratios=args.remove_ratios,
        full_points=args.full_points,
        partial_points=args.partial_points,
        structure_points=args.structure_points,
        views_per_ratio=args.views_per_ratio,
        sampler=args.sampler,
        structure_source=args.structure_source,
        seed=args.seed,
    )
    print(f"Prepared dataset: {args.output_root}")
    print(f"Manifest: {manifest}")
    print(f"Dataset metadata: {manifest.parent / 'dataset_metadata.json'}")
    print("Structural condition: FPS sampled from the partial cloud.")


if __name__ == "__main__":
    main()
