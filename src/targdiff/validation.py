from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from .data.io import load_point_cloud


def _max_subset_distance(structure: np.ndarray, partial: np.ndarray, chunk: int = 256) -> float:
    distance = 0.0
    for start in range(0, len(structure), chunk):
        query = structure[start:start + chunk]
        squared = ((query[:, None, :] - partial[None, :, :]) ** 2).sum(axis=2)
        distance = max(distance, float(np.sqrt(squared.min(axis=1)).max()))
    return distance


def _files(directory: Path) -> dict[str, Path]:
    if not directory.is_dir():
        raise ValueError(f"Missing dataset directory: {directory}")
    files = {}
    for path in sorted(directory.iterdir()):
        if path.is_file() and path.suffix.lower() == ".txt":
            if path.stem in files:
                raise ValueError(f"Duplicate sample: {path}")
            files[path.stem] = path
    return files


def validate_prepared_dataset(
    data_root: str | Path,
    num_partial: int = 2048,
    num_structure: int = 256,
    num_full: int = 2048,
    classes: list[str] | None = None,
    require_structure_subset: bool = False,
    subset_tolerance: float = 2e-6,
) -> dict:
    root = Path(data_root)
    if not root.is_dir():
        raise ValueError(f"Missing dataset root: {root}")
    available = {p.name for p in root.iterdir() if p.is_dir()}
    selected = sorted(available if classes is None else set(classes))
    if not selected or not set(selected) <= available:
        raise ValueError("No valid class directories selected")
    expected = {"partial": num_partial, "structure": num_structure, "full": num_full}
    if min(expected.values()) <= 0 or subset_tolerance < 0:
        raise ValueError("Invalid point counts or subset tolerance")
    counts = {}
    failures = 0
    worst = 0.0
    for name in selected:
        files = {tag: _files(root / name / tag) for tag in expected}
        keys = set(files["partial"])
        if not keys or any(set(mapping) != keys for mapping in files.values()):
            raise ValueError(f"Missing or unmatched samples in class {name}")
        counts[name] = len(keys)
        for key in sorted(keys):
            clouds = {}
            for tag, count in expected.items():
                cloud = load_point_cloud(files[tag][key])
                if len(cloud) != count:
                    raise ValueError(f"{files[tag][key]}: expected {count} points, found {len(cloud)}")
                clouds[tag] = cloud
            if require_structure_subset:
                distance = _max_subset_distance(clouds["structure"], clouds["partial"])
                failures += int(distance > subset_tolerance)
                worst = max(worst, distance)
    return {
        "data_root": str(root), "samples": sum(counts.values()), "class_counts": counts,
        "structure_subset_checked": bool(require_structure_subset),
        "structure_subset_failures": failures, "worst_structure_to_partial_distance": worst,
        "valid": failures == 0,
    }


def validate_manifest_main_method(path: str | Path) -> dict:
    with Path(path).open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    oracle = sum(r.get("privileged_oracle", "false").lower() == "true" for r in rows)
    non_partial = sum(r.get("structure_source") != "partial" for r in rows)
    source_splits: dict[tuple[str, str], set[str]] = {}
    path_splits: dict[str, set[str]] = {}
    invalid = 0
    for row in rows:
        name, relative, split = (row.get(k, "") for k in ("class_name", "relative_path", "split"))
        if not name or not relative or split not in {"train", "val", "test"}:
            invalid += 1
        source_splits.setdefault((name, relative), set()).add(split)
        if row.get("source_path"):
            path_splits.setdefault(row["source_path"], set()).add(split)
    leakage = sum(len(splits) > 1 for splits in source_splits.values())
    path_leakage = sum(len(splits) > 1 for splits in path_splits.values())
    return {
        "rows": len(rows), "oracle_rows": oracle, "non_partial_structure_rows": non_partial,
        "source_split_leakage_count": leakage, "source_path_leakage_count": path_leakage,
        "invalid_rows": invalid,
        "valid_main_method_manifest": bool(rows) and not any((oracle, non_partial, leakage, path_leakage, invalid)),
    }
