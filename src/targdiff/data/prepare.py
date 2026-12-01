from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence
import csv
import hashlib
import json
import numpy as np

from .io import VALID_SUFFIXES, load_point_cloud, normalize_point_cloud, save_point_cloud, stable_int
from .sampling import directional_crop_exact, resample_points


@dataclass(frozen=True)
class SourceItem:
    class_name: str
    relative_path: Path
    source_path: Path

    @property
    def source_id(self) -> str:
        return f"{self.class_name}/{self.relative_path.as_posix()}"


def collect_source_items(input_roots: Sequence[str | Path]) -> list[SourceItem]:
    """Treat each provided root as one class directory and collect supported clouds recursively."""
    items: list[SourceItem] = []
    class_names: set[str] = set()
    for root_like in input_roots:
        root = Path(root_like).resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"Class root is not a directory: {root}")
        class_name = root.name
        if class_name in class_names:
            raise ValueError(f"Duplicate class folder name: {class_name}")
        class_names.add(class_name)
        files = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in VALID_SUFFIXES)
        if not files:
            raise ValueError(f"No supported point clouds found under: {root}")
        for path in files:
            items.append(SourceItem(class_name, path.relative_to(root), path))
    return items


def deterministic_split(
    items: Sequence[SourceItem],
    train: float,
    val: float,
    test: float,
    seed: int = 42,
) -> list[tuple[SourceItem, str]]:
    """Create a deterministic class-stratified split at source-object level."""
    ratios = np.asarray([train, val, test], dtype=np.float64)
    if np.any(ratios < 0) or not np.isclose(ratios.sum(), 1.0, atol=1e-8):
        raise ValueError("train + val + test ratios must sum to 1.0 and be non-negative")

    by_class: dict[str, list[SourceItem]] = {}
    for item in items:
        by_class.setdefault(item.class_name, []).append(item)

    out: list[tuple[SourceItem, str]] = []
    for class_name in sorted(by_class):
        group = sorted(by_class[class_name], key=lambda x: x.relative_path.as_posix())
        rng = np.random.default_rng(stable_int(f"split:{seed}:{class_name}"))
        order = rng.permutation(len(group))
        group = [group[i] for i in order]
        n = len(group)
        # Largest-remainder allocation keeps counts summing exactly to n.
        exact = ratios * n
        counts = np.floor(exact).astype(int)
        remainder = n - int(counts.sum())
        for idx in np.argsort(-(exact - counts), kind="stable")[:remainder]:
            counts[idx] += 1
        labels = ["train"] * counts[0] + ["val"] * counts[1] + ["test"] * counts[2]
        out.extend(zip(group, labels))
    return sorted(out, key=lambda pair: (pair[1], pair[0].class_name, pair[0].relative_path.as_posix()))


def write_split_manifest(assignments: Sequence[tuple[SourceItem, str]], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["class_name", "relative_path", "source_path", "split"])
        for item, split in assignments:
            writer.writerow([item.class_name, item.relative_path.as_posix(), str(item.source_path), split])


def read_split_manifest(path: str | Path) -> list[tuple[SourceItem, str]]:
    manifest_path = Path(path).resolve()
    rows: list[tuple[SourceItem, str]] = []
    with manifest_path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            split = row["split"].strip().lower()
            if split not in {"train", "val", "test"}:
                raise ValueError(f"Invalid split '{split}' in {manifest_path}")
            source_path = Path(row["source_path"])
            if not source_path.is_absolute():
                source_path = (manifest_path.parent / source_path).resolve()
            else:
                source_path = source_path.resolve()
            rows.append((SourceItem(row["class_name"], Path(row["relative_path"]), source_path), split))
    if not rows:
        raise ValueError(f"Split manifest is empty: {manifest_path}")
    return rows


def _flat_stem(relative_path: Path) -> str:
    parts = list(relative_path.with_suffix("").parts)
    return "__".join(parts)


def prepare_controlled_dataset(
    assignments: Sequence[tuple[SourceItem, str]],
    output_root: str | Path,
    remove_ratios: Iterable[float] = (0.25, 0.50, 0.75),
    full_points: int = 2048,
    partial_points: int = 2048,
    structure_points: int = 256,
    views_per_ratio: int = 1,
    sampler: str = "fps",
    structure_source: str = "partial",
    seed: int = 42,
) -> Path:
    """Prepare directional crops and structural subsets from source-level splits."""
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    ratios = tuple(float(r) for r in remove_ratios)
    if not ratios:
        raise ValueError("At least one remove ratio is required")
    if any(not (0.0 < r < 1.0) for r in ratios):
        raise ValueError("All remove ratios must be strictly between 0 and 1")
    if full_points <= 0 or partial_points <= 0 or structure_points <= 0:
        raise ValueError("Point counts must be positive")
    if views_per_ratio <= 0:
        raise ValueError("views_per_ratio must be positive")
    if structure_source != "partial":
        raise ValueError("Structure must be sampled from the partial observation")
    if not assignments:
        raise ValueError("No source objects supplied")
    if sampler not in {"fps", "random"}:
        raise ValueError("Unknown sampling method")
    if len({round(r * 100) for r in ratios}) != len(ratios):
        raise ValueError("Remove ratios must have distinct percentage directory names")
    source_ids = set()
    source_paths = set()
    for item, split in assignments:
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Unsupported split: {split}")
        if (not item.class_name or item.class_name in {".", ".."}
                or "/" in item.class_name or "\\" in item.class_name):
            raise ValueError("Invalid class directory name")
        if item.relative_path.is_absolute() or ".." in item.relative_path.parts:
            raise ValueError("Invalid relative source path")
        resolved = item.source_path.resolve()
        if item.source_id in source_ids or resolved in source_paths:
            raise ValueError(f"Duplicate source object: {item.source_id}")
        source_ids.add(item.source_id)
        source_paths.add(resolved)
    if (output_root / "manifest.csv").exists() or any(output_root.glob("remove_*")):
        raise FileExistsError("Choose a new output root to avoid mixing prepared datasets")

    manifest_rows: list[dict[str, str]] = []
    seen_ids: set[str] = set()
    seen_output_keys: set[tuple[str, str, str, str]] = set()
    for item, split in assignments:
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Unsupported split: {split}")
        if item.source_id in seen_ids:
            raise ValueError(f"Duplicate source object in assignments: {item.source_id}")
        seen_ids.add(item.source_id)
        dense = normalize_point_cloud(load_point_cloud(item.source_path))
        full_seed = stable_int(f"full:{seed}:{item.source_id}")
        full_rng = np.random.default_rng(full_seed)
        full_pc = resample_points(dense, full_points, full_rng, method=sampler)
        stem = _flat_stem(item.relative_path)

        for remove_ratio in ratios:
            ratio_tag = f"remove_{int(round(remove_ratio * 100)):02d}"
            for view_id in range(views_per_ratio):
                local_seed = stable_int(f"crop:{seed}:{item.source_id}:{remove_ratio:.8f}:{view_id}")
                crop_rng = np.random.default_rng(local_seed)
                partial_visible, view_vec, _ = directional_crop_exact(dense, remove_ratio, crop_rng)
                partial_seed = stable_int(f"partial:{seed}:{item.source_id}:{remove_ratio:.8f}:{view_id}")
                partial_rng = np.random.default_rng(partial_seed)
                partial_pc = resample_points(partial_visible, partial_points, partial_rng, method=sampler)

                structure_seed = stable_int(f"struct:{seed}:{item.source_id}:{remove_ratio:.8f}:{view_id}")
                struct_rng = np.random.default_rng(structure_seed)
                structure_pc = resample_points(partial_pc, structure_points, struct_rng, method="fps")

                suffix = f"__v{view_id:02d}" if views_per_ratio > 1 else ""
                file_name = f"{stem}{suffix}.txt"
                output_key = (ratio_tag, split, item.class_name, file_name)
                if output_key in seen_output_keys:
                    raise ValueError(
                        "Flattened filename collision detected for prepared dataset: "
                        f"ratio={ratio_tag}, split={split}, class={item.class_name}, file={file_name}. "
                        "Rename one source path or change the flattening convention before preparation."
                    )
                seen_output_keys.add(output_key)
                base = output_root / ratio_tag / split / item.class_name
                partial_out = base / "partial" / file_name
                structure_out = base / "structure" / file_name
                full_out = base / "full" / file_name
                save_point_cloud(partial_out, partial_pc)
                save_point_cloud(structure_out, structure_pc)
                save_point_cloud(full_out, full_pc)

                manifest_rows.append({
                    "class_name": item.class_name,
                    "relative_path": item.relative_path.as_posix(),
                    "source_path": str(item.source_path),
                    "split": split,
                    "ratio_tag": ratio_tag,
                    "remove_ratio": f"{remove_ratio:.8f}",
                    "keep_ratio": f"{1.0 - remove_ratio:.8f}",
                    "view_id": str(view_id),
                    "crop_seed": str(local_seed),
                    "full_seed": str(full_seed),
                    "partial_seed": str(partial_seed),
                    "structure_seed": str(structure_seed),
                    "dense_points": str(dense.shape[0]),
                    "visible_points_after_crop": str(partial_visible.shape[0]),
                    "full_points_saved": str(full_pc.shape[0]),
                    "partial_points_saved": str(partial_pc.shape[0]),
                    "structure_points_saved": str(structure_pc.shape[0]),
                    "structure_source": structure_source,
                    "privileged_oracle": "false",
                    "sampler": sampler,
                    "view_x": f"{view_vec[0]:.9f}",
                    "view_y": f"{view_vec[1]:.9f}",
                    "view_z": f"{view_vec[2]:.9f}",
                    "partial_path": str(partial_out),
                    "structure_path": str(structure_out),
                    "full_path": str(full_out),
                })

    manifest_path = output_root / "manifest.csv"
    fields = [
        "class_name", "relative_path", "source_path", "split", "ratio_tag", "remove_ratio", "keep_ratio",
        "view_id", "crop_seed", "full_seed", "partial_seed", "structure_seed", "dense_points", "visible_points_after_crop", "full_points_saved",
        "partial_points_saved", "structure_points_saved", "structure_source", "privileged_oracle", "sampler",
        "view_x", "view_y", "view_z", "partial_path", "structure_path", "full_path",
    ]
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(manifest_rows)
    write_dataset_metadata(
        manifest_path,
        extra={
            "preparation": {
                "remove_ratios": list(ratios),
                "full_points": int(full_points),
                "partial_points": int(partial_points),
                "structure_points": int(structure_points),
                "views_per_ratio": int(views_per_ratio),
                "sampler": sampler,
                "structure_source": structure_source,
                "seed": int(seed),
                "source_objects": len(seen_ids),
            }
        },
    )
    return manifest_path


def manifest_sha256(path: str | Path) -> str:
    """Return SHA-256 of the exact manifest bytes for experiment provenance."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def dataset_manifest_summary(path: str | Path) -> dict:
    """Summarize a preparation manifest without depending on dataset file order."""
    path = Path(path)
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"Manifest is empty: {path}")

    def counts(field: str) -> dict[str, int]:
        out: dict[str, int] = {}
        for row in rows:
            key = row.get(field, "")
            out[key] = out.get(key, 0) + 1
        return dict(sorted(out.items()))

    oracle_rows = sum(row.get("privileged_oracle", "false").lower() == "true" for row in rows)
    return {
        "manifest": str(path.resolve()),
        "manifest_sha256": manifest_sha256(path),
        "rows": len(rows),
        "by_split": counts("split"),
        "by_class": counts("class_name"),
        "by_ratio": counts("ratio_tag"),
        "structure_sources": counts("structure_source"),
        "privileged_oracle_rows": int(oracle_rows),
    }


def write_dataset_metadata(
    manifest_path: str | Path,
    output_path: str | Path | None = None,
    extra: dict | None = None,
) -> Path:
    """Write a portable summary/fingerprint next to a prepared manifest."""
    manifest_path = Path(manifest_path)
    output = Path(output_path) if output_path is not None else manifest_path.with_name("dataset_metadata.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    data = dataset_manifest_summary(manifest_path)
    if extra:
        data.update(extra)
    # Keep only the filename in the portable metadata while retaining the cryptographic fingerprint.
    data["manifest"] = manifest_path.name
    tmp = output.with_suffix(output.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, sort_keys=True)
    tmp.replace(output)
    return output
