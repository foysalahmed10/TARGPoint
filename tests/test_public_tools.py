import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

from targdiff.data.io import load_point_cloud, save_point_cloud
from targdiff.data.prepare import collect_source_items, deterministic_split, prepare_controlled_dataset
from targdiff.data.sampling import directional_crop_exact
from targdiff.metrics import per_sample_chamfer_l1, per_sample_chamfer_l2, per_sample_precision_recall_fscore
from targdiff.validation import validate_manifest_main_method, validate_prepared_dataset

ROOT = Path(__file__).resolve().parents[1]


def run(script, *args, success=True):
    result = subprocess.run([sys.executable, str(ROOT / "scripts" / script), *map(str, args)],
                            cwd=ROOT, capture_output=True, text=True)
    if success:
        assert result.returncode == 0, result.stderr + result.stdout
    else:
        assert result.returncode != 0
    return result


@pytest.fixture
def source_roots(tmp_path):
    rng = np.random.default_rng(7)
    roots = [tmp_path / "Airplane", tmp_path / "Chair"]
    for root in roots:
        for index in range(10):
            save_point_cloud(root / f"{index}.xyz", rng.normal(size=(128, 3)))
    return roots


def test_pipeline_cli(source_roots, tmp_path):
    split = tmp_path / "split.csv"
    output = tmp_path / "prepared"
    run("make_split_manifest.py", "--input-roots", *source_roots, "--output", split)
    run("prepare_dataset.py", "--split-manifest", split, "--output-root", output,
        "--full-points", 64, "--partial-points", 64, "--structure-points", 16)
    manifest = output / "manifest.csv"
    with manifest.open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 60
    assert {r["ratio_tag"] for r in rows} == {"remove_25", "remove_50", "remove_75"}
    assert all(int(r["visible_points_after_crop"]) == round(128 * (1 - float(r["remove_ratio"]))) for r in rows)
    assert validate_manifest_main_method(manifest)["valid_main_method_manifest"]
    for ratio in (25, 50, 75):
        for partition, expected in (("train", 16), ("val", 2), ("test", 2)):
            result = run("validate_dataset.py", "--data-root", output / f"remove_{ratio}" / partition,
                         "--num-partial", 64, "--num-full", 64, "--num-structure", 16,
                         "--manifest", manifest, "--require-main-method", "--require-structure-subset")
            report = json.loads(result.stdout)
            assert report["samples"] == expected
            assert report["structure_subset_failures"] == 0
    summary = json.loads(run("dataset_report.py", "--manifest", manifest, "--require-main-method").stdout)
    assert summary["rows"] == 60
    assert (output / "dataset_metadata.json").is_file()
    row = rows[0]
    pred, target = row["partial_path"], row["full_path"]
    report = json.loads(run("score_pointclouds.py", "--prediction", target, "--target", target).stdout)
    assert report["cd_l2"] < 1e-6
    assert report["fscore"] == 1.0
    image = tmp_path / "comparison.png"
    run("visualize_pointclouds.py", "--inputs", pred, target, "--labels", "Partial", "Target", "--output", image)
    assert image.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    run("prepare_dataset.py", "--split-manifest", split, "--output-root", output, success=False)


def test_preparation_is_deterministic_and_target_condition_is_rejected(source_roots, tmp_path):
    assignments = deterministic_split(collect_source_items(source_roots), .8, .1, .1)
    options = dict(remove_ratios=[.75], full_points=64, partial_points=64, structure_points=16)
    a = prepare_controlled_dataset(assignments, tmp_path / "a", **options)
    b = prepare_controlled_dataset(assignments, tmp_path / "b", **options)
    with a.open() as f, b.open() as g:
        rows_a, rows_b = list(csv.DictReader(f)), list(csv.DictReader(g))
    for first, second in zip(rows_a, rows_b):
        for field in ("partial_path", "structure_path", "full_path"):
            assert Path(first[field]).read_bytes() == Path(second[field]).read_bytes()
    with pytest.raises(ValueError, match="partial observation"):
        prepare_controlled_dataset(assignments, tmp_path / "bad", structure_source="full", **options)


def test_subset_and_pairing_validation(tmp_path):
    base = tmp_path / "Chair"
    partial = np.array([[0, 0, 0], [1, 0, 0]])
    save_point_cloud(base / "partial/a.txt", partial)
    save_point_cloud(base / "full/a.txt", partial)
    save_point_cloud(base / "structure/a.txt", np.array([[2, 0, 0]]))
    report = validate_prepared_dataset(tmp_path, 2, 1, 2, require_structure_subset=True)
    assert not report["valid"]
    (base / "full/a.txt").unlink()
    with pytest.raises(ValueError, match="unmatched"):
        validate_prepared_dataset(tmp_path, 2, 1, 2)


def test_manifest_rejects_leakage_and_empty_rows(tmp_path):
    path = tmp_path / "manifest.csv"
    header = "class_name,relative_path,source_path,split,structure_source,privileged_oracle\n"
    path.write_text(header)
    assert not validate_manifest_main_method(path)["valid_main_method_manifest"]
    path.write_text(header + "A,a.xyz,a.xyz,train,partial,false\nA,a.xyz,a.xyz,test,partial,false\n")
    assert not validate_manifest_main_method(path)["valid_main_method_manifest"]
    path.write_text(header + "A,a.xyz,a.xyz,train,full,true\n")
    assert not validate_manifest_main_method(path)["valid_main_method_manifest"]


def test_metric_definitions():
    a = torch.tensor([[[0., 0., 0.]]])
    b = torch.tensor([[[2., 0., 0.]]])
    assert per_sample_chamfer_l1(a, b).item() == 4
    assert per_sample_chamfer_l2(a, b).item() == 8
    assert all(v.item() == 0 for v in per_sample_precision_recall_fscore(a, b, .02))
    assert all(v.item() == 1 for v in per_sample_precision_recall_fscore(a, a, .02))
    with pytest.raises(ValueError):
        per_sample_precision_recall_fscore(a, b, 0)


def test_io_roundtrip_and_invalid_input(tmp_path):
    points = np.array([[1., 2., 3.], [4., 5., 6.]], dtype=np.float32)
    for suffix in ("txt", "xyz", "pts", "npy"):
        path = tmp_path / f"cloud.{suffix}"
        save_point_cloud(path, points)
        np.testing.assert_array_equal(load_point_cloud(path), points)
    path = tmp_path / "bad.txt"
    path.write_text("1\n2\n3\n")
    with pytest.raises(ValueError):
        load_point_cloud(path)


def test_crop_is_spatial():
    points = np.random.default_rng(1).normal(size=(100, 3)).astype(np.float32)
    visible, direction, indices = directional_crop_exact(points, .75, np.random.default_rng(2))
    assert len(visible) == 25
    removed = np.delete(points, indices, axis=0)
    assert (visible @ direction).min() >= (removed @ direction).max()
