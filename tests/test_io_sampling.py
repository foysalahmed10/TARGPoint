from pathlib import Path
import numpy as np

from targdiff.data.io import load_point_cloud, normalize_point_cloud
from targdiff.data.sampling import farthest_point_sample, directional_crop_exact


def test_load_one_row_with_extra_columns_keeps_single_xyz_point(tmp_path: Path):
    path = tmp_path / "one.txt"
    path.write_text("1 2 3 9 10 11\n")
    pc = load_point_cloud(path)
    assert pc.shape == (1, 3)
    np.testing.assert_allclose(pc[0], [1, 2, 3])


def test_normalize_point_cloud_centers_and_scales_to_unit_sphere():
    pc = np.array([[1, 0, 0], [3, 0, 0]], dtype=np.float32)
    out = normalize_point_cloud(pc)
    np.testing.assert_allclose(out.mean(axis=0), np.zeros(3), atol=1e-7)
    assert np.isclose(np.linalg.norm(out, axis=1).max(), 1.0)


def test_fps_is_deterministic_for_same_seed():
    pc = np.arange(90, dtype=np.float32).reshape(30, 3)
    a = farthest_point_sample(pc, 8, np.random.default_rng(7))
    b = farthest_point_sample(pc, 8, np.random.default_rng(7))
    np.testing.assert_array_equal(a, b)
    assert a.shape == (8, 3)


def test_directional_crop_keeps_exact_requested_count():
    pc = np.random.default_rng(0).normal(size=(101, 3)).astype(np.float32)
    visible, direction, _ = directional_crop_exact(pc, 0.25, np.random.default_rng(3))
    assert visible.shape == (76, 3)  # round(0.75 * 101)
    assert np.isclose(np.linalg.norm(direction), 1.0, atol=1e-6)
