from __future__ import annotations

import numpy as np


def farthest_point_sample(points: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """Naive deterministic-given-RNG FPS with replacement only when N < k."""
    points = np.asarray(points, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"Expected (N,3), got {points.shape}")
    n = points.shape[0]
    if n == 0:
        raise ValueError("Cannot sample an empty point cloud")
    if k <= 0:
        raise ValueError("k must be positive")
    if n < k:
        idx = rng.choice(n, size=k, replace=True)
        return points[idx].astype(np.float32)
    if n == k:
        return points.copy().astype(np.float32)

    centroids = np.empty(k, dtype=np.int64)
    distances = np.full(n, np.inf, dtype=np.float64)
    farthest = int(rng.integers(0, n))
    for i in range(k):
        centroids[i] = farthest
        centroid = points[farthest]
        dist = np.sum((points - centroid) ** 2, axis=1)
        distances = np.minimum(distances, dist)
        farthest = int(np.argmax(distances))
    return points[centroids].astype(np.float32)


def resample_points(
    points: np.ndarray,
    k: int,
    rng: np.random.Generator,
    method: str = "fps",
) -> np.ndarray:
    """Convert a cloud to exactly k points without zero padding."""
    points = np.asarray(points, dtype=np.float32)
    if method == "fps":
        return farthest_point_sample(points, k, rng)
    if method == "random":
        n = points.shape[0]
        if n == 0:
            raise ValueError("Cannot sample an empty point cloud")
        idx = rng.choice(n, size=k, replace=n < k)
        return points[idx].astype(np.float32)
    raise ValueError(f"Unknown sampling method: {method}")


def random_unit_vector(rng: np.random.Generator) -> np.ndarray:
    v = rng.normal(size=3).astype(np.float32)
    norm = float(np.linalg.norm(v))
    if norm < 1e-12:
        return np.array([1.0, 0.0, 0.0], dtype=np.float32)
    return (v / norm).astype(np.float32)


def directional_crop_exact(
    pc: np.ndarray,
    remove_ratio: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Keep K=round((1-r)N) points with largest dot product along a random direction."""
    pc = np.asarray(pc, dtype=np.float32)
    if pc.ndim != 2 or pc.shape[1] != 3 or pc.shape[0] == 0:
        raise ValueError(f"Expected non-empty (N,3), got {pc.shape}")
    if not (0.0 < remove_ratio < 1.0):
        raise ValueError("remove_ratio must be strictly between 0 and 1")
    direction = random_unit_vector(rng)
    scores = pc @ direction
    keep_n = int(round((1.0 - remove_ratio) * pc.shape[0]))
    keep_n = max(1, min(pc.shape[0], keep_n))
    # argpartition avoids sorting all N points; sort chosen indices by score for stable output order.
    split = pc.shape[0] - keep_n
    if split == 0:
        keep_idx = np.arange(pc.shape[0])
    else:
        keep_idx = np.argpartition(scores, split)[split:]
    keep_idx = keep_idx[np.argsort(scores[keep_idx], kind="stable")]
    return pc[keep_idx].astype(np.float32), direction, keep_idx.astype(np.int64)
