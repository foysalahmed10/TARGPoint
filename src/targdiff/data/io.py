from __future__ import annotations

from pathlib import Path
import hashlib
import numpy as np

VALID_SUFFIXES = {".txt", ".xyz", ".pts", ".npy"}


def stable_int(text: str, bits: int = 32) -> int:
    """Return a process-independent integer hash suitable for RNG seeding."""
    if bits <= 0 or bits > 64:
        raise ValueError("bits must be in [1, 64]")
    n_hex = (bits + 3) // 4
    value = int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:n_hex], 16)
    return value & ((1 << bits) - 1)


def load_point_cloud(path: str | Path) -> np.ndarray:
    """Load xyz coordinates from txt/xyz/pts/npy into an (N, 3) float32 array."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in VALID_SUFFIXES:
        raise ValueError(f"Unsupported point-cloud format '{suffix}': {path}")
    if suffix == ".npy":
        pc = np.load(path, allow_pickle=False)
    else:
        pc = np.loadtxt(path, ndmin=2)

    pc = np.asarray(pc, dtype=np.float32)
    if pc.ndim == 1:
        # One textual row may contain >3 columns. It is one point, not multiple xyz rows.
        pc = pc.reshape(1, -1)
    if pc.ndim != 2 or pc.shape[1] < 3:
        raise ValueError(f"Point cloud must have shape (N, >=3), got {pc.shape}: {path}")
    if pc.shape[0] == 0:
        raise ValueError(f"Point cloud is empty: {path}")
    xyz = np.ascontiguousarray(pc[:, :3], dtype=np.float32)
    if not np.isfinite(xyz).all():
        raise ValueError(f"Point cloud contains NaN/Inf values: {path}")
    return xyz


def save_point_cloud(path: str | Path, pc: np.ndarray) -> None:
    """Save XYZ coordinates as text or a NumPy array."""
    path = Path(path)
    xyz = np.asarray(pc, dtype=np.float32)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or xyz.shape[0] == 0:
        raise ValueError(f"Expected non-empty (N,3) point cloud, got {xyz.shape}")
    if not np.isfinite(xyz).all():
        raise ValueError("Refusing to save point cloud containing NaN/Inf values")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".npy":
        np.save(path, xyz, allow_pickle=False)
    elif path.suffix.lower() in VALID_SUFFIXES:
        np.savetxt(path, xyz, fmt="%.6f")
    else:
        raise ValueError(f"Unsupported point-cloud format: {path.suffix}")


def normalize_point_cloud(pc: np.ndarray) -> np.ndarray:
    """Center at the centroid and scale to the unit sphere."""
    xyz = np.asarray(pc, dtype=np.float32)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or xyz.shape[0] == 0:
        raise ValueError(f"Expected non-empty (N,3) point cloud, got {xyz.shape}")
    centered = xyz - xyz.mean(axis=0, keepdims=True)
    scale = np.linalg.norm(centered, axis=1).max()
    if not np.isfinite(scale):
        raise ValueError("Point cloud normalization encountered a non-finite scale")
    if scale < 1e-12:
        return centered.astype(np.float32)
    return (centered / scale).astype(np.float32)
