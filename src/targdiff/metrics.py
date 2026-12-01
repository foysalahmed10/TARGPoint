from __future__ import annotations

import torch

def _nearest_distances(x: torch.Tensor, y: torch.Tensor, chunk_size: int = 512) -> torch.Tensor:
    """For each x point, return Euclidean distance to nearest y point with chunked queries."""
    if x.ndim != 3 or y.ndim != 3 or x.shape[0] != y.shape[0] or x.shape[-1] != 3 or y.shape[-1] != 3:
        raise ValueError("x and y must be batched xyz tensors with the same batch size")
    if x.shape[1] == 0 or y.shape[1] == 0:
        raise ValueError("Point clouds must not be empty")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    mins = []
    for start in range(0, x.shape[1], chunk_size):
        d = torch.cdist(x[:, start : start + chunk_size], y, p=2)
        mins.append(d.min(dim=2).values)
    return torch.cat(mins, dim=1)


def chamfer_l2(x: torch.Tensor, y: torch.Tensor, chunk_size: int = 512) -> torch.Tensor:
    """Symmetric Chamfer using squared Euclidean nearest-neighbor distances."""
    dx = _nearest_distances(x.float(), y.float(), chunk_size)
    dy = _nearest_distances(y.float(), x.float(), chunk_size)
    return dx.square().mean() + dy.square().mean()




def per_sample_chamfer_l1(x: torch.Tensor, y: torch.Tensor, chunk_size: int = 512) -> torch.Tensor:
    """Per-sample symmetric Chamfer using unsquared Euclidean distances."""
    dx = _nearest_distances(x.float(), y.float(), chunk_size)
    dy = _nearest_distances(y.float(), x.float(), chunk_size)
    return dx.mean(dim=1) + dy.mean(dim=1)


def per_sample_chamfer_l2(x: torch.Tensor, y: torch.Tensor, chunk_size: int = 512) -> torch.Tensor:
    dx = _nearest_distances(x.float(), y.float(), chunk_size)
    dy = _nearest_distances(y.float(), x.float(), chunk_size)
    return dx.square().mean(dim=1) + dy.square().mean(dim=1)


def precision_recall_fscore(
    pred: torch.Tensor,
    target: torch.Tensor,
    threshold: float = 0.01,
    chunk_size: int = 512,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if threshold <= 0:
        raise ValueError("threshold must be positive")
    pred_to_gt = _nearest_distances(pred.float(), target.float(), chunk_size)
    gt_to_pred = _nearest_distances(target.float(), pred.float(), chunk_size)
    precision = (pred_to_gt <= threshold).float().mean()
    recall = (gt_to_pred <= threshold).float().mean()
    fscore = 2.0 * precision * recall / (precision + recall).clamp_min(1e-12)
    return precision, recall, fscore


def per_sample_precision_recall_fscore(
    pred: torch.Tensor,
    target: torch.Tensor,
    threshold: float = 0.01,
    chunk_size: int = 512,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if threshold <= 0:
        raise ValueError("threshold must be positive")
    pred_to_gt = _nearest_distances(pred.float(), target.float(), chunk_size)
    gt_to_pred = _nearest_distances(target.float(), pred.float(), chunk_size)
    precision = (pred_to_gt <= threshold).float().mean(dim=1)
    recall = (gt_to_pred <= threshold).float().mean(dim=1)
    fscore = 2.0 * precision * recall / (precision + recall).clamp_min(1e-12)
    return precision, recall, fscore
