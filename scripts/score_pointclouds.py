#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import _paths
from targdiff.data.io import load_point_cloud
from targdiff.metrics import (
    per_sample_chamfer_l1, per_sample_chamfer_l2,
    per_sample_precision_recall_fscore,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare two point clouds in the same coordinate system.")
    parser.add_argument("--prediction", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--f-threshold", type=float, default=0.02)
    parser.add_argument("--cd-scale", type=float, default=10000)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output")
    args = parser.parse_args()
    if args.f_threshold <= 0 or args.cd_scale <= 0:
        parser.error("Threshold and scale must be positive")
    pred = torch.from_numpy(load_point_cloud(args.prediction)).unsqueeze(0).to(args.device)
    target = torch.from_numpy(load_point_cloud(args.target)).unsqueeze(0).to(args.device)
    with torch.no_grad():
        cd_l1 = per_sample_chamfer_l1(pred, target).item()
        cd_l2 = per_sample_chamfer_l2(pred, target).item()
        precision, recall, fscore = per_sample_precision_recall_fscore(pred, target, args.f_threshold)
    result = {
        "cd_l1": cd_l1, "cd_l2": cd_l2, "cd_l2_scaled": cd_l2 * args.cd_scale,
        "cd_scale": args.cd_scale, "precision": precision.item(), "recall": recall.item(),
        "fscore": fscore.item(), "f_threshold": args.f_threshold,
        "prediction_points": pred.shape[1], "target_points": target.shape[1],
    }
    text = json.dumps(result, indent=2, allow_nan=False)
    print(text)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
