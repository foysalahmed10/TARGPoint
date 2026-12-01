#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import _paths
from targdiff.data.io import load_point_cloud


def main() -> None:
    parser = argparse.ArgumentParser(description="Render XYZ point clouds with a shared camera and scale.")
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--labels", nargs="+")
    parser.add_argument("--output", required=True)
    parser.add_argument("--elevation", type=float, default=25)
    parser.add_argument("--azimuth", type=float, default=-60)
    parser.add_argument("--point-size", type=float, default=3)
    args = parser.parse_args()
    if args.labels and len(args.labels) != len(args.inputs):
        parser.error("Provide one label per input")
    if args.point_size <= 0:
        parser.error("Point size must be positive")
    clouds = [load_point_cloud(path) for path in args.inputs]
    combined = np.concatenate(clouds, axis=0)
    low, high = combined.min(axis=0), combined.max(axis=0)
    center = (low + high) / 2
    radius = max(float((high - low).max()) / 2 * 1.08, 1e-6)
    fig = plt.figure(figsize=(4 * len(clouds), 4), facecolor="white")
    colors = ["#296f91", "#8856a7", "#26836c"]
    for index, cloud in enumerate(clouds):
        ax = fig.add_subplot(1, len(clouds), index + 1, projection="3d")
        ax.scatter(*cloud.T, s=args.point_size, c=colors[index % len(colors)], depthshade=True, linewidths=0)
        ax.set_xlim(center[0] - radius, center[0] + radius)
        ax.set_ylim(center[1] - radius, center[1] + radius)
        ax.set_zlim(center[2] - radius, center[2] + radius)
        ax.set_box_aspect((1, 1, 1))
        ax.view_init(elev=args.elevation, azim=args.azimuth)
        ax.set_axis_off()
        ax.set_title(args.labels[index] if args.labels else Path(args.inputs[index]).stem, fontsize=12)
    fig.tight_layout(pad=0.5)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
