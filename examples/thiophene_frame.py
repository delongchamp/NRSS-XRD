"""Construct and optionally plot a local frame on a synthetic thiophene ring."""

import argparse
import json
from pathlib import Path

import numpy as np

from NRSS_XRD import Crystal, topology_frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("png", nargs="?", type=Path)
    args = parser.parse_args()
    angles = np.arange(5) * 2 * np.pi / 5
    positions = np.stack([np.cos(angles), np.sin(angles), np.zeros_like(angles)], axis=1)
    labels = ("S", "C1", "C2", "C3", "C4")
    roles = dict(zip(labels, labels, strict=True))
    template = {"kind": "plane", "plane": labels, "along": ("C2", "C3"), "left_of_axis": "S"}
    crystal = Crystal(positions, site_ids=labels)
    frame = topology_frame(crystal, template, roles)
    origin, endpoints = frame.arrows()
    print(json.dumps({
        "template": template, "sites": roles, "positions_A": positions.tolist(),
        "rotation": frame.rotation.tolist(), "origin_A": origin.tolist(),
        "axis_endpoints_A": endpoints.tolist(), "plane_rms_A": frame.rms_A,
    }, indent=2))
    if args.png:
        import matplotlib.pyplot as plt

        with plt.style.context("dark_background"):
            fig = plt.figure(figsize=(7.2, 6.0), layout="constrained")
            ax = fig.add_subplot(projection="3d")
            ax.set_box_aspect([1, 1, 1])
            ring = positions[[0, 1, 2, 3, 4, 0]]
            ax.plot(*ring.T, color="0.75", linewidth=1.2)
            ax.scatter(*positions.T, color="0.75")
            for coordinate, label in zip(positions, labels, strict=True):
                ax.text(*(1.15 * coordinate), label, color="white")
            for endpoint, axis, color in zip(
                endpoints, "xyz", ("xkcd:bright blue", "xkcd:frog green", "xkcd:burnt orange"), strict=True,
            ):
                ax.quiver(*origin, *(endpoint - origin), color=color, arrow_length_ratio=0.16, linewidth=2)
                ax.text(*endpoint, f"local {axis}", color=color)
            ax.set(xlim=(-1.25, 1.25), ylim=(-1.25, 1.25), zlim=(-0.5, 2),
                   xlabel="Crystal X (Å)", ylabel="Crystal Y (Å)", zlabel="Crystal Z (Å)")
            fig.savefig(args.png, dpi=150)
            plt.close(fig)


if __name__ == "__main__":
    main()
