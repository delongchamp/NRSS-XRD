"""Draw the q-resolved model residuals and matched-coordinate P3HT maps."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np


def pg_profiles(model, holdout, output):
    with model.open(newline="") as stream:
        data = list(csv.DictReader(stream))
    fig, axes = plt.subplots(2, 2, figsize=(19.2, 10.8), layout="constrained")
    colors = ["#37a6ff", "#ff6e55", "#bbdd44", "#ae97ff"]
    for index, (salt, salt_name) in enumerate((("cl", "KCl"), ("clo4", "KClO₄"))):
        ax, profile = axes[index]
        for branch, color in zip(("original", "finite_pm", "gaussian_1nm", "gaussian_4nm"), colors, strict=True):
            selected = [r for r in data if (r["ion"], r["state"], r["branch"]) == (salt, "end150", branch)]
            e = np.array([float(r["requested_eV"]) for r in selected])
            d = 100*(np.array([float(r["normalized"]) for r in selected])-1)
            ax.plot(e, d, lw=1.5, color=color, label=branch.replace("_", " "))
        ax.axhline(0, color="white", lw=.7, alpha=.55)
        ax.set(xlabel="Energy (eV)", ylabel="Change from reference energy (%)",
               title=f"{salt_name} end150 · modeled window, 0.20–0.40 Å⁻¹")
        ax.legend(frameon=False)
        with np.load(holdout/f"{salt}-sensitivity.npz") as archive:
            q, e = archive["q"], archive["eV"]
            mats = archive["q_resolved"]
            edge = 2827. if salt=="cl" else 2838.
            j = np.argmin(abs(e-edge))
            for n in range(2):
                profile.plot(q, mats[n, :, j], color=colors[n], lw=1.5, label=f"Mixture {'AB'[n]}")
        profile.axvspan(q[0], .30, alpha=.15, color="white", label="Held-out q band")
        profile.set(xlabel="q (Å⁻¹)", ylabel="Intensity / reference window sum", xlim=(.2,.4),
                    title=f"{salt_name} · q profiles at {e[j]:.1f} eV")
        profile.legend(frameon=False)
    fig.savefig(output/"pgbttt-windows-holdout.png", dpi=100)
    plt.close(fig)


def p3ht_map(source, output):
    fig, axes = plt.subplots(2, 3, figsize=(19.2, 10.8), layout="constrained", sharex=True, sharey=True)
    with np.load(source) as data:
        e = [2476., 2477.6, 2478.2]
        selected = [data[f"{i}-peak-shaped"][..., 1, 1] for i in range(3)]
        peak = np.nanmax(selected)
        error = np.array([x-data[f"{i}-peak-shaped-reference"][:, 1, 1].reshape(x.shape)
                          for i,x in enumerate(selected)])
        error_scale = np.nanmax(abs(error))
        for i in range(3):
            q = data[f"{i}-peak-corners"]
            first = axes[0,i].pcolormesh(q[..., 1], q[..., 2], selected[i], shading="flat",
                                         cmap="magma", vmin=0., vmax=peak)
            second = axes[1,i].pcolormesh(q[..., 1], q[..., 2], error[i], shading="flat", cmap="RdBu_r",
                                          norm=TwoSlopeNorm(vcenter=0., vmin=-error_scale, vmax=error_scale))
            axes[0,i].set_title(f"{e[i]:.1f} eV · shaped spin, p analyzer and p incident")
            axes[1,i].set_xlabel(r"$q_y$ (Å$^{-1}$)")
            for ax in axes[:, i]:
                ax.set_aspect("equal")
        axes[0,0].set_ylabel(r"$q_z$ (Å$^{-1}$)")
        axes[1,0].set_ylabel(r"$q_z$ (Å$^{-1}$)")
        fig.colorbar(first, ax=axes[0,:], label="Differential power (electron²)")
        fig.colorbar(second, ax=axes[1,:], label="Signed error vs shifted integration (electron²)")
    fig.savefig(output/"p3ht-texture-and-residual.png", dpi=100)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("windows", type=Path)
    p.add_argument("holdout", type=Path)
    p.add_argument("texture", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.mkdir()
    with plt.style.context("dark_background"), plt.rc_context({
        "font.size": 16, "axes.titlesize": 16, "axes.labelsize": 17, "legend.fontsize": 14,
    }):
        pg_profiles(args.windows, args.holdout, args.output)
        p3ht_map(args.texture, args.output)


if __name__ == "__main__":
    main()
