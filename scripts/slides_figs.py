"""Simplified figures for the final presentation (slides/final.tex), from outputs/diffusability.

    uv run python scripts/slides_figs.py
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import PowerNorm

ROOT = Path("outputs/diffusability")
OUT = Path("figures")
INK, MUTED, GRID = "#173249", "#7b8a96", "#e6eaee"
RECON, GEN, BEST = "#5b7fa6", "#c2410c", "#15803d"
SMOOTH = "#6d28d9"
RATIOS = [512, 256, 128, 64, 32, 16, 8]
EXAMPLE = "PoolBoiling-Subcooled-LN2-2D/Twall_-164"

plt.rcParams.update({"font.size": 13, "axes.edgecolor": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False})


def load(key: str) -> dict:
    return json.loads((ROOT / f"{key}.json").read_text())


def temperature(ax, theta: np.ndarray) -> None:
    ax.imshow(theta, origin="lower", cmap="inferno", interpolation="nearest",
              norm=PowerNorm(gamma=0.45, vmin=0, vmax=1, clip=True))
    ax.set_xticks([])
    ax.set_yticks([])


def ucurve() -> None:
    runs = [load(f"vits_r{r}") for r in RATIOS]
    recon = [r["recon"]["vrmse_mean4"] for r in runs]
    gen = [r["diffusion"]["gen"]["phys_fd"] for r in runs]
    xs = np.arange(len(RATIOS))
    labels = [f"{r}×" for r in RATIOS]
    best = int(np.argmin(gen))

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), layout="constrained")
    for ax, ys, color, title in [
        (axes[0], recon, RECON, "Reconstruction\n(VRMSE, lower is better)"),
        (axes[1], gen, GEN, "Generation\n(PhysFD, lower is better)"),
    ]:
        ax.plot(xs, ys, "-o", color=color, lw=2.6, ms=8)
        ax.set_xticks(xs, labels)
        ax.set_title(title, color=INK, fontsize=13.5)
        ax.set_xlabel("compression  (bigger latent →)", color=MUTED)
        ax.grid(axis="y", color=GRID)
        ax.set_ylim(0, max(ys) * 1.15)
    axes[0].annotate("keeps improving", (xs[-1], recon[-1]), (xs[-3] - 0.2, recon[-1] + 0.17),
                     color=RECON, fontsize=13, arrowprops={"arrowstyle": "->", "color": RECON})
    axes[1].plot(xs[best], gen[best], "o", ms=15, mfc="none", mec=BEST, mew=2.5)
    axes[1].annotate(f"best: {RATIOS[best]}×", (xs[best], gen[best]),
                     (xs[best] - 1.6, gen[best] + 14), color=BEST, fontsize=13, weight="bold",
                     arrowprops={"arrowstyle": "->", "color": BEST})
    axes[1].annotate("worst (20k steps)", (xs[-1], gen[-1]), (xs[-1] - 3.4, gen[-1] - 3),
                     color=GEN, fontsize=13, arrowprops={"arrowstyle": "->", "color": GEN})
    fig.savefig(OUT / "slides_ucurve.png", dpi=220)
    plt.close(fig)


def genfree() -> None:
    runs = [load(f"vits_r{r}") for r in RATIOS]
    recon = [r["recon"]["vrmse_mean4"] for r in runs]
    steps = {dt: [r["complexity"]["temporal"]["step_dist"][dt] for r in runs] for dt in ("1", "8")}
    xs = np.arange(len(RATIOS))
    labels = [f"{r}×" for r in RATIOS]

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), layout="constrained")
    axes[0].plot(xs, recon, "-o", color=RECON, lw=2.6, ms=8)
    axes[0].set_title("Reconstruction\n(VRMSE, lower is better)", color=INK, fontsize=13.5)
    axes[0].set_ylim(0, max(recon) * 1.15)
    for dt, style in (("1", "-o"), ("8", "--s")):
        axes[1].plot(xs, steps[dt], style, color=SMOOTH, lw=2.6, ms=8, label=f"Δt = {dt}")
    axes[1].set_title("Step distance between frames\n(1 = two random frames, lower is smoother)",
                      color=INK, fontsize=13.5)
    axes[1].set_ylim(0, 0.8)
    axes[1].legend(frameon=False, loc="upper center", ncol=2)
    for ax in axes:
        ax.set_xticks(xs, labels)
        ax.set_xlabel("compression  (bigger latent →)", color=MUTED)
        ax.grid(axis="y", color=GRID)
    axes[1].annotate("as rough as 512×", (xs[-1], steps["1"][-1]), (xs[-3] - 0.4, 0.33),
                     color=SMOOTH, fontsize=13, arrowprops={"arrowstyle": "->", "color": SMOOTH})
    fig.savefig(OUT / "slides_genfree.png", dpi=220)
    plt.close(fig)


def sweep() -> None:
    files = {r: np.load(ROOT / f"samples_vits_r{r}.npz") for r in RATIOS}
    i = files[8]["run"].tolist().index(EXAMPLE)
    runs = {r: load(f"vits_r{r}") for r in RATIOS}
    fig, axes = plt.subplots(2, len(RATIOS) + 1, figsize=(12.5, 4.1), layout="constrained")
    temperature(axes[0, 0], files[8]["real"][i, 1])
    axes[0, 0].set_title("Real", color=INK, fontsize=17, weight="bold")
    axes[1, 0].axis("off")
    axes[1, 0].text(0.5, 0.5, "new samples,\nsame\nconditions", ha="center", va="center",
                    color=MUTED, fontsize=14, transform=axes[1, 0].transAxes)
    for k, r in enumerate(RATIOS, start=1):
        color = BEST if r == 32 else GEN if r == 8 else INK
        temperature(axes[0, k], files[r]["rec"][i, 1])
        temperature(axes[1, k], files[r]["gen"][i, 1])
        axes[0, k].set_title(f"{r}×", color=color, fontsize=17, weight="bold")
        axes[0, k].set_xlabel(f"{runs[r]['recon']['vrmse_mean4']:.2f}", color=MUTED, fontsize=15)
        axes[1, k].set_xlabel(f"{runs[r]['diffusion']['gen']['phys_fd']:.1f}", color=color,
                              fontsize=15)
    axes[0, 1].set_ylabel("Recon.", color=INK, fontsize=15)
    axes[1, 1].set_ylabel("Generated", color=INK, fontsize=15)
    for f in files.values():
        f.close()
    fig.savefig(OUT / "slides_sweep.png", dpi=220)
    plt.close(fig)


def samples() -> None:
    with np.load(ROOT / "samples_vits_r8.npz") as f8, np.load(ROOT / "samples_vits_r32.npz") as f32:
        i = f8["run"].tolist().index(EXAMPLE)
        assert f32["run"].tolist()[i] == EXAMPLE
        panels = [(f8["real"][i, 1], "Real simulation", INK),
                  (f8["rec"][i, 1], "Reconstructed at 8×", INK),
                  (f8["gen"][i, 1], "Generated at 8×", GEN),
                  (f32["gen"][i, 1], "Generated at 32×", BEST)]
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.2), layout="constrained")
    for ax, (theta, title, color) in zip(axes, panels, strict=True):
        temperature(ax, theta)
        ax.set_title(title, color=color, fontsize=14, weight="bold")
    fig.savefig(OUT / "slides_samples.png", dpi=220)
    plt.close(fig)


def hints() -> None:
    ratios = [64, 32, 16]
    xs = np.arange(len(ratios))
    width = 0.38
    fig, ax = plt.subplots(figsize=(6.4, 3.6), layout="constrained")
    for offset, (prefix, label, color) in enumerate([("vits", "frames only", "#9aa6af"),
                                                      ("phys", "frames + parameter hints", BEST)]):
        ys = [load(f"{prefix}_r{r}")["diffusion"]["gen"]["phys_fd"] for r in ratios]
        bars = ax.bar(xs + (offset - 0.5) * width, ys, width * 0.95, color=color, label=label)
        ax.bar_label(bars, fmt="%.1f", padding=2, color=INK, fontsize=12)
    ax.set_xticks(xs, [f"{r}×" for r in ratios])
    ax.set_xlabel("compression", color=MUTED)
    ax.set_ylabel("PhysFD of generated frames\n(lower is better)")
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left")
    fig.savefig(OUT / "slides_hints.png", dpi=220)
    plt.close(fig)


def data() -> None:
    with np.load(ROOT / "samples_vits_r8.npz") as f:
        frame = f["real"][f["run"].tolist().index(EXAMPLE)]
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.4), layout="constrained")
    vmax = np.abs(frame[2:]).max()
    styles = [("Interface distance", "Blues_r", None), ("Temperature", "inferno", None),
              ("Velocity u", "coolwarm", vmax), ("Velocity v", "coolwarm", vmax)]
    for ax, field, (title, cmap, lim) in zip(axes, frame, styles, strict=True):
        if title == "Temperature":
            temperature(ax, field)
        else:
            ax.imshow(field, origin="lower", cmap=cmap, interpolation="nearest",
                      vmin=-lim if lim else None, vmax=lim)
            ax.set_xticks([])
            ax.set_yticks([])
        ax.set_title(title, color=INK, fontsize=14)
    fig.savefig(OUT / "slides_data.png", dpi=220)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    ucurve()
    genfree()
    sweep()
    samples()
    hints()
    data()


if __name__ == "__main__":
    main()
