"""Draw the two evaluation paths from the 8× ViT-S results and saved sample archive."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import PowerNorm
from matplotlib.patches import FancyBboxPatch


def main() -> None:
    root = Path("outputs/diffusability")
    metrics = json.loads((root / "vits_r8.json").read_text())["diffusion"]
    fig, ax = plt.subplots(figsize=(9.0, 2.3))
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    ax.set(xlim=(0, 9), ylim=(0, 2.3))
    ax.axis("off")
    ink, muted = "#173249", "#506171"

    def block(x, y, width, height, label):
        ax.add_patch(FancyBboxPatch(
            (x, y), width, height, boxstyle="round,pad=0.025,rounding_size=0.06",
            facecolor="#eef4f6", edgecolor="#a1b7c1", linewidth=1,
        ))
        ax.text(x + width / 2, y + height / 2, label, ha="center", va="center",
                size=10.5, color=ink)

    def arrow(left, right, y):
        ax.annotate("", (right, y), (left, y),
                    arrowprops={"arrowstyle": "-|>", "lw": 1.2, "color": muted,
                                "shrinkA": 0, "shrinkB": 0})

    def temperature(x, y, theta):
        inset = ax.inset_axes([x, y - 0.36, 0.72, 0.72], transform=ax.transData)
        inset.imshow(theta, origin="lower", cmap="inferno", interpolation="nearest",
                     norm=PowerNorm(gamma=0.45, vmin=0, vmax=1, clip=True))
        inset.axis("off")

    for x, label in [(0.06, "Input"), (6.50, "Output"), (7.84, "Ensemble PhysFD ↓")]:
        ax.text(x, 2.10, label, size=10.4, weight="bold", color=ink)

    observed, sampled = 1.57, 0.53
    with np.load(root / "samples_vits_r8.npz") as frames:
        index = frames["run"].tolist().index("PoolBoiling-Subcooled-LN2-2D/Twall_-164")
        temperature(0.06, observed, frames["real"][index, 1])
        temperature(6.50, observed, frames["rec"][index, 1])
        temperature(6.50, sampled, frames["gen"][index, 1])
    ax.text(0.91, observed, "Observed\nframe", va="center", size=10.5, color=ink)
    ax.text(0.06, sampled, "Noise, boiling regime,\nand wall temperature",
            va="center", size=10, color=ink)
    block(2.44, observed - 0.22, 1.10, 0.44, "Encoder")
    block(2.44, sampled - 0.22, 1.10, 0.44, "Flow model")
    block(4.90, sampled - 0.25, 1.15, observed - sampled + 0.50, "Shared\nfrozen\ndecoder")
    for y, code, output, source in [(observed, "Frame code", "Reconstruction", "rec"),
                                    (sampled, "Sampled code", "New frame", "gen")]:
        arrow(2.02, 2.39, y)
        arrow(3.61, 4.83, y)
        ax.text(4.22, y + 0.12, code, ha="center", size=9.1, color=muted)
        arrow(6.12, 6.43, y)
        ax.text(6.86, y - 0.40, output, va="top", ha="center", size=9, color=ink)
        ax.text(8.31, y, f"{metrics[source]['phys_fd']:.2f}", ha="center", va="center",
                size=15, weight="bold", color=ink)
    path = Path("figures/pipeline.png")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=250, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


if __name__ == "__main__":
    main()
