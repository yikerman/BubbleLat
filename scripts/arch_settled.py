"""Settled Stage-2 64x ViT-S (16, 8, 8) autoencoder schematic for paper/main.tex.

Writes figures/arch_settled.png matching the visual grammar of pipeline.py / scatter.py.

    uv run python scripts/arch_settled.py
"""

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from scatter import BASE, CNN, INK, MUTED, NOTE, SURFACE, VIT

PURPLE = "#6d28d9"


def card(ax, x: float, y: float, w: float, h: float, title: str, body: str,
         accent: str, fill: str = "#ffffff", lw: float = 1.8) -> None:
    rect = mpatches.FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.03",
        facecolor=fill, edgecolor=accent, linewidth=lw, zorder=2,
    )
    ax.add_patch(rect)
    bar_h = 0.21
    bar = mpatches.FancyBboxPatch(
        (x, y + h - bar_h), w, bar_h, boxstyle="round,pad=0.012,rounding_size=0.03",
        facecolor=accent, edgecolor=accent, linewidth=0.5, zorder=3,
    )
    ax.add_patch(bar)
    ax.add_patch(mpatches.Rectangle((x - 0.012, y + h - bar_h - 0.012), w + 0.024, 0.075,
                                    facecolor=accent, edgecolor="none", zorder=3))
    ax.text(x + w / 2, y + h - bar_h / 2, title, ha="center", va="center",
            fontsize=8.8, fontweight="bold", color="#ffffff", zorder=4)
    ax.text(x + w / 2, y + (h - bar_h - 0.015) / 2, body, ha="center", va="center",
            fontsize=7.9, color=INK, linespacing=1.35, zorder=4)


def arrow(ax, x0: float, x1: float, y: float, label: str = "") -> None:
    ax.annotate("", xy=(x1, y), xytext=(x0, y), zorder=5,
                arrowprops={"arrowstyle": "-|>,head_length=0.5,head_width=0.28",
                            "color": MUTED, "lw": 1.6})
    if label:
        ax.text((x0 + x1) / 2, y + 0.06, label, ha="center", va="bottom",
                fontsize=7.2, color=NOTE, fontweight="bold")


def main() -> None:
    plt.rcParams.update({"font.size": 9, "text.color": INK})
    fig, ax = plt.subplots(figsize=(11.8, 2.55), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.02, 1.03)
    ax.axis("off")

    y, h = 0.22, 0.72
    ym = y + h / 2

    # 5 clean stages across [0.01 .. 0.99]
    card(ax, 0.010, y, 0.165, h,
         "Input & Transform",
         "4 × 128 × 128 (fp32)\ndfun, θ, u, v\nφ(dfun) = tanh(d / 0.5)\ntrain-split z-score",
         accent=BASE, fill="#f5f9ff")

    arrow(ax, 0.190, 0.222, ym)

    card(ax, 0.232, y, 0.175, h,
         "ViT-S Encoder",
         "p = 16 patch embed\n64 tokens + 2D sin-cos\n6× pre-norm MHSA\nd = 384, h = 6, linear → z",
         accent=VIT, fill="#fff7f3")

    arrow(ax, 0.422, 0.454, ym)

    card(ax, 0.464, y, 0.145, h,
         "64× Latent z",
         "(16, 8, 8)\n64 tokens × 16 ch.\n1,024 scalars\n(Stage 3 target)",
         accent=PURPLE, fill="#f6f1ff", lw=2.3)

    arrow(ax, 0.624, 0.656, ym)

    card(ax, 0.666, y, 0.160, h,
         "ViT-S Decoder",
         "linear lift + 2D pos.\n6× pre-norm MHSA\nd = 384, h = 6\nlinear unpatchify",
         accent=VIT, fill="#fff7f3")

    arrow(ax, 0.841, 0.873, ym)

    card(ax, 0.883, y, 0.108, h,
         "Objective",
         "VRMSECombo\nw = [1, 2, 1, 1]\n+ Grad + L1\n(or GradMSE)",
         accent=CNN, fill="#f3fbf8")

    # Compact bottom spec strip (replaces dense architecture/config tables in main text)
    ax.text(
        0.50, 0.075,
        "Settled Stage 2 baseline:  22.1M params  ·  2.90 GFLOP/frame (fp32)  ·  "
        "50 ep AdamW (cosine lr 5e−4, bs 32)  ·  "
        "Test: temp. VRMSE 0.184, vapor IoU 0.909 (GradMSE: u/v 0.189/0.173)",
        ha="center", va="center", fontsize=8.0, color=NOTE,
        bbox={"boxstyle": "round,pad=0.32", "facecolor": "#ffffff",
              "edgecolor": "#d8d6cc", "linewidth": 0.9},
    )

    fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)
    fig.savefig("figures/arch_settled.png", dpi=220)
    print("wrote figures/arch_settled.png")


if __name__ == "__main__":
    main()
