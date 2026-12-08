"""Stage-2 reconstruction-focused ablation figure at 64x compression, loaded from wandb.

  (a) Latent aspect-ratio U-curve at fixed 1,024 scalars on tanh(dfun/0.5):
      mean (T, u, v) VRMSE across (1,32,32) -> (4,16,16) -> (16,8,8) -> (64,4,4), annotated
      with forward GFLOPs, proving (16,8,8) unlocks ViT-S while raw scaling at p8 stalls.
  (b) Cumulative Stage-2 progression across 3 transform-invariant error metrics (all lower-is-better):
      temperature VRMSE, mean velocity (u, v) VRMSE, and vapor-mask error (1 - IoU).

Writes figures/ablation.png.

    uv run python scripts/ablation.py
"""

import matplotlib.pyplot as plt
import numpy as np
from scatter import BASE, CNN, GRID, INK, MUTED, NOTE, SURFACE, VIT

from bubblelat.runs import latest_runs

TUV = ["temperature", "velx", "vely"]


def fetch_models() -> dict[str, dict]:
    all_runs = latest_runs("test/vrmse/dfun", "probe/vapor_frac")
    out: dict[str, dict] = {}
    for (group, name), runs in all_runs.items():
        if name.split("-")[0] == "convae" and group != "conv_ae_random" \
                and round(runs[0].config["model/compression"]) == 64:
            key = "convae"
        elif group == "vit_vae" and name.startswith("vitae-"):
            key = "vitae_raw"
        elif group in {"vit_ablation", "vit_recon", "vit_p16", "vit_highfreq"}:
            key = f"{group}/{runs[0].id.split('-')[-2]}"
        else:
            continue
        t = float(np.mean([r.summary.get("test/vrmse/temperature", np.nan) for r in runs]))
        u = float(np.mean([r.summary.get("test/vrmse/velx", np.nan) for r in runs]))
        v = float(np.mean([r.summary.get("test/vrmse/vely", np.nan) for r in runs]))
        viou = float(np.mean([r.summary.get("test/vapor/iou", np.nan) for r in runs]))
        out[key] = {"temp": t, "uv": 0.5 * (u + v), "tuv": (t + u + v) / 3.0,
                    "viou": viou, "verr": 1.0 - viou}
    return out


def style(ax) -> None:
    ax.set_facecolor(SURFACE)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def plot_panel_a(ax, m: dict[str, dict]) -> None:
    style(ax)
    xs = np.arange(4)
    labels_x = ["(1, 32, 32)\np=4 · 1024 tok.", "(4, 16, 16)\np=8 · 256 tok.",
                "(16, 8, 8)\np=16 · 64 tok.", "(64, 4, 4)\np=32 · 16 tok."]

    # Stage 1 reference lines
    ax.axhline(m["convae"]["tuv"], color=CNN, ls="--", lw=1.3, alpha=0.85,
               label=f"ConvAE raw ({m['convae']['tuv']:.3f})")
    ax.axhline(m["vitae_raw"]["tuv"], color=VIT, ls=":", lw=1.3, alpha=0.85,
               label=f"ViT-Tiny raw ({m['vitae_raw']['tuv']:.3f})")

    # ViT-Tiny shape curve: p4, p8, p16
    tiny_x = [0, 1, 2]
    tiny_keys = ["vit_recon/p4_c1", "vit_ablation/tanh0.5", "vit_p16/tiny_p16"]
    tiny_y = [m[k]["tuv"] for k in tiny_keys]
    ax.plot(tiny_x, tiny_y, "--s", color=VIT, lw=1.8, ms=7.5, label="ViT-Tiny (tanh:0.5, MSE)")
    for xi, yi, gf, dy in zip(tiny_x, tiny_y, ["13.7 GFLOP", "2.3G", "0.5G"], [-14, -14, 11]):
        ax.annotate(gf, (xi, yi), xytext=(0, dy), textcoords="offset points",
                    ha="center", va="center", fontsize=8, color=NOTE)

    # ViT-S shape curve: p8, p16, p32
    vits_x = [1, 2, 3]
    vits_keys = ["vit_p16/vits_p8", "vit_recon/vits_p16", "vit_p16/vits_p32"]
    vits_y = [m[k]["tuv"] for k in vits_keys]
    ax.plot(vits_x, vits_y, "-^", color="#c83e14", lw=2.2, ms=8.5, label="ViT-S (tanh:0.5, MSE)")
    for xi, yi, gf, (dx, dy) in zip(vits_x, vits_y, ["12.2 GFLOP", "2.9G", "0.8G"],
                                    [(28, 12), (-24, 2), (0, 12)]):
        ax.annotate(gf, (xi, yi), xytext=(dx, dy), textcoords="offset points",
                    ha="center", va="center", fontsize=8, color="#9a2c0c", fontweight="bold")

    # Best p16 loss & ViT-B saturation at x=2
    g = m["vit_p16/vits_p16_grad"]["tuv"]
    b = m["vit_p16/vitb_p16"]["tuv"]
    ax.scatter([2], [g], s=145, color="#991b1b", marker="*", zorder=6,
               label=f"ViT-S p16 + GradMSE ({g:.3f})")
    ax.scatter([2.14], [b], s=55, color="#6b3410", marker="D", zorder=5,
               label=f"ViT-B p16, 51.5M ({b:.3f})")
    ax.annotate(f"GradMSE\n{g:.3f}", (2, g), xytext=(-26, -13), textcoords="offset points",
                ha="center", va="center", fontsize=8, color="#991b1b", fontweight="bold")
    ax.annotate("ViT-B\n(6.7G)", (2.14, b), xytext=(22, -10), textcoords="offset points",
                ha="center", va="center", fontsize=7.8, color="#6b3410")

    ax.set_xticks(xs, labels_x, fontsize=8.8)
    ax.set_xlim(-0.4, 3.45)
    ax.set_ylim(0.170, 0.355)
    ax.set_ylabel("mean test VRMSE of temp., u, v (↓)")
    ax.set_title("(a) Latent shape U-curve at 64× (1,024 scalars)", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=8.0, loc="upper right", ncol=1)


def plot_panel_b(ax, m: dict[str, dict]) -> None:
    style(ax)
    steps = [
        ("convae", "ConvAE\n(raw)"),
        ("vitae_raw", "ViT-Tiny\n(raw)"),
        ("vit_ablation/tanh0.5", "+ tanh:0.5\n(Tiny p8)"),
        ("vit_recon/vits_p16", "+ ViT-S\n(16×8×8)"),
        ("vit_p16/vits_p16_grad", "+ GradMSE\n(1.0)"),
        ("vit_highfreq/vits_p16_vrmse", "+ VRMSE\n[1,2,1,1]"),
    ]
    x = np.arange(len(steps))
    w = 0.25
    t_vals = [m[k]["temp"] for k, _ in steps]
    uv_vals = [m[k]["uv"] for k, _ in steps]
    v_vals = [m[k]["verr"] for k, _ in steps]

    b1 = ax.bar(x - w, t_vals, width=w, color=VIT, label="temp. VRMSE (↓)")
    b2 = ax.bar(x, uv_vals, width=w, color=BASE, label="mean (u, v) VRMSE (↓)")
    b3 = ax.bar(x + w, v_vals, width=w, color="#6d28d9", label="vapor error 1 − IoU (↓)")

    for bars in (b1, b2, b3):
        for rect in bars:
            h = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2, h + 0.006, f"{h:.2f}",
                    ha="center", va="bottom", fontsize=7.3, color=NOTE)

    # Highlight the big tanh:0.5 vapor drop and final VRMSECombo temperature win
    ax.annotate("−61% vapor err.\n(IoU 0.71→0.89)", xy=(2 + w, v_vals[2] + 0.024),
                xytext=(3.15, 0.305), ha="center", va="center", fontsize=8.0,
                color="#5b21b6", fontweight="bold",
                arrowprops={"arrowstyle": "->", "color": "#6d28d9", "lw": 1.1,
                            "connectionstyle": "arc3,rad=-0.18"})
    ax.annotate("temp 0.184\nIoU 0.909", xy=(5 - w, t_vals[5] + 0.022),
                xytext=(4.75, 0.275), ha="center", va="center", fontsize=8.0,
                color="#b44010", fontweight="bold",
                arrowprops={"arrowstyle": "->", "color": VIT, "lw": 1.1,
                            "connectionstyle": "arc3,rad=0.12"})

    ax.set_xticks(x, [lbl for _, lbl in steps], fontsize=8.5)
    ax.set_ylim(0.0, 0.425)
    ax.set_ylabel("test physical error (↓, transform-invariant)")
    ax.set_title("(b) Stage 2 cumulative reconstruction gains", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=8.4, loc="upper right")


def main() -> None:
    m = fetch_models()
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#c3c2b7", "text.color": INK,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.2, 4.4), layout="constrained", facecolor=SURFACE)
    plot_panel_a(a, m)
    plot_panel_b(b, m)
    fig.savefig("figures/ablation.png", dpi=220)
    print("wrote figures/ablation.png")


if __name__ == "__main__":
    main()
