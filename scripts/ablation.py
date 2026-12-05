"""Wave 1-3 ViTAE 64x ablation figure, reading directly from wandb.

Mirrors the two panels of figures/scatter64.png so the progression from raw baselines to the
bounded-SDF, channel-rich ViT-S p16 models reads directly:
  (a) Transform-invariant (T, u, v) VRMSE vs. mean scalar ridge-probe R^2 (latent shape & scale)
  (b) 32x32 vapor-map IoU: decoder vs. linear probe (SDF transform & shape jump)

Writes figures/ablation.png.

    uv run python scripts/ablation.py
"""

from itertools import pairwise

import matplotlib.pyplot as plt
import numpy as np
from scatter import CNN, GRID, INK, MUTED, NOTE, PROBES, SURFACE, VIT

from bubblelat.runs import latest_runs

TUV = ["temperature", "velx", "vely"]
SDF_COLOR = "#8b5cf6"  # distinct purple accent for SDF-transform ablations on Tiny p8


def fetch_models() -> dict[str, dict]:
    """Pull exact test/probe summaries for baseline ConvAE/ViTAE and Wave 1-3 variants."""
    all_runs = latest_runs("test/vrmse/dfun", "probe/vapor_frac")
    out: dict[str, dict] = {}
    for (group, name), runs in all_runs.items():
        if name.split("-")[0] == "convae" and group not in {"conv_ae_random"} \
                and round(runs[0].config["model/compression"]) == 64:
            key = "convae"
        elif group == "vit_vae" and name.startswith("vitae-"):
            key = "vitae_raw"
        elif group in {"vit_ablation", "vit_recon", "vit_p16"}:
            tag = runs[0].id.split("-")[-2]
            key = f"{group}/{tag}"
        else:
            continue
        out[key] = {
            "tuv": float(np.mean([np.mean([r.summary.get(f"test/vrmse/{f}", np.nan) for f in TUV])
                                  for r in runs])),
            "probe": float(np.mean([np.mean([r.summary.get(f"probe/{p}", np.nan) for p in PROBES])
                                    for r in runs])),
            "viou": float(np.mean([r.summary.get("test/vapor/iou", np.nan) for r in runs])),
            "map": float(np.mean([r.summary.get("probe/vapor_map_iou", np.nan) for r in runs])),
            "map_dec": float(np.mean([r.summary.get("probe/vapor_map_iou_decoder", np.nan)
                                      for r in runs])),
        }
    return out


def style(ax) -> None:
    ax.set_facecolor(SURFACE)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def connect(ax, pts: list[dict], x: str, y: str, color: str, ls: str = "-") -> None:
    for a, b in pairwise(pts):
        ax.annotate("", xy=(b[x], b[y]), xytext=(a[x], a[y]), zorder=1,
                    arrowprops={"arrowstyle": "-|>,head_length=0.5,head_width=0.28",
                                "color": color, "lw": 1.4, "ls": ls, "alpha": 0.55,
                                "shrinkA": 7, "shrinkB": 8})


def plot_panel_a(ax, m: dict[str, dict]) -> None:
    style(ax)

    # Reference baselines
    ax.scatter(m["convae"]["tuv"], m["convae"]["probe"], s=80, color=CNN, marker="o",
               zorder=4, label="ConvAE (raw, 4×16×16)")
    ax.scatter(m["vitae_raw"]["tuv"], m["vitae_raw"]["probe"], s=80, facecolor=SURFACE,
               edgecolor=VIT, linewidth=2, marker="o", zorder=4, label="ViT-Tiny (raw, 4×16×16)")

    # ViT-Tiny shape trajectory on tanh:0.5: (4,16,16) -> (16,8,8)
    tiny_pts = [m["vit_ablation/tanh0.5"], m["vit_p16/tiny_p16"]]
    connect(ax, [m["vitae_raw"], m["vit_ablation/tanh0.5"]], "tuv", "probe", SDF_COLOR, ls=":")
    connect(ax, tiny_pts, "tuv", "probe", VIT, ls="--")
    ax.scatter([p["tuv"] for p in tiny_pts], [p["probe"] for p in tiny_pts],
               s=75, color=VIT, marker="s", zorder=4, label="ViT-Tiny (tanh:0.5)")

    # ViT-S shape trajectory on tanh:0.5: (4,16,16) -> (16,8,8) -> (64,4,4)
    vits_pts = [m["vit_p16/vits_p8"], m["vit_recon/vits_p16"], m["vit_p16/vits_p32"]]
    connect(ax, vits_pts, "tuv", "probe", VIT, ls="-")
    ax.scatter([p["tuv"] for p in vits_pts], [p["probe"] for p in vits_pts],
               s=85, color=VIT, marker="^", zorder=5, label="ViT-S (tanh:0.5, MSE)")

    # Top p16 variants: GradMSE, L1MSE, ViT-B
    best_grad = m["vit_p16/vits_p16_grad"]
    best_l1 = m["vit_p16/vits_p16_l1mse"]
    vitb = m["vit_p16/vitb_p16"]
    ax.scatter(best_grad["tuv"], best_grad["probe"], s=140, color="#c83e14", marker="*",
               zorder=6, label="ViT-S p16 + GradMSE / L1MSE")
    ax.scatter(best_l1["tuv"], best_l1["probe"], s=110, color="#c83e14", marker="*",
               alpha=0.65, zorder=5)
    ax.scatter(vitb["tuv"], vitb["probe"], s=70, color="#6b3410", marker="D",
               zorder=5, label="ViT-B p16 (51.5M)")

    # Clean non-overlapping direct labels (offset in points)
    labels = [
        ("convae", "ConvAE (raw)", (-8, 2), "right"),
        ("vitae_raw", "ViT-Tiny\n(raw p8)", (8, -2), "left"),
        ("vit_ablation/tanh0.5", "Tiny p8\n(4×16×16)", (-8, 2), "right"),
        ("vit_p16/tiny_p16", "Tiny p16\n(16×8×8)", (-8, 2), "right"),
        ("vit_p16/vits_p8", "ViT-S p8\n(4×16×16)", (8, 4), "left"),
        ("vit_recon/vits_p16", "ViT-S p16 (MSE)", (8, -11), "left"),
        ("vit_p16/vits_p16_grad", "ViT-S p16\n+ GradMSE", (-3, 25), "left"),
        ("vit_p16/vits_p16_l1mse", "+ L1MSE", (10, 2), "left"),
        ("vit_p16/vitb_p16", "ViT-B p16", (24, 15), "left"),
        ("vit_p16/vits_p32", "ViT-S p32\n(64×4×4)", (-4, -18), "center"),
    ]
    for key, text, (dx, dy), ha in labels:
        p = m[key]
        kw = {"arrowprops": {"arrowstyle": "-", "color": MUTED, "lw": 0.7}} \
            if key in {"vit_p16/vitb_p16", "vit_p16/vits_p16_grad"} else {}
        ax.annotate(text, (p["tuv"], p["probe"]), xytext=(dx, dy),
                    textcoords="offset points", fontsize=8.5, color=NOTE, ha=ha, va="center", **kw)

    ax.set_xlim(0.184, 0.258)
    ax.set_ylim(0.712, 0.844)
    ax.set_xlabel("mean test VRMSE of temp., u, v (↓, transform-invariant)")
    ax.set_ylabel("linear readout: mean ridge probe R² (↑)")
    ax.set_title("(a) Latent shape & scale at 64× (1,024 scalars)", loc="left", fontsize=11.5)
    ax.text(0.02, 0.04, "off-scale: Tiny p4 (1×32×32) at (0.330, 0.488)",
            transform=ax.transAxes, ha="left", va="bottom", fontsize=8.5,
            color=MUTED, style="italic")


def plot_panel_b(ax, m: dict[str, dict]) -> None:
    style(ax)

    # Baselines
    ax.scatter(m["convae"]["map_dec"], m["convae"]["map"], s=80, color=CNN, marker="o", zorder=4)
    ax.scatter(m["vitae_raw"]["map_dec"], m["vitae_raw"]["map"], s=80, facecolor=SURFACE,
               edgecolor=VIT, linewidth=2, marker="o", zorder=4)

    # SDF progression on Tiny p8: raw -> clamp:1 -> tanh:0.5 -> tanh:0.25
    sdf_keys = ["vitae_raw", "vit_ablation/clamp1", "vit_ablation/tanh0.5", "vit_ablation/tanh0.25"]
    sdf_pts = [m[k] for k in sdf_keys]
    connect(ax, sdf_pts, "map_dec", "map", SDF_COLOR, ls=":")
    ax.scatter([p["map_dec"] for p in sdf_pts[1:]], [p["map"] for p in sdf_pts[1:]],
               s=75, color=SDF_COLOR, marker="s", zorder=4, label="Tiny p8 SDF transforms")

    # Best p16 and p32 models on tanh:0.5
    for key, marker, color, size in [
        ("vit_p16/vits_p16_grad", "*", "#c83e14", 140),
        ("vit_p16/vits_p16_l1mse", "*", "#c83e14", 115),
        ("vit_p16/vits_p32", "^", VIT, 85),
        ("vit_p16/vitb_p16", "D", "#6b3410", 70),
    ]:
        p = m[key]
        ax.scatter(p["map_dec"], p["map"], s=size, color=color, marker=marker, zorder=5)

    # Reference diagonal y = x
    ax.plot([0.60, 0.95], [0.60, 0.95], color=GRID, lw=1.2, ls="--", zorder=0)

    labels = [
        ("convae", "ConvAE (raw)", (8, 2), "left"),
        ("vitae_raw", "ViT-Tiny (raw)", (8, -2), "left"),
        ("vit_ablation/clamp1", "clamp:1", (-8, 2), "right"),
        ("vit_ablation/tanh0.5", "tanh:0.5\n(Tiny p8)", (-9, 2), "right"),
        ("vit_ablation/tanh0.25", "tanh:0.25", (-2, 13), "center"),
        ("vit_p16/vits_p16_grad", "ViT-S p16\n+ GradMSE", (9, -12), "left"),
        ("vit_p16/vits_p16_l1mse", "ViT-S p16\n+ L1MSE", (9, 4), "left"),
        ("vit_p16/vitb_p16", "ViT-B p16", (-12, 2), "right"),
        ("vit_p16/vits_p32", "ViT-S p32\n(64×4×4)", (-9, 0), "right"),
    ]
    for key, text, (dx, dy), ha in labels:
        p = m[key]
        ax.annotate(text, (p["map_dec"], p["map"]), xytext=(dx, dy),
                    textcoords="offset points", fontsize=8.5, color=NOTE, ha=ha, va="center")

    ax.set_xlim(0.61, 0.975)
    ax.set_ylim(0.28, 0.79)
    ax.set_xlabel("decoder vapor-map IoU (↑)")
    ax.set_ylabel("linear probe vapor-map IoU (↑)")
    ax.set_title("(b) Bounded SDF doubles linear vapor-map IoU", loc="left", fontsize=11.5)
    ax.text(0.03, 0.96, "dotted path:\nraw → clamp:1 → tanh:0.5 → tanh:0.25",
            transform=ax.transAxes, ha="left", va="top", fontsize=8.5,
            color=SDF_COLOR, style="italic")


def main() -> None:
    m = fetch_models()
    plt.rcParams.update({"font.size": 10.5, "axes.edgecolor": "#c3c2b7", "text.color": INK,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.2, 4.8), layout="constrained", facecolor=SURFACE)
    plot_panel_a(a, m)
    plot_panel_b(b, m)

    # Compact shared legend
    handles_a, labels_a = a.get_legend_handles_labels()
    handles_b, labels_b = b.get_legend_handles_labels()
    fig.legend(handles_a + handles_b, labels_a + labels_b,
               loc="outside lower center", ncol=4, frameon=False,
               columnspacing=1.1, handletextpad=0.35, fontsize=9.2)
    fig.savefig("figures/ablation.png", dpi=200)
    print("wrote figures/ablation.png")


if __name__ == "__main__":
    main()
