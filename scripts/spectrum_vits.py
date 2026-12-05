"""Per-field wavenumber error spectrum comparing 64x baselines and ViT-S variants from wandb.

Plots sqrt(error power / target power) across shells k = 1..64 for temperature, velx, vely,
and their 3-field mean (all transform-invariant across raw and tanh:0.5 SDF models).
Writes figures/spectrum_vits.png and prints low/mid/high band summaries per field.

    uv run python scripts/spectrum_vits.py
"""

import matplotlib.pyplot as plt
import numpy as np
from scatter import BASE, CNN, GRID, INK, MUTED, SURFACE, VIT

from bubblelat.runs import latest_runs

FIELDS = ["temperature", "velx", "vely"]
TITLES = {"temperature": "Temperature θ", "velx": "Horizontal velocity u",
          "vely": "Vertical velocity v"}

# (key_matcher, label, color, linestyle, linewidth)
SERIES = [
    ("pod", "POD", BASE, "-.", 1.6),
    ("convae", "ConvAE (raw, p8)", CNN, "-", 1.8),
    ("vitae_raw", "ViT-Tiny (raw, p8)", VIT, ":", 1.8),
    ("vit_p16/vits_p8", "ViT-S p8 (4×16×16)", "#f59e0b", "--", 1.7),
    ("vit_recon/vits_p16", "ViT-S p16 MSE (16×8×8)", VIT, "-", 1.8),
    ("vit_p16/vits_p16_grad", "ViT-S p16 + GradMSE", "#b91c1c", "-", 2.3),
    ("vit_p16/vits_p16_l1mse", "ViT-S p16 + L1MSE", "#7c3aed", "--", 1.8),
    ("vit_p16/vits_p32", "ViT-S p32 (64×4×4)", "#6b7280", ":", 1.6),
]


def load_spectra() -> dict[str, dict[str, np.ndarray]]:
    all_runs = latest_runs("spectrum.temperature.error", "spectrum.velx.error",
                           "spectrum.vely.error")
    out: dict[str, dict[str, np.ndarray]] = {}
    for (group, name), runs in all_runs.items():
        comp = round(runs[0].config["model/compression"])
        if comp != 64:
            continue
        if name.startswith("pod-"):
            key = "pod"
        elif name.startswith("convae-") and group != "conv_ae_random":
            key = "convae"
        elif group == "vit_vae" and name.startswith("vitae-"):
            key = "vitae_raw"
        elif group in {"vit_ablation", "vit_recon", "vit_p16", "vit_highfreq"}:
            key = f"{group}/{runs[0].id.split('-')[-2]}"
        else:
            continue
        out[key] = {}
        for f in FIELDS:
            ratios = [
                np.sqrt(np.array(r.summary[f"spectrum.{f}.error"])
                        / np.array(r.summary[f"spectrum.{f}.target"]))
                for r in runs
            ]
            out[key][f] = np.mean(ratios, axis=0)
            out[key][f"{f}_bands"] = [
                float(np.mean([r.summary[f"test/spec_{b}/{f}"] for r in runs]))
                for b in ("low", "mid", "high")
            ]
    return out


def main() -> None:
    data = load_spectra()

    print("=== 64x per-field spectral band error (low / mid / high) ===")
    print(f"{'model':25s} | {'temp (L/M/H)':19s} | {'velx (L/M/H)':19s} | {'vely (L/M/H)':19s}")
    for key, label, *_ in SERIES:
        if key not in data:
            continue
        cols = [" / ".join(f"{v:.3f}" for v in data[key][f"{f}_bands"]) for f in FIELDS]
        print(f"{label:25s} | {cols[0]:19s} | {cols[1]:19s} | {cols[2]:19s}")

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#c3c2b7", "text.color": INK,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.0), sharey=True, layout="constrained",
                             facecolor=SURFACE)
    k = np.arange(1, 65)
    for ax, f in zip(axes, FIELDS):
        ax.set_facecolor(SURFACE)
        for key, label, color, ls, lw in SERIES:
            if key in data:
                ax.plot(k, data[key][f][1:65], ls, color=color, linewidth=lw, label=label)
        ax.axhline(1.0, color=MUTED, linewidth=0.8)
        # Mark band boundaries (k=4, 16) and p16 patch fundamental (k=8) lightly
        for kb in (4, 16):
            ax.axvline(kb, color=GRID, linewidth=0.9, linestyle="--", zorder=0)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks([1, 4, 8, 16, 32, 64], ["1", "4", "8", "16", "32", "64"])
        ax.minorticks_off()
        ax.set_title(TITLES[f], fontsize=11, loc="left")
        ax.set_xlabel("wavenumber k (cycles per domain)")
        ax.grid(color=GRID, linewidth=0.7)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)

    axes[0].set_ylabel("relative spectral error (↓)")
    axes[0].set_yticks([0.02, 0.05, 0.1, 0.2, 0.5, 1.0], ["0.02", "0.05", "0.1", "0.2", "0.5", "1.0"])
    axes[0].set_ylim(0.015, 1.25)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False,
               columnspacing=1.2, handletextpad=0.4, fontsize=9.5)
    fig.suptitle("64× per-field reconstruction error by wavenumber (Stage 1 baselines vs. Stage 2 ViT-S)",
                 x=0.01, ha="left", fontsize=11.5)
    fig.savefig("figures/spectrum_vits.png", dpi=200)
    print("wrote figures/spectrum_vits.png")


if __name__ == "__main__":
    main()
