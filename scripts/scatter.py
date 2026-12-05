"""Headline figures: reconstruction against linear readout, one point per model.

Reads the wandb runs that hold both test/* and probe/* (written by `evaluate` and `fit_test` in
scripts/common.sh), averages seeds, and writes two figures plus a table on stdout:
  figures/scatter.png    every compression ratio: test VRMSE against mean ridge probe R²
  figures/scatter64.png  64x only: (a) the same axes; (b) the vapor map, read by the model's own
                         decoder against read linearly off the latent

    uv run python scripts/scatter.py
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.transforms import Bbox
from scipy.stats import spearmanr

from bubblelat.runs import latest_runs

FIELDS = ["dfun", "temperature", "velx", "vely"]
PROBES = ["vapor_frac", "interface_len", "bubble_count", "wall_temp"]
# family -> (label, color, marker, filled). At most three hues in a scatter (any two marks can be
# neighbors), one per kind: fixed baselines, the CNN and the ViT. Variants within a kind differ by
# marker; untrained encoders are hollow.
BASE, CNN, VIT = "#2a78d6", "#1baf7a", "#eb6834"
FAMILIES = {
    "downsample": ("Downsample", BASE, "s", True),
    "pod": ("POD", BASE, "^", True),
    "convae": ("ConvAE", CNN, "o", True),
    "convvae": ("ConvVAE", CNN, "D", True),
    "conv_ae_random": ("ConvAE, untrained", CNN, "o", False),
    "vitae": ("ViTAE", VIT, "o", True),
    "vitvae": ("ViTVAE", VIT, "D", True),
    "vit_ae_random": ("ViTAE, untrained", VIT, "o", False),
}
UNTRAINED = {"conv_ae_random", "vit_ae_random"}
INK, MUTED, GRID, SURFACE, NOTE = "#0b0b0b", "#898781", "#e1e0d9", "#fcfcfb", "#52514e"


def load() -> list[dict]:
    """One row per (experiment, model): seed mean and std of each score, latest job only."""
    rows = []
    for (group, name), runs in latest_runs("probe/vapor_frac", "test/vrmse/dfun").items():
        if group in {"vit_ablation", "vit_recon", "vit_p16", "vit_highfreq"}:
            continue
        family = group if group in FAMILIES else name.split("-")[0]
        loss = runs[0].config["model"]["loss"] or {}
        row = {"family": family, "name": name, "seeds": len(runs),
               "beta": loss.get("init_args", {}).get("beta"),
               "compression": round(runs[0].config["model/compression"])}
        for key, f in [("err", lambda s: np.mean([s[f"test/vrmse/{f}"] for f in FIELDS])),
                       ("probe", lambda s: np.mean([s[f"probe/{p}"] for p in PROBES])),
                       ("map", lambda s: s.get("probe/vapor_map_iou", np.nan)),
                       ("map_dec", lambda s: s.get("probe/vapor_map_iou_decoder", np.nan))]:
            v = np.array([f(r.summary) for r in runs], dtype=float)
            row[key], row[f"{key}_std"] = v.mean(), v.std()
        rows.append(row)
    return sorted(rows, key=lambda r: r["err"])


def label(r: dict) -> str:
    return FAMILIES[r["family"]][0] + (f" β={r['beta']}" if r["beta"] else "")


def points(ax, rows: list[dict], x: str, y: str) -> None:
    """One errorbar mark per row (seed std as bars), each family labeled once for the legend."""
    seen = {h.get_label() for h in ax.get_legend_handles_labels()[0]}
    for r in rows:
        name, color, marker, filled = FAMILIES[r["family"]]
        ax.errorbar(r[x], r[y], xerr=r[f"{x}_std"], yerr=r[f"{y}_std"], fmt=marker, ms=9,
                    color=color, mfc=color if filled else SURFACE, mec=color, mew=2, elinewidth=1,
                    label=None if name in seen else name)
        seen.add(name)


def annotate(ax, rows: list[dict], x: str, y: str, notes: list[str | None]) -> None:
    """Direct labels. Marks within 20 px share one label ("ViTAE, ViTVAE β=0.01"); each label
    takes the first spot, right of its mark and then left, that stays inside the axes and covers
    no earlier label or mark. Call after the layout is final: placement is in display pixels."""
    renderer = ax.figure.canvas.get_renderer()
    inside = ax.get_window_extent(renderer)
    px = [ax.transData.transform((r[x], r[y])) for r in rows]
    taken = [Bbox.from_bounds(a - 7, b - 7, 14, 14) for a, b in px]
    groups = []  # indices of marks that coincide on screen
    for k in sorted(range(len(rows)), key=lambda k: -px[k][1]):
        near = next((g for g in groups if np.hypot(*(px[g[0]] - px[k])) < 20), None)
        near.append(k) if near is not None else groups.append([k])
    for g in groups:
        order = list(FAMILIES)
        g.sort(key=lambda k: (order.index(rows[k]["family"]), rows[k]["beta"] or 0))
        text = ", ".join(notes[k] for k in g if notes[k])
        if not text:
            continue
        spots = [(side * 8, dy) for side in (1, -1) for dy in (5, -12, 18, -26)]
        for dx, dy in spots:
            a = ax.annotate(text, (rows[g[0]][x], rows[g[0]][y]), xytext=(dx, dy),
                            textcoords="offset points", fontsize=9, color=NOTE,
                            ha="left" if dx > 0 else "right")
            box = a.get_window_extent(renderer)
            if inside.containsx(box.x1) and inside.containsx(box.x0) and \
                    not any(box.overlaps(t) for t in taken):
                break
            if (dx, dy) != spots[-1]:
                a.remove()
        taken.append(box)


def freeze_layout(fig) -> None:
    fig.canvas.draw()
    fig.set_layout_engine("none")


def style(ax) -> None:
    ax.set_facecolor(SURFACE)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def legend(ax, **kw) -> None:
    handles, labels = ax.get_legend_handles_labels()
    names = [f[0] for f in FAMILIES.values()]
    order = sorted(range(len(labels)), key=lambda i: names.index(labels[i]))
    ax.legend([handles[i] for i in order], [labels[i] for i in order], frameon=False, **kw)


def log_err_axis(ax, ticks=(0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0)) -> None:
    ax.set_xscale("log")
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
    ax.minorticks_off()
    ax.set_xlabel("test reconstruction VRMSE, mean of 4 fields (log, ↓)")
    ax.set_ylabel("linear readout: mean ridge probe R² (↑)")


def spearman(rows: list[dict]) -> tuple[float, int]:
    fitted = [r for r in rows if r["family"] not in UNTRAINED]
    return spearmanr([r["err"] for r in fitted], [r["probe"] for r in fitted]).statistic, len(fitted)


def all_ratios(rows: list[dict]) -> None:
    rho, n = spearman(rows)
    fig, ax = plt.subplots(figsize=(7.5, 5), layout="constrained", facecolor=SURFACE)
    style(ax)
    points(ax, rows, "err", "probe")
    log_err_axis(ax)
    ax.set_title(f"Probe score follows reconstruction only loosely (Spearman {rho:+.2f}, {n} models)",
                 loc="left", fontsize=12)
    legend(ax, loc="lower left")
    freeze_layout(fig)
    # Compression only: the beta variants are labeled in the 64x figure.
    annotate(ax, rows, "err", "probe", [None if r["beta"] else f"{r['compression']}×" for r in rows])
    fig.savefig("figures/scatter.png", dpi=200)


def training_arrows(ax, rows: list[dict], x: str, y: str) -> None:
    """Dashed arrows from each untrained encoder to its trained counterpart, showing what training moves."""
    by_family = {r["family"]: r for r in rows if not r["beta"]}
    for src, dst in [("conv_ae_random", "convae"), ("vit_ae_random", "vitae")]:
        if src in by_family and dst in by_family:
            a, b = by_family[src], by_family[dst]
            color = FAMILIES[dst][1]
            ax.annotate("", xy=(b[x], b[y]), xytext=(a[x], a[y]), zorder=1,
                        arrowprops={"arrowstyle": "-|>,head_length=0.55,head_width=0.3",
                                    "color": color, "lw": 1.4, "ls": "--", "alpha": 0.55,
                                    "shrinkA": 9, "shrinkB": 10})


def at_64x(rows: list[dict]) -> None:
    rows = [r for r in rows if r["compression"] == 64]
    rho, n = spearman(rows)
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.9), layout="constrained", facecolor=SURFACE)
    for ax in (a, b):
        style(ax)

    training_arrows(a, rows, "err", "probe")
    points(a, rows, "err", "probe")
    log_err_axis(a, ticks=(0.15, 0.2, 0.3, 0.5, 1.0, 2.0))
    a.set_xlim(0.135, 2.1)
    a.text(0.98, 0.96, "dashed arrows: untrained → trained", transform=a.transAxes,
           va="top", ha="right", fontsize=9, color=MUTED, style="italic")
    a.set_title(f"(a) Better reconstruction, not better readout (ρ={rho:+.2f}, n={n})",
                loc="left", fontsize=11.5)

    training_arrows(b, rows, "map_dec", "map")
    points(b, rows, "map_dec", "map")
    b.set_xlabel("decoder vapor-map IoU (↑)")
    b.set_ylabel("linear probe vapor-map IoU (↑)")
    b.set_title("(b) 32×32 vapor map: nonlinear decoder vs. linear probe",
                loc="left", fontsize=11.5)

    handles, labels = b.get_legend_handles_labels()
    names = [f[0] for f in FAMILIES.values()]
    order = sorted(range(len(labels)), key=lambda i: names.index(labels[i]))
    fig.legend([handles[i] for i in order], [labels[i] for i in order],
               loc="outside lower center", ncol=len(order), frameon=False,
               columnspacing=1.1, handletextpad=0.3, fontsize=10)
    freeze_layout(fig)

    # Compact labels in (a) so coincident ViT variants do not stretch across the plot.
    notes_a = [
        "ViTAE & ViTVAE\n(β = 0, 0.01, 0.1)" if r["family"] == "vitae"
        else (None if r["family"] == "vitvae" else label(r))
        for r in rows
    ]
    annotate(a, rows, "err", "probe", notes_a)
    annotate(b, rows, "map_dec", "map", [label(r) for r in rows])
    fig.savefig("figures/scatter64.png", dpi=200)


def main() -> None:
    rows = load()
    print(f"{'model':24s} {'compr':>6s} {'seeds':>5s} {'VRMSE':>7s} {'probe R2':>9s} "
          f"{'map lin':>8s} {'map dec':>8s}")
    for r in rows:
        print(f"{label(r):24s} {r['compression']:5d}x {r['seeds']:5d} {r['err']:7.3f} "
              f"{r['probe']:9.3f} {r['map']:8.3f} {r['map_dec']:8.3f}")
    print("Spearman(error, probe): all ratios {:+.2f} over {} models; 64x {:+.2f} over {}".format(
        *spearman(rows), *spearman([r for r in rows if r["compression"] == 64])))

    plt.rcParams.update({"font.size": 11, "axes.edgecolor": "#c3c2b7", "text.color": INK,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})
    all_ratios(rows)
    at_64x(rows)
    print("wrote figures/scatter.png, figures/scatter64.png")


if __name__ == "__main__":
    main()
