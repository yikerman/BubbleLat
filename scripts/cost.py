"""Compute and memory of the 64x models, measured from configs/model/*.yaml on the local GPU.

Per model: parameters, forward GFLOP per frame, and for one training step at the HPC3 batch
size (fp32, AdamW, the config's loss) the peak GPU memory and the throughput. Throughput is
for the local GPU; the ratios between models carry over to the A30. Writes figures/cost.png and
prints the table.

    uv run python scripts/cost.py
"""

import importlib
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from scatter import FAMILIES, INK, MUTED, NOTE, SURFACE
from torch.utils.flop_counter import FlopCounterMode

from bubblelat.models import POD

MODELS = {"pod": "POD", "convae": "conv_ae", "convvae": "conv_vae", "vitae": "vit_ae",
          "vitvae": "vit_vae"}
SHAPE = (4, 128, 128)
BATCH = yaml.safe_load(Path("configs/hpc3.yaml").read_text())["data"]["batch_size"]
DEVICE = "cuda"


def build(spec: dict) -> torch.nn.Module:
    module, name = spec["class_path"].rsplit(".", 1)
    return getattr(importlib.import_module(module), name)(**spec.get("init_args", {}))


def pod() -> POD:
    """POD with random modes: cost depends only on their shape, so skip the SVD."""
    model = POD()
    d = int(np.prod(SHAPE))
    model.shape, model.mean, model.modes = SHAPE, torch.zeros(d), torch.randn(model.rank, d)
    return model


def measure(family: str, config: str) -> dict:
    if family == "pod":
        model, loss = pod(), None
    else:
        spec = yaml.safe_load(Path(f"configs/model/{config}.yaml").read_text())["model"]
        model, loss = build(spec["model"]), build(spec["loss"])
    model.to(DEVICE)
    row = {"family": family, "params": sum(p.numel() for p in model.parameters())
           + sum(b.numel() for b in model.buffers())}

    model.eval()
    with torch.no_grad(), FlopCounterMode(display=False) as flops:
        model(torch.randn(1, *SHAPE, device=DEVICE))
    row["gflop"] = flops.get_total_flops() / 1e9
    if loss is None:  # fitted in closed form: no training step
        return row | {"mem": np.nan, "fps": np.nan}

    model.train()
    opt = torch.optim.AdamW(model.parameters())
    x = torch.randn(BATCH, *SHAPE, device=DEVICE)

    def step():
        opt.zero_grad(set_to_none=True)
        loss(model(x), x)["loss"].backward()
        opt.step()

    for _ in range(10):
        step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start, n = time.perf_counter(), 50
    for _ in range(n):
        step()
    torch.cuda.synchronize()
    row["fps"] = n * BATCH / (time.perf_counter() - start)
    row["mem"] = torch.cuda.max_memory_allocated() / 2**30
    return row


PANELS = [("params", "parameters (millions)", 1e-6, "{:.1f} M"),
          ("gflop", "forward pass, GFLOP per frame", 1, "{:.2f}"),
          ("mem", f"training peak memory, GiB (batch {BATCH})", 1, "{:.2f}"),
          ("fps", "training throughput, frames/s", 1, "{:,.0f}")]


def plot(rows: list[dict], gpu: str) -> None:
    plt.rcParams.update({"font.size": 11, "text.color": INK, "xtick.color": MUTED,
                         "ytick.color": INK})
    fig, axes = plt.subplots(1, len(PANELS), figsize=(13, 3.2), sharey=True, layout="constrained",
                             facecolor=SURFACE)
    names = [FAMILIES[r["family"]][0] for r in rows]
    trained = np.array([not np.isnan(r["mem"]) for r in rows])
    y = np.arange(len(rows))[::-1]
    for ax, (key, title, scale, fmt) in zip(axes, PANELS):
        v = np.array([r[key] for r in rows]) * scale
        # Scaled to the trained models: POD's 67 M fixed modes would flatten the parameter panel.
        top = v[trained].max() * 1.35
        shown = np.where(v <= top, v, 0)
        ax.barh(y, np.nan_to_num(shown), height=0.6, color=[FAMILIES[r["family"]][1] for r in rows])
        ax.set_xlim(0, top)
        for yi, vi, si in zip(y, v, shown):
            note = ("closed form" if np.isnan(vi) else
                    fmt.format(vi) + ("" if si else ", fixed modes (off scale)"))
            ax.text(np.nan_to_num(si), yi, " " + note, va="center", fontsize=10,
                    color=NOTE if si else MUTED)
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_facecolor(SURFACE)
        ax.xaxis.set_visible(False)
        ax.spines[["top", "right", "bottom"]].set_visible(False)
        ax.spines["left"].set_color(MUTED)
        ax.tick_params(left=False)
    axes[0].set_yticks(y, names)
    conv, vit = (next(r for r in rows if r["family"] == f) for f in ("convae", "vitae"))
    fig.suptitle(f"ViTAE has {vit['params'] / conv['params']:.0f}× the parameters of ConvAE, "
                 f"the same compute and {vit['mem'] / conv['mem']:.0%} of its training memory "
                 f"(measured on {gpu.removeprefix('NVIDIA ')}, fp32)", x=0.01, ha="left", fontsize=12)
    fig.savefig("figures/cost.png", dpi=200)


def main() -> None:
    gpu = torch.cuda.get_device_name()
    rows = [measure(f, c) for f, c in MODELS.items()]
    print(f"{'model':10s} {'params':>10s} {'GFLOP':>7s} {'mem GiB':>8s} {'frames/s':>9s}   ({gpu})")
    for r in rows:
        print(f"{FAMILIES[r['family']][0]:10s} {r['params']:10,d} {r['gflop']:7.2f} "
              f"{r['mem']:8.2f} {r['fps']:9.0f}")
    plot(rows, gpu)
    print("wrote figures/cost.png")


if __name__ == "__main__":
    main()
