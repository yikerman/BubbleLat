"""Qualitative test-frame reconstruction visualization across 64x autoencoders.

Loads three trained 64x checkpoints (ConvAE raw, ViT-Tiny raw, ViT-S p16 + GradMSE on tanh:0.5),
reconstructs selected held-out test frames from the 128x128 cache, and writes side-by-side
4-field panels with per-channel PSNR (dB), VRMSE, and vapor-mask IoU:
  figures/recon.png            Saturated FC-72 (Twall_90, t=1053) — main paper
  figures/recon_subcooled.png  Subcooled FC-72 (Twall_98, t=1330) — appendix

    uv run python scripts/recon_vis.py
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import PowerNorm
from scatter import INK, MUTED, SURFACE

from bubblelat.models import ConvAE, ViTAE

# Per-field normalization stats (computed over all 5 fluid/regime directories via BubbleMLData._stats).
RAW_MEAN = torch.tensor([-2.14688, 0.02048, 0.00149, 0.04100])
RAW_STD = torch.tensor([2.23779, 0.05145, 0.73825, 0.85236])
TANH_MEAN = torch.tensor([-0.80254, 0.02048, 0.00149, 0.04100])
TANH_STD = torch.tensor([0.39778, 0.05145, 0.73825, 0.85236])

MODELS = [
    ("ConvAE\n(64×, raw)", ConvAE, {}, "outputs/ckpts_hpc3/convae.ckpt", None),
    ("ViT-Tiny\n(64×, raw)", ViTAE, {}, "outputs/ckpts_hpc3/vitae_raw.ckpt", None),
    ("ViT-S p16 + GradMSE\n(64×, tanh:0.5)", ViTAE,
     {"patch_size": 16, "latent_channels": 16, "dim": 384, "depth": 6, "heads": 6},
     "outputs/ckpts_hpc3/vits_p16_grad.ckpt", "tanh:0.5"),
]

FRAMES = [
    ("PoolBoiling-Saturated-FC72-2D/Twall_90", 1053, "figures/recon.png",
     "Held-out test frame: Saturated FC-72 ($T_{\\mathrm{wall}} = 90^\\circ$C, $t = 1053$)"),
    ("PoolBoiling-Subcooled-FC72-2D/Twall_98", 1330, "figures/recon_subcooled.png",
     "Held-out test frame: Subcooled FC-72 ($T_{\\mathrm{wall}} = 98^\\circ$C, $t = 1330$)"),
]


def load_model(cls, kwargs: dict, ckpt_path: str, device: str) -> torch.nn.Module:
    model = cls(**kwargs)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = {k.removeprefix("model."): v for k, v in ck["state_dict"].items()
             if k.startswith("model.")}
    model.load_state_dict(state)
    return model.to(device).eval()


def load_frame(root: Path, run_id: str, frame_idx: int) -> tuple[torch.Tensor, dict]:
    """Load one raw (4, 128, 128) frame in run units (temperature rescaled to theta in [0, 1])."""
    p = root / f"{run_id}.npy"
    meta = json.loads(p.with_suffix(".json").read_text())
    x = torch.from_numpy(np.array(np.load(p, mmap_mode="r")[frame_idx], dtype=np.float32))
    bulk, wall = float(meta["bulk_temp"]), float(meta["heater"]["wallTemp"])
    x[1] = (x[1] - bulk) / (wall - bulk)
    return x, meta


def reconstruct(model: torch.nn.Module, x_raw: torch.Tensor, dfun_transform: str | None,
                device: str) -> torch.Tensor:
    """Normalize, forward pass, and invert normalization back to run units (dfun in model space)."""
    x = x_raw.clone()
    if dfun_transform == "tanh:0.5":
        x[0] = torch.tanh(x[0] / 0.5)
        mean, std = TANH_MEAN, TANH_STD
    else:
        mean, std = RAW_MEAN, RAW_STD
    x_norm = ((x - mean[:, None, None]) / std[:, None, None]).unsqueeze(0).to(device)
    with torch.no_grad():
        xhat_norm = model(x_norm)["xhat"].squeeze(0).cpu()
    return xhat_norm * std[:, None, None] + mean[:, None, None]


def psnr(pred: np.ndarray, target: np.ndarray, data_range: float | None = None) -> float:
    mse = float(np.mean((pred - target) ** 2))
    dr = float(target.max() - target.min()) if data_range is None else data_range
    return 20.0 * np.log10(dr / np.sqrt(max(mse, 1e-12)))


def vrmse(pred: np.ndarray, target: np.ndarray) -> float:
    rmse = float(np.sqrt(np.mean((pred - target) ** 2)))
    return rmse / max(float(np.std(target)), 1e-8)


def vapor_iou(pred_dfun: np.ndarray, gt_dfun: np.ndarray) -> float:
    p, t = pred_dfun > 0, gt_dfun > 0
    return float((p & t).sum() / max((p | t).sum(), 1))


def plot_frame(gt: torch.Tensor, recons: list[tuple[str, torch.Tensor, str | None]],
               out_path: str, title: str) -> None:
    plt.rcParams.update({"font.size": 9.5, "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED})

    # Convert dfun to bounded phase field tanh(dfun / 0.5) for unified visual scale [-1, 1]
    gt_np = gt.numpy().copy()
    gt_disp = [np.tanh(gt_np[0] / 0.5), gt_np[1], gt_np[2], gt_np[3]]
    cols_disp = [gt_disp]
    for _, rec, tfm in recons:
        r = rec.numpy().copy()
        phase = r[0] if tfm == "tanh:0.5" else np.tanh(r[0] / 0.5)
        cols_disp.append([phase, r[1], r[2], r[3]])

    row_specs = [
        ("Phase\n$\\tanh(\\mathrm{dfun}/0.5)$", "RdBu_r", -1.0, 1.0, 2.0, None),
        ("Temperature\n$\\theta$ ($\\gamma=0.45$)", "inferno", 0.0,
         float(max(gt_np[1].max(), 1e-3)), None, PowerNorm(gamma=0.45, vmin=0.0,
                                                           vmax=float(max(gt_np[1].max(), 1e-3)))),
        ("Horizontal\nvelocity $u$", "RdBu_r",
         -float(np.abs(gt_np[2]).max()), float(np.abs(gt_np[2]).max()), None, None),
        ("Vertical\nvelocity $v$", "RdBu_r",
         -float(np.abs(gt_np[3]).max()), float(np.abs(gt_np[3]).max()), None, None),
    ]
    col_headers = ["Ground Truth"] + [name for name, _, _ in recons]

    fig = plt.figure(figsize=(10.4, 9.6), facecolor=SURFACE)
    gs = fig.add_gridspec(4, 5, width_ratios=[1, 1, 1, 1, 0.055],
                          wspace=0.08, hspace=0.22, left=0.085, right=0.935, top=0.895, bottom=0.015)

    print(f"\n=== {out_path} ({title}) ===")
    for r, (ylabel, cmap, vmin, vmax, dr, norm) in enumerate(row_specs):
        im_last = None
        for c in range(4):
            ax = fig.add_subplot(gs[r, c])
            img = cols_disp[c][r]
            if norm is not None:
                im_last = ax.imshow(np.clip(img, vmin, vmax), cmap=cmap, norm=norm,
                                    origin="lower", interpolation="nearest")
            else:
                im_last = ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax, origin="lower",
                                    interpolation="nearest")
            # Overlay zero-level-set contour on phase row so bubble boundaries are unmistakable
            if r == 0:
                if c > 0:
                    ax.contour(gt_disp[0], levels=[0.0], colors=["#222222"], linewidths=0.7,
                               linestyles="--", alpha=0.55)
                ax.contour(img, levels=[0.0], colors=["#0b0b0b"], linewidths=0.95)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#d0cfc7")
                sp.set_linewidth(0.7)

            if r == 0:
                ax.set_title(col_headers[c], fontsize=10, fontweight="bold" if c in (0, 3) else "normal",
                             pad=16)

            if c == 0:
                ax.set_ylabel(ylabel, fontsize=9.5, labelpad=6)
                if r == 0:
                    ax.text(0.5, 1.03, f"vapor frac. {(gt_np[0] > 0).mean():.3f}",
                            transform=ax.transAxes, ha="center", va="bottom",
                            fontsize=8.2, color=MUTED)
            else:
                p_val = psnr(img, gt_disp[r], data_range=dr)
                v_val = vrmse(img, gt_disp[r])
                if r == 0:
                    iou = vapor_iou(recons[c - 1][1][0].numpy(), gt_np[0])
                    badge = f"IoU {iou:.3f} · {p_val:.1f} dB"
                    print(f"  {col_headers[c].replace(chr(10), ' '):36s} phase: IoU={iou:.3f}, PSNR={p_val:.2f} dB")
                else:
                    badge = f"{p_val:.1f} dB · VRMSE {v_val:.2f}"
                    print(f"  {col_headers[c].replace(chr(10), ' '):36s} ch{r}:    PSNR={p_val:.2f} dB, VRMSE={v_val:.3f}")
                ax.text(0.5, 1.025, badge, transform=ax.transAxes, ha="center", va="bottom",
                        fontsize=8.2, color=INK if c == 3 else MUTED,
                        fontweight="bold" if c == 3 else "normal")

        cax = fig.add_subplot(gs[r, 4])
        cb = fig.colorbar(im_last, cax=cax)
        cb.outline.set_edgecolor("#d0cfc7")
        cb.ax.tick_params(labelsize=8, length=2.5)

    fig.suptitle(title, x=0.085, y=0.975, ha="left", fontsize=11.5, fontweight="bold")
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"wrote {out_path}")


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    root = Path("data/mini")
    loaded = [(name, load_model(cls, kw, ckpt, device), tfm) for name, cls, kw, ckpt, tfm in MODELS]
    for run_id, idx, out_path, title in FRAMES:
        gt, _ = load_frame(root, run_id, idx)
        recons = [(name, reconstruct(m, gt, tfm, device), tfm) for name, m, tfm in loaded]
        plot_frame(gt, recons, out_path, title)


if __name__ == "__main__":
    main()
