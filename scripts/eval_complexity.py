"""Reusable Stage-3 black-box latent complexity evaluation & summary plot.

Evaluates any subset of 64x autoencoders on the three architecture-agnostic complexity axes
from `bubblelat.complexity`:
  1. Manifold geometry (TwoNN ID, RankMe, folding ratio, sliced W2 to N(0,I), excess kurtosis)
  2. Encoder input-output spectral sensitivity eta(k) under physical 2D low-pass filtering
  3. Decoder off-manifold noise robustness (VRMSE & vapor IoU vs. sigma, plus tangent/normal
     amplification ratio gamma_perp)

Works identically on local `data/mini` (uses the 6 strictly held-out HPC3 val/test runs across
all 5 fluids/regimes) and on the full 94-run HPC3 cache (`/pub/caoy44/bubblelat_cache_128`).

    uv run python scripts/eval_complexity.py
    uv run python scripts/eval_complexity.py --data-dir /pub/caoy44/bubblelat_cache_128 \
        --models downsample pod convae vits_vrmse
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from bubblelat.complexity import (
    DEFAULT_DTS,
    DEFAULT_KS,
    DEFAULT_SHIFTS,
    DEFAULT_SIGMAS,
    decoder_robustness,
    evaluate_npz,
    fit_latent_stats,
    manifold_metrics,
    shift_sensitivity,
    spectral_sensitivity,
    temporal_continuity,
    unify_physical,
)
from bubblelat.data import FIELDS, BubbleMLData, FrameDataset, Run, find_runs, split_runs
from bubblelat.models import POD, Autoencoder, ConvAE, Downsample, ViTAE

# Exact HPC3 56-train-run per-field normalization stats (used when evaluating HPC3 checkpoints
# on a subset such as `data/mini` so normalization matches training identically).
HPC3_RAW_MEAN = torch.tensor([-2.14688, 0.02048, 0.00149, 0.04100])
HPC3_RAW_STD = torch.tensor([2.23779, 0.05145, 0.73825, 0.85236])
HPC3_TANH_MEAN = torch.tensor([-0.80254, 0.02048, 0.00149, 0.04100])
HPC3_TANH_STD = torch.tensor([0.39778, 0.05145, 0.73825, 0.85236])

# Known strictly held-out runs (HPC3 val/test) inside `data/mini`, covering all 5 directories.
MINI_HELDOUT = {
    "PoolBoiling-Saturated-FC72-2D/Twall_90",
    "PoolBoiling-Saturated-FC72-2D/Twall_94",
    "PoolBoiling-Saturated-LN2-2D/Twall_-176",
    "PoolBoiling-Saturated-R515B-2D/Twall_18",
    "PoolBoiling-Subcooled-FC72-2D/Twall_98",
    "PoolBoiling-Subcooled-LN2-2D/Twall_-166",
}


@dataclass(frozen=True)
class ModelSpec:
    key: str
    label: str
    color: str
    marker: str
    cls: type[Autoencoder]
    kwargs: dict
    ckpt: str | None = None
    dfun_transform: str | None = None
    npz_hpc3: str | None = None


REGISTRY: dict[str, ModelSpec] = {
    "downsample": ModelSpec(
        key="downsample",
        label="Downsample (64×)",
        color="#7a848d",
        marker="s",
        cls=Downsample,
        kwargs={"factor": 8},
    ),
    "pod": ModelSpec(
        key="pod",
        label="POD (64×)",
        color="#3b7ea1",
        marker="^",
        cls=POD,
        kwargs={"rank": 1024, "snapshots": 4096},
        npz_hpc3="outputs/latents_hpc3/pod-59541968-e2/latents.npz",
    ),
    "convae": ModelSpec(
        key="convae",
        label="ConvAE (64×, raw)",
        color="#d97724",
        marker="o",
        cls=ConvAE,
        kwargs={},
        ckpt="outputs/ckpts_hpc3/convae.ckpt",
        npz_hpc3="outputs/latents_hpc3/conv_ae_ratio-59628706-L3-s0/latents.npz",
    ),
    "vits_vrmse": ModelSpec(
        key="vits_vrmse",
        label="ViT-S VRMSECombo (64×)",
        color="#1b7f5c",
        marker="D",
        cls=ViTAE,
        kwargs={"patch_size": 16, "latent_channels": 16, "dim": 384, "depth": 6, "heads": 6},
        ckpt="outputs/ckpts_hpc3/vits_p16_vrmse.ckpt",
        dfun_transform="tanh:0.5",
    ),
}


def load_run_splits(data_dir: str, burn_in: int) -> tuple[list[Run], list[Run], bool]:
    """Return (train_runs, eval_runs, is_subset). Uses full test split when available."""
    runs = find_runs([data_dir])
    splits = split_runs(runs, every=5)
    if splits["test"]:
        return splits["train"], splits["test"], False
    # Local `data/mini`: use the 6 strictly held-out HPC3 val/test runs across all 5 directories.
    eval_runs = [r for r in runs if r.id in MINI_HELDOUT]
    train_runs = [r for r in runs if r.id not in MINI_HELDOUT]
    if not eval_runs:
        eval_runs, train_runs = splits["val"], splits["train"]
    return train_runs, eval_runs, True


def sample_run_frames(runs: list[Run], burn_in: int, stride: int,
                      max_frames: int | None = None) -> tuple[torch.Tensor, np.ndarray, np.ndarray]:
    """Load physical run-unit frames (N, 4, H, W) — temperature rescaled to [0, 1], raw dfun."""
    ds = FrameDataset(runs, FIELDS, burn_in=burn_in, mean=0.0, std=1.0, stride=stride)
    indices = (np.linspace(0, len(ds) - 1, max_frames, dtype=int)
               if max_frames is not None and len(ds) > max_frames else np.arange(len(ds)))
    xs, run_ids, ts = [], [], []
    for idx in indices:
        item = ds[int(idx)]
        xs.append(item["x"])
        run_ids.append(item["run"])
        ts.append(int(item["t"]))
    return torch.stack(xs), np.asarray(run_ids), np.asarray(ts, dtype=np.int64)


def sample_contiguous_segments(runs: list[Run], burn_in: int,
                               seg_len: int = 256) -> torch.Tensor:
    """Load one contiguous (seg_len, 4, H, W) trajectory segment per run -> (R, T, 4, H, W)."""
    segs = []
    for run in runs:
        ds = FrameDataset([run], FIELDS, burn_in=burn_in, mean=0.0, std=1.0, stride=1)
        start = max(0, (len(ds) - seg_len) // 2)
        end = min(len(ds), start + seg_len)
        segs.append(torch.stack([ds[i]["x"] for i in range(start, end)]))
    min_t = min(s.shape[0] for s in segs)
    return torch.stack([s[:min_t] for s in segs])


def norm_stats(train_runs: list[Run], burn_in: int, dfun_transform: str | None,
               use_hpc3_stats: bool) -> tuple[torch.Tensor, torch.Tensor]:
    if use_hpc3_stats:
        return ((HPC3_TANH_MEAN.clone(), HPC3_TANH_STD.clone()) if dfun_transform == "tanh:0.5"
                else (HPC3_RAW_MEAN.clone(), HPC3_RAW_STD.clone()))
    dm = BubbleMLData([str(train_runs[0].path.parent.parent)], burn_in=burn_in,
                      dfun_transform=dfun_transform)
    return dm._stats(train_runs)


def build_model(spec: ModelSpec, train_runs: list[Run], burn_in: int, mean: torch.Tensor,
                std: torch.Tensor, is_subset: bool, device: str) -> Autoencoder:
    kwargs = dict(spec.kwargs)
    if spec.cls is POD and not is_subset:
        kwargs["snapshots"] = 8192
    model = spec.cls(**kwargs)
    if spec.ckpt is not None:
        ck = torch.load(spec.ckpt, map_location="cpu", weights_only=False)
        state = {k.removeprefix("model."): v for k, v in ck["state_dict"].items()
                 if k.startswith("model.")}
        model.load_state_dict(state)
    elif spec.cls is POD:
        train_ds = FrameDataset(train_runs, FIELDS, burn_in=burn_in, mean=mean, std=std,
                                dfun_transform=spec.dfun_transform)
        x = BubbleMLData._spaced(train_ds, model.snapshots)
        model.shape = x.shape[1:]
        xf = x.flatten(1).to(device)
        mu = xf.mean(0)
        xc = xf - mu
        # Exact top-rank right singular vectors via n x n Gram matrix (orders of magnitude faster).
        gram = (xc @ xc.T).double()
        evals, evecs = torch.linalg.eigh(gram)
        top_vals = evals[-model.rank:].flip(0).clamp(min=1e-12)
        top_vecs = evecs[:, -model.rank:].flip(1).to(xc.dtype)
        modes = (top_vecs.T @ xc) / top_vals.sqrt().to(xc.dtype)[:, None]
        # Re-orthonormalize numerically via QR just in case of small trailing eigenvalues.
        modes = torch.linalg.qr(modes.T, mode="reduced").Q.T
        model.mean = mu.cpu()
        model.modes = modes.cpu()
    return model.to(device).eval()


def make_io_adapters(model: Autoencoder, dfun_transform: str | None, mean: torch.Tensor,
                     std: torch.Tensor):
    """Wrap any Autoencoder so encode/decode speak uniform physical run-unit frames."""
    m_col = mean[None, :, None, None]
    s_col = std[None, :, None, None]

    def encode_phys(x_phys: torch.Tensor) -> torch.Tensor:
        x = x_phys.clone()
        if dfun_transform == "tanh:0.5":
            x[:, 0] = torch.tanh(x[:, 0] / 0.5)
        x_norm = (x - m_col.to(x)) / s_col.to(x)
        return model.encode(x_norm)

    def decode_phys(z: torch.Tensor) -> torch.Tensor:
        xhat_norm = model.decode(z)
        return xhat_norm * s_col.to(xhat_norm) + m_col.to(xhat_norm)

    return encode_phys, decode_phys


def evaluate_raw_physics(x_cloud: torch.Tensor, run_cloud: np.ndarray, t_cloud: np.ndarray,
                         x_probe: torch.Tensor, x_seq: torch.Tensor, device: str) -> dict:
    """Ground-truth physical manifold M_X anchor (standardized [phase, theta, u, v])."""
    m_col = HPC3_TANH_MEAN[None, :, None, None]
    s_col = HPC3_TANH_STD[None, :, None, None]

    def enc_raw(x_phys: torch.Tensor) -> torch.Tensor:
        return (unify_physical(x_phys, dfun_is_phase=False) - m_col.to(x_phys)) / s_col.to(x_phys)

    def dec_raw(z_norm: torch.Tensor) -> torch.Tensor:
        return z_norm * s_col.to(z_norm) + m_col.to(z_norm)

    x_std_cloud = enc_raw(x_cloud).flatten(1)
    _, raw_std = fit_latent_stats(x_std_cloud)
    idx = np.linspace(0, len(x_std_cloud) - 1, min(1536, len(x_std_cloud)), dtype=int)
    man = manifold_metrics(x_std_cloud[idx], run=run_cloud[idx], t=t_cloud[idx], device=device)
    spec = spectral_sensitivity(enc_raw, x_probe, device=device)
    spec["eta_by_k"] = {str(k): v for k, v in spec["eta_by_k"].items()}

    r_runs, t_len = x_seq.shape[:2]
    z_seq_raw = enc_raw(x_seq.flatten(0, 1)).unflatten(0, (r_runs, t_len))
    temp = temporal_continuity(
        z_seq_raw, z_std=raw_std, x_seq=x_seq, decode_phys=dec_raw,
        dfun_is_phase=True, z_shape=tuple(z_seq_raw.shape[2:]), device=device,
    )
    sh = shift_sensitivity(enc_raw, x_probe, z_std=raw_std, device=device)
    temp_keys = ("step_dist", "turn_cos", "accel_ratio",
                 "interp_vrmse", "interp_excess", "interp_iou")
    for k in temp_keys:
        if k in temp:
            temp[k] = {str(kk): vv for kk, vv in temp[k].items()}
    sh["shift_by_px"] = {str(kk): vv for kk, vv in sh["shift_by_px"].items()}
    return {"label": "Raw physics M_X", "manifold": man, "spectral": spec,
            "temporal": temp, "shift": sh}


def plot_summary(results: dict, out_path: str) -> None:
    ink, muted, grid_c, bg = "#1c1f24", "#5c6470", "#e2e5ea", "#ffffff"
    plt.rcParams.update({"font.size": 9.2, "text.color": ink, "axes.labelcolor": ink,
                         "xtick.color": muted, "ytick.color": muted})

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.1), facecolor=bg, layout="constrained")
    models = results["models"]
    raw = results["raw_physics"]
    keys = list(models.keys())

    # Panel (a): Manifold folding — TwoNN ID vs RankMe effective rank (log-log or grouped bars)
    ax = axes[0]
    ax.set_facecolor(bg)
    x_pos = np.arange(len(keys))
    ids = [models[k]["manifold"]["twonn_id"] for k in keys]
    ranks = [models[k]["manifold"]["rankme"] for k in keys]
    folds = [models[k]["manifold"]["folding_ratio"] for k in keys]
    colors = [REGISTRY[k].color for k in keys]
    short_labels = ["Downsample", "POD", "ConvAE", "ViT-S\nVRMSE"]
    labels = [short_labels[i] if i < len(short_labels) else k for i, k in enumerate(keys)]

    w = 0.36
    b1 = ax.bar(x_pos - w / 2, ids, width=w, color=colors, alpha=0.92, label="TwoNN ID $\\hat{d}_Z$")
    b2 = ax.bar(x_pos + w / 2, ranks, width=w, color=colors, alpha=0.38, edgecolor=colors,
                linewidth=1.2, hatch="///", label="RankMe $r_{\\mathrm{eff}}$")
    ax.axhline(raw["manifold"]["twonn_id"], color=ink, ls=":", lw=1.0, alpha=0.75)
    ax.text(-0.44, raw["manifold"]["twonn_id"] * 1.10,
            f"Raw $\\hat{{d}}_X$={raw['manifold']['twonn_id']:.1f}",
            ha="left", va="bottom", fontsize=7.5, color=ink,
            bbox={"facecolor": bg, "edgecolor": "none", "pad": 1.0, "alpha": 0.85})
    ax.set_yscale("log")
    ax.set_ylim(3, max(max(ranks) * 4.8, 2800))
    for i, (r1, r2, fr) in enumerate(zip(b1, b2, folds)):
        ax.text(r1.get_x() + r1.get_width() / 2, r1.get_height() * 1.10, f"{ids[i]:.1f}",
                ha="center", va="bottom", fontsize=7.5, color=ink)
        ax.text(r2.get_x() + r2.get_width() / 2, r2.get_height() * 1.10, f"{ranks[i]:.0f}",
                ha="center", va="bottom", fontsize=7.5, color=ink)
        ax.text(x_pos[i], max(ids[i], ranks[i]) * 1.65, f"fold {fr:.1f}×",
                ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=colors[i])
    ax.set_xticks(x_pos, labels, fontsize=8.4)
    ax.set_ylabel("Dimension (log scale)")
    ax.set_title("(a) Manifold ID vs. Linear Rank (Folding)", fontsize=9.6, fontweight="bold")
    ax.grid(axis="y", color=grid_c, lw=0.6)
    ax.legend(frameon=False, fontsize=7.6, loc="upper left", ncol=2, columnspacing=1.0)

    # Panel (b): Encoder Input-Output Spectral Sensitivity eta(k)
    ax = axes[1]
    ax.set_facecolor(bg)
    ks = [int(k) for k in DEFAULT_KS]
    raw_eta = [raw["spectral"]["eta_by_k"][str(k)] for k in ks]
    ax.plot(ks, raw_eta, color=ink, ls="--", lw=1.4, label="Raw physics $\\eta_X(k)$", zorder=2)
    for k in keys:
        spec = REGISTRY[k]
        ys = [models[k]["spectral"]["eta_by_k"][str(kk)] for kk in ks]
        ax.plot(ks, ys, color=spec.color, marker=spec.marker, ms=4.8, lw=1.8,
                label=f"{spec.label} ($\\eta_{{16}}$={models[k]['spectral']['eta_k16']:.3f})")
    for kb, bname in [(4, "low|mid"), (16, "mid|high")]:
        ax.axvline(kb, color=muted, ls=":", lw=0.9, alpha=0.7)
        ax.text(kb * 1.05, 0.94, bname, fontsize=7.2, color=muted, va="top",
                transform=ax.get_xaxis_transform())
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks([2, 4, 8, 16, 32, 64], ["2", "4", "8", "16", "32", "64"])
    ax.set_ylim(1e-4, 1.3)
    ax.set_xlabel("Physical low-pass cutoff wavenumber $k$")
    ax.set_ylabel("Latent shift energy $\\eta(k)$")
    ax.set_title("(b) Encoder Spectral Sensitivity $\\eta(k)$", fontsize=9.6, fontweight="bold")
    ax.grid(True, which="major", color=grid_c, lw=0.6)
    ax.legend(frameon=False, fontsize=7.3, loc="lower left")

    # Panel (c): Decoder Off-Manifold Noise Robustness + gamma_perp
    ax = axes[2]
    ax.set_facecolor(bg)
    sigs = list(DEFAULT_SIGMAS)
    for k in keys:
        spec = REGISTRY[k]
        rob = models[k]["decoder"]
        ys = [rob["noise_vrmse_gt"][str(s)] for s in sigs]
        ax.plot(sigs, ys, color=spec.color, marker=spec.marker, ms=4.8, lw=1.8,
                label=f"{spec.label} ($\\gamma_\\perp$={rob['gamma_perp']:.2f})")
    ax.set_xlabel("Isotropic latent noise level $\\sigma$ (VP schedule)")
    ax.set_ylabel("Decoded physical 4-field VRMSE $\\downarrow$")
    ax.set_title("(c) Decoder Noise Robustness & $\\gamma_\\perp$", fontsize=9.6, fontweight="bold")
    ax.set_xlim(-0.015, max(sigs) + 0.02)
    ax.set_ylim(bottom=0.0)
    ax.grid(True, color=grid_c, lw=0.6)
    ax.legend(frameon=False, fontsize=7.4, loc="upper left")

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"\nSaved figure -> {out_path}")


def plot_naive(results: dict, out_path: str) -> None:
    ink, muted, grid_c, bg = "#1c1f24", "#5c6470", "#e2e5ea", "#ffffff"
    plt.rcParams.update({"font.size": 9.2, "text.color": ink, "axes.labelcolor": ink,
                         "xtick.color": muted, "ytick.color": muted})

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.0), facecolor=bg, layout="constrained")
    models = results["models"]
    raw = results["raw_physics"]
    keys = list(models.keys())
    dts = [int(d) for d in DEFAULT_DTS]

    # Panel (a): Normalized temporal step distance delta(dt)
    ax = axes[0]
    ax.set_facecolor(bg)
    ax.plot(dts, [raw["temporal"]["step_dist"][str(d)] for d in dts], color=ink, ls="--", lw=1.4,
            label=f"Raw physics ($\\delta_1$={raw['temporal']['step_dt1']:.3f})")
    for k in keys:
        spec = REGISTRY[k]
        t_res = models[k]["temporal"]
        ax.plot(dts, [t_res["step_dist"][str(d)] for d in dts], color=spec.color,
                marker=spec.marker, ms=4.8, lw=1.8,
                label=f"{spec.label} ($\\delta_1$={t_res['step_dt1']:.3f})")
    ax.set_xscale("log", base=2)
    ax.set_xticks(dts, [str(d) for d in dts])
    ax.set_xlabel("Frame lag $\\Delta t$")
    ax.set_ylabel("Normalized step $\\delta(\\Delta t)$  (1.0 = random)")
    ax.set_title("(a) Consecutive-Frame Latent Jump $\\delta(\\Delta t)$", fontsize=9.5,
                 fontweight="bold")
    ax.grid(True, color=grid_c, lw=0.6)
    ax.legend(frameon=False, fontsize=7.3, loc="upper left")

    # Panel (b): Step-to-step turning cosine (trajectory straightness)
    ax = axes[1]
    ax.set_facecolor(bg)
    ax.plot(dts, [raw["temporal"]["turn_cos"][str(d)] for d in dts], color=ink, ls="--", lw=1.4,
            label=f"Raw physics ($c_1$={raw['temporal']['turn_cos_dt1']:.2f})")
    for k in keys:
        spec = REGISTRY[k]
        t_res = models[k]["temporal"]
        ax.plot(dts, [t_res["turn_cos"][str(d)] for d in dts], color=spec.color,
                marker=spec.marker, ms=4.8, lw=1.8,
                label=f"{spec.label} ($c_1$={t_res['turn_cos_dt1']:.2f})")
    ax.axhline(0.0, color=muted, ls=":", lw=0.8)
    ax.axhline(-0.5, color=muted, ls="-.", lw=0.8, alpha=0.65)
    ax.text(dts[0] * 1.03, -0.47, "i.i.d. limit (−0.5)", fontsize=7.0, color=muted, va="bottom")
    ax.set_xscale("log", base=2)
    ax.set_xticks(dts, [str(d) for d in dts])
    ax.set_ylim(-0.56, 1.02)
    ax.set_xlabel("Frame lag $\\Delta t$")
    ax.set_ylabel("Step cosine $\\cos\\angle(\\Delta z_{t}, \\Delta z_{t+\\Delta t})$  $\\uparrow$")
    ax.set_title("(b) Trajectory Straightness (1 = Straight, −0.5 = i.i.d.)", fontsize=9.4,
                 fontweight="bold")
    ax.grid(True, color=grid_c, lw=0.6)
    ax.legend(frameon=False, fontsize=7.3, loc="upper right")

    # Panel (c): Spatial shift sensitivity delta_shift(s) (tests patch-boundary jump)
    ax = axes[2]
    ax.set_facecolor(bg)
    shifts = [int(s) for s in DEFAULT_SHIFTS]
    ax.plot(shifts, [raw["shift"]["shift_by_px"][str(s)] for s in shifts], color=ink, ls="--",
            lw=1.4, label=f"Raw physics (1px={raw['shift']['shift_1px']:.3f})")
    for k in keys:
        spec = REGISTRY[k]
        s_res = models[k]["shift"]
        ax.plot(shifts, [s_res["shift_by_px"][str(s)] for s in shifts], color=spec.color,
                marker=spec.marker, ms=4.8, lw=1.8,
                label=f"{spec.label} (1px={s_res['shift_1px']:.3f})")
    ax.set_xticks(shifts, [f"{s} px" for s in shifts])
    ax.set_xlabel("Horizontal input shift $s$")
    ax.set_ylabel("Normalized latent jump $\\delta_{\\mathrm{shift}}(s)$")
    ax.set_title("(c) Tiny-Shift Sensitivity (Patch-Boundary Test)", fontsize=9.5, fontweight="bold")
    ax.set_ylim(bottom=0.0)
    ax.grid(True, color=grid_c, lw=0.6)
    ax.legend(frameon=False, fontsize=7.3, loc="upper left")

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"Saved naive-continuity figure -> {out_path}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", default="data/mini")
    p.add_argument("--models", nargs="+", default=["downsample", "pod", "convae", "vits_vrmse"],
                   choices=list(REGISTRY.keys()))
    p.add_argument("--burn-in", type=int, default=100)
    p.add_argument("--cloud-stride", type=int, default=8,
                   help="Frame stride for latent cloud (matches predict_stride=8)")
    p.add_argument("--n-probe", type=int, default=256,
                   help="Number of held-out frames for encoder/decoder I/O perturbations")
    p.add_argument("--out-json", default="outputs/complexity_results.json")
    p.add_argument("--out-fig", default="figures/complexity.png")
    p.add_argument("--out-naive-fig", default="figures/complexity_naive.png")
    p.add_argument("--from-json", default=None,
                   help="Replot directly from an existing JSON file without re-running models")
    args = p.parse_args()

    if args.from_json:
        loaded = json.loads(Path(args.from_json).read_text())
        plot_summary(loaded, args.out_fig)
        if "temporal" in loaded.get("raw_physics", {}):
            plot_naive(loaded, args.out_naive_fig)
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_runs, eval_runs, is_subset = load_run_splits(args.data_dir, args.burn_in)
    print(f"Device: {device} | data_dir={args.data_dir} | train_runs={len(train_runs)} "
          f"| eval_runs={len(eval_runs)} | subset_mode={is_subset}")

    # Load strided held-out frames + contiguous trajectory segments once (shared across all models)
    x_eval, run_eval, t_eval = sample_run_frames(eval_runs, args.burn_in, stride=args.cloud_stride)
    x_train_ref, _, _ = sample_run_frames(train_runs, args.burn_in, stride=args.cloud_stride,
                                          max_frames=2048)
    x_seq = sample_contiguous_segments(eval_runs, args.burn_in, seg_len=256)
    probe_idx = np.linspace(0, len(x_eval) - 1, min(args.n_probe, len(x_eval)), dtype=int)
    x_probe, run_probe, t_probe = x_eval[probe_idx], run_eval[probe_idx], t_eval[probe_idx]
    print(f"Frames: train_ref={len(x_train_ref)}, eval_cloud={len(x_eval)}, "
          f"io_probe={len(x_probe)}, seq={tuple(x_seq.shape[:2])}")

    raw_res = evaluate_raw_physics(x_eval, run_eval, t_eval, x_probe, x_seq, device=device)

    results = {
        "meta": {"data_dir": args.data_dir, "n_train_runs": len(train_runs),
                 "n_eval_runs": len(eval_runs), "n_eval_cloud": len(x_eval),
                 "n_probe": len(x_probe), "subset_mode": is_subset},
        "raw_physics": raw_res,
        "models": {},
        "hpc3_npz_crosscheck": {},
    }

    for key in args.models:
        spec = REGISTRY[key]
        print(f"\n--- Evaluating {spec.label} ---")
        mean, std = norm_stats(train_runs, args.burn_in, spec.dfun_transform, is_subset)
        model = build_model(spec, train_runs, args.burn_in, mean, std, is_subset, device)
        enc_phys, dec_phys = make_io_adapters(model, spec.dfun_transform, mean, std)

        # Encode train reference + held-out cloud + contiguous trajectories in batches
        with torch.no_grad():
            z_ref = torch.cat([enc_phys(x_train_ref[i:i + 32].to(device)).flatten(1).cpu()
                               for i in range(0, len(x_train_ref), 32)])
            z_cloud = torch.cat([enc_phys(x_eval[i:i + 32].to(device)).flatten(1).cpu()
                                 for i in range(0, len(x_eval), 32)])
            x_seq_flat = x_seq.flatten(0, 1)
            z_seq_list = [enc_phys(x_seq_flat[i:i + 32].to(device)).cpu()
                          for i in range(0, len(x_seq_flat), 32)]
            z_seq = torch.cat(z_seq_list).unflatten(0, x_seq.shape[:2])
        z_shape = tuple(z_seq.shape[2:])
        z_mean, z_std = fit_latent_stats(z_ref)

        man = manifold_metrics(z_cloud, z_ref=z_ref, run=run_eval, t=t_eval, device=device)
        spec_res = spectral_sensitivity(enc_phys, x_probe, device=device)
        dec_res = decoder_robustness(
            enc_phys, dec_phys, x_probe,
            dfun_is_phase=(spec.dfun_transform == "tanh:0.5"),
            z_mean=z_mean, z_std=z_std, z_cloud=z_cloud,
            cloud_run=run_eval, cloud_t=t_eval,
            probe_run=run_probe, probe_t=t_probe,
            device=device,
        )
        temp_res = temporal_continuity(
            z_seq, z_std=z_std, x_seq=x_seq, decode_phys=dec_phys,
            dfun_is_phase=(spec.dfun_transform == "tanh:0.5"), z_shape=z_shape, device=device,
        )
        shift_res = shift_sensitivity(enc_phys, x_probe, z_std=z_std, device=device)
        # Stringify dict keys for JSON
        spec_res["eta_by_k"] = {str(k): v for k, v in spec_res["eta_by_k"].items()}
        for ck in ("noise_vrmse_gt", "noise_vrmse_shift", "noise_vapor_iou", "noise_fields_gt"):
            dec_res[ck] = {str(k): v for k, v in dec_res[ck].items()}
        temp_keys = ("step_dist", "turn_cos", "accel_ratio",
                     "interp_vrmse", "interp_excess", "interp_iou")
        for tk in temp_keys:
            if tk in temp_res:
                temp_res[tk] = {str(k): v for k, v in temp_res[tk].items()}
        shift_res["shift_by_px"] = {str(k): v for k, v in shift_res["shift_by_px"].items()}

        results["models"][key] = {"label": spec.label, "manifold": man,
                                  "spectral": spec_res, "decoder": dec_res,
                                  "temporal": temp_res, "shift": shift_res}

        if spec.npz_hpc3 and Path(spec.npz_hpc3).exists():
            results["hpc3_npz_crosscheck"][key] = evaluate_npz(spec.npz_hpc3)

    # Pretty console summary
    hdr = (f"{'Model':24s} | {'TwoNN':>6s} {'RankMe':>6s} {'Fold':>6s} {'sW2':>6s} {'Kurt':>6s} | "
           f"{'eta4':>6s} {'eta16':>6s} | {'V(0)':>6s} {'V(.1)':>6s} {'dV(.1)':>6s} "
           f"{'IoU0':>5s} {'IoU.1':>5s} {'S_tan':>6s} {'S_nrm':>6s} {'g_prp':>6s}")
    print("\n" + "=" * len(hdr))
    print(hdr)
    print("-" * len(hdr))
    rm, rs = raw_res["manifold"], raw_res["spectral"]
    print(f"{'Raw physics M_X':24s} | {rm['twonn_id']:6.2f} {rm['rankme']:6.1f} "
          f"{rm['folding_ratio']:6.1f} {rm['sliced_w2']:6.3f} {rm['excess_kurtosis']:6.2f} | "
          f"{rs['eta_k4']:6.3f} {rs['eta_k16']:6.4f} | {'—':>6s} {'—':>6s} {'—':>6s} "
          f"{'—':>5s} {'—':>5s} {'—':>6s} {'—':>6s} {'—':>6s}")
    for k in args.models:
        r = results["models"][k]
        m, s, d = r["manifold"], r["spectral"], r["decoder"]
        print(f"{r['label']:24s} | {m['twonn_id']:6.2f} {m['rankme']:6.1f} "
              f"{m['folding_ratio']:6.1f} {m['sliced_w2']:6.3f} {m['excess_kurtosis']:6.2f} | "
              f"{s['eta_k4']:6.3f} {s['eta_k16']:6.4f} | {d['clean_vrmse']:6.3f} "
              f"{d['noise_vrmse_010']:6.3f} {d['noise_shift_010']:6.3f} "
              f"{d['clean_vapor_iou']:5.3f} {d['noise_iou_010']:5.3f} "
              f"{d['s_tan']:6.2f} {d['s_norm']:6.2f} {d['gamma_perp']:6.3f}")
    print("=" * len(hdr))

    nhdr = (f"{'Model':24s} | {'d(1)':>6s} {'d(8)':>6s} {'cos1':>6s} {'cos4':>6s} {'acc1':>6s} "
            f"{'lipCV':>6s} {'p95/50':>6s} | {'mid4':>6s} {'+ex4':>6s} {'mid8':>6s} {'+ex8':>6s} | "
            f"{'sh1px':>6s} {'sh4px':>6s}")
    print("\nNaive physics-continuity & spatial-shift checks:")
    print("=" * len(nhdr))
    print(nhdr)
    print("-" * len(nhdr))
    rt, rsh = raw_res["temporal"], raw_res["shift"]
    print(f"{'Raw physics M_X':24s} | {rt['step_dt1']:6.3f} {rt['step_dt8']:6.3f} "
          f"{rt['turn_cos_dt1']:6.3f} {rt['turn_cos_dt4']:6.3f} {rt['accel_dt1']:6.3f} "
          f"{rt['lip_cv_dt1']:6.3f} {rt['lip_p95_p50_dt1']:6.2f} | "
          f"{rt['interp_vrmse_dt4']:6.3f} {rt['interp_excess_dt4']:6.3f} "
          f"{rt['interp_vrmse_dt8']:6.3f} {rt['interp_excess_dt8']:6.3f} | "
          f"{rsh['shift_1px']:6.3f} {rsh['shift_4px']:6.3f}")
    for k in args.models:
        r = results["models"][k]
        t_r, sh_r = r["temporal"], r["shift"]
        print(f"{r['label']:24s} | {t_r['step_dt1']:6.3f} {t_r['step_dt8']:6.3f} "
              f"{t_r['turn_cos_dt1']:6.3f} {t_r['turn_cos_dt4']:6.3f} {t_r['accel_dt1']:6.3f} "
              f"{t_r['lip_cv_dt1']:6.3f} {t_r['lip_p95_p50_dt1']:6.2f} | "
              f"{t_r['interp_vrmse_dt4']:6.3f} {t_r['interp_excess_dt4']:6.3f} "
              f"{t_r['interp_vrmse_dt8']:6.3f} {t_r['interp_excess_dt8']:6.3f} | "
              f"{sh_r['shift_1px']:6.3f} {sh_r['shift_4px']:6.3f}")
    print("=" * len(nhdr))

    if results["hpc3_npz_crosscheck"]:
        print("\nFull 94-run HPC3 latents.npz cross-check (18 test runs, 4,115 frames):")
        for k, m in results["hpc3_npz_crosscheck"].items():
            print(f"  {REGISTRY[k].label:24s} TwoNN={m['twonn_id']:6.2f}  "
                  f"RankMe={m['rankme']:6.1f}  Fold={m['folding_ratio']:5.1f}  "
                  f"sW2={m['sliced_w2']:6.3f}  Kurt={m['excess_kurtosis']:6.2f}")

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(results, indent=2))
    print(f"\nSaved JSON -> {args.out_json}")
    plot_summary(results, args.out_fig)
    plot_naive(results, args.out_naive_fig)


if __name__ == "__main__":
    main()
