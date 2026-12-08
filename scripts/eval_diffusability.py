"""Stage 3 compression-ratio sweep & empirical diffusability evaluation.

Evaluates each autoencoder on:
  1. Paired test reconstruction in unified physical space [tanh(dfun/0.5), theta, u, v]
  2. Architecture-agnostic black-box complexity proxies (`bubblelat.complexity`)
  3. Empirical diffusability via a matched-budget 64-token conditional Flow Matching DiT
     (`bubblelat.diffusion`), comparing decoded real test latents (decoder floor) against
     conditionally generated latents on held-out test runs.

Works locally on `data/mini` and on the full 94-run HPC3 cache (`/pub/caoy44/bubblelat_cache_128`).
Supports per-model output JSONs for parallel Slurm array execution plus `--merge-dir` plotting.

Examples:
    # Fast local smoke test on RTX 3080
    uv run python scripts/eval_diffusability.py --models vits_r64 convae_r64 --dit-steps 2000

    # One model per Slurm array task on HPC3
    uv run python scripts/eval_diffusability.py --data-dir "$TMPDIR/cache" \
        --models vits_r64 --out-dir outputs/diffusability

    # Merge all per-model JSONs and generate summary plots
    uv run python scripts/eval_diffusability.py --merge-dir outputs/diffusability
"""

import argparse
import glob
import json
import time
from dataclasses import dataclass, replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import spearmanr

from bubblelat.complexity import (
    DEFAULT_DTS,
    DEFAULT_KS,
    DEFAULT_SIGMAS,
    decoder_robustness,
    fit_latent_stats,
    manifold_metrics,
    spectral_sensitivity,
    temporal_continuity,
    unify_physical,
)
from bubblelat.data import FIELDS, BubbleMLData, FrameDataset, Run, find_runs, split_runs
from bubblelat.diffusion import (
    FlowTrainConfig,
    decode_batched,
    evaluate_generation,
    sample_flow_matching,
    train_flow_matching,
)
from bubblelat.metrics import field_errors, vapor_errors
from bubblelat.models import POD, Autoencoder, ConvAE, Downsample, ViTAE, ViTVAE

# Exact HPC3 56-train-run per-field normalization stats (used when evaluating HPC3 checkpoints
# on `data/mini` so input normalization matches training identically).
HPC3_RAW_MEAN = torch.tensor([-2.14688, 0.02048, 0.00149, 0.04100])
HPC3_RAW_STD = torch.tensor([2.23779, 0.05145, 0.73825, 0.85236])
HPC3_TANH_MEAN = torch.tensor([-0.80254, 0.02048, 0.00149, 0.04100])
HPC3_TANH_STD = torch.tensor([0.39778, 0.05145, 0.73825, 0.85236])

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.5,
    "legend.fontsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
})


@dataclass(frozen=True)
class ModelSpec:
    key: str
    label: str
    family: str            # "vits_ratio" or "baseline_64x"
    ratio: int             # nominal compression ratio (512, 256, ..., 8)
    latent_dim: int
    cls: type[Autoencoder]
    kwargs: dict
    ckpt_globs: tuple[str, ...] = ()
    dfun_transform: str | None = None
    color: str = "#1b7f5c"
    marker: str = "o"


def _vits_spec(c_z: int, ratio: int, run_tag: str, color: str,
               extra_globs: tuple[str, ...] = ()) -> ModelSpec:
    return ModelSpec(
        key=f"vits_r{ratio}",
        label=f"ViT-S {ratio}× (C={c_z})",
        family="vits_ratio",
        ratio=ratio,
        latent_dim=64 * c_z,
        cls=ViTAE,
        kwargs={"patch_size": 16, "latent_channels": c_z, "dim": 384, "depth": 6, "heads": 6},
        ckpt_globs=(f"outputs/bubblelat/*-{run_tag}/checkpoints/last.ckpt", *extra_globs),
        dfun_transform="tanh:0.5",
        color=color,
        marker="o",
    )


REGISTRY: dict[str, ModelSpec] = {
    "vits_r512": _vits_spec(2, 512, "c2_r512-s0", "#0b3c5d"),
    "vits_r256": _vits_spec(4, 256, "c4_r256-s0", "#1d5b79"),
    "vits_r128": _vits_spec(8, 128, "c8_r128-s0", "#227c70"),
    "vits_r64": _vits_spec(
        16, 64, "vits_p16_vrmse-s0", "#1b7f5c",
        extra_globs=("outputs/ckpts_hpc3/vits_p16_vrmse.ckpt",),
    ),
    "vits_r32": _vits_spec(32, 32, "c32_r32-s0", "#4f9d69"),
    "vits_r16": _vits_spec(64, 16, "c64_r16-s0", "#95b46a"),
    "vits_r8": _vits_spec(128, 8, "c128_r8-s0", "#d9a036"),
    "downsample_r64": ModelSpec(
        key="downsample_r64",
        label="Downsample 64×",
        family="baseline_64x",
        ratio=64,
        latent_dim=1024,
        cls=Downsample,
        kwargs={"factor": 8},
        color="#7a848d",
        marker="s",
    ),
    "pod_r64": ModelSpec(
        key="pod_r64",
        label="POD 64×",
        family="baseline_64x",
        ratio=64,
        latent_dim=1024,
        cls=POD,
        kwargs={"rank": 1024, "snapshots": 4096},
        color="#3b7ea1",
        marker="^",
    ),
    "convae_r64": ModelSpec(
        key="convae_r64",
        label="ConvAE 64×",
        family="baseline_64x",
        ratio=64,
        latent_dim=1024,
        cls=ConvAE,
        kwargs={},
        ckpt_globs=(
            "outputs/bubblelat/conv_ae_ratio-*-L3-s0/checkpoints/last.ckpt",
            "outputs/ckpts_hpc3/convae.ckpt",
        ),
        color="#d97724",
        marker="D",
    ),
    "vitvae_b01_r64": ModelSpec(
        key="vitvae_b01_r64",
        label="ViTVAE β=0.1 (64×)",
        family="baseline_64x",
        ratio=64,
        latent_dim=1024,
        cls=ViTVAE,
        kwargs={"patch_size": 8, "latent_channels": 4, "dim": 192, "depth": 4, "heads": 3},
        ckpt_globs=("outputs/bubblelat/vit_vae-*-b0.1-s0/checkpoints/last.ckpt",),
        color="#9b5de5",
        marker="P",
    ),
    "vitvae_b001_r64": ModelSpec(
        key="vitvae_b001_r64",
        label="ViTVAE β=0.01 (64×)",
        family="baseline_64x",
        ratio=64,
        latent_dim=1024,
        cls=ViTVAE,
        kwargs={"patch_size": 8, "latent_channels": 4, "dim": 192, "depth": 4, "heads": 3},
        ckpt_globs=("outputs/bubblelat/vit_vae-*-b0.01-s0/checkpoints/last.ckpt",),
        color="#c77dff",
        marker="X",
    ),
    "vits_grad_r64": ModelSpec(
        key="vits_grad_r64",
        label="ViT-S GradMSE 64×",
        family="baseline_64x",
        ratio=64,
        latent_dim=1024,
        cls=ViTAE,
        kwargs={"patch_size": 16, "latent_channels": 16, "dim": 384, "depth": 6, "heads": 6},
        ckpt_globs=(
            "outputs/bubblelat/vit_p16-*-vits_p16_grad-s0/checkpoints/last.ckpt",
            "outputs/ckpts_hpc3/vits_p16_grad.ckpt",
        ),
        dfun_transform="tanh:0.5",
        color="#e63946",
        marker="v",
    ),
    # Stage-3 follow-up: Asymmetric Heavy-Enc/Simple-Dec + RAE Noise + 10-D Fluid-Physics Conditioning
    "asym_r32": ModelSpec(
        key="asym_r32",
        label="Asym (B8/T2) 32×",
        family="asym_phys",
        ratio=32,
        latent_dim=2048,
        cls=ViTAE,
        kwargs={
            "patch_size": 16, "latent_channels": 32,
            "dim": 512, "depth": 8, "heads": 8,
            "dec_dim": 192, "dec_depth": 2, "dec_heads": 3,
        },
        ckpt_globs=("outputs/bubblelat/*-asym_r32-s0/checkpoints/last.ckpt",),
        dfun_transform="tanh:0.5",
        color="#2563eb",
        marker="s",
    ),
    "asym_r16": ModelSpec(
        key="asym_r16",
        label="Asym (B8/T2) 16×",
        family="asym_phys",
        ratio=16,
        latent_dim=4096,
        cls=ViTAE,
        kwargs={
            "patch_size": 16, "latent_channels": 64,
            "dim": 512, "depth": 8, "heads": 8,
            "dec_dim": 192, "dec_depth": 2, "dec_heads": 3,
        },
        ckpt_globs=("outputs/bubblelat/*-asym_r16-s0/checkpoints/last.ckpt",),
        dfun_transform="tanh:0.5",
        color="#2563eb",
        marker="s",
    ),
    "asym_noise_r32": ModelSpec(
        key="asym_noise_r32",
        label="Asym+Noise 32×",
        family="asym_phys",
        ratio=32,
        latent_dim=2048,
        cls=ViTAE,
        kwargs={
            "patch_size": 16, "latent_channels": 32,
            "dim": 512, "depth": 8, "heads": 8,
            "dec_dim": 192, "dec_depth": 2, "dec_heads": 3,
            "latent_noise": 0.08,
        },
        ckpt_globs=("outputs/bubblelat/*-asym_noise_r32-s0/checkpoints/last.ckpt",),
        dfun_transform="tanh:0.5",
        color="#7c3aed",
        marker="^",
    ),
    "asym_noise_r16": ModelSpec(
        key="asym_noise_r16",
        label="Asym+Noise 16×",
        family="asym_phys",
        ratio=16,
        latent_dim=4096,
        cls=ViTAE,
        kwargs={
            "patch_size": 16, "latent_channels": 64,
            "dim": 512, "depth": 8, "heads": 8,
            "dec_dim": 192, "dec_depth": 2, "dec_heads": 3,
            "latent_noise": 0.08,
        },
        ckpt_globs=("outputs/bubblelat/*-asym_noise_r16-s0/checkpoints/last.ckpt",),
        dfun_transform="tanh:0.5",
        color="#7c3aed",
        marker="^",
    ),
    "asym_noise_phys_r32": ModelSpec(
        key="asym_noise_phys_r32",
        label="Asym+Noise+Phys 32×",
        family="asym_phys",
        ratio=32,
        latent_dim=2048,
        cls=ViTAE,
        kwargs={
            "patch_size": 16, "latent_channels": 32,
            "dim": 512, "depth": 8, "heads": 8,
            "dec_dim": 192, "dec_depth": 2, "dec_heads": 3,
            "latent_noise": 0.08,
            "phys_cond": True,
        },
        ckpt_globs=("outputs/bubblelat/*-asym_noise_phys_r32-s0/checkpoints/last.ckpt",),
        dfun_transform="tanh:0.5",
        color="#dc2626",
        marker="*",
    ),
    "asym_noise_phys_r16": ModelSpec(
        key="asym_noise_phys_r16",
        label="Asym+Noise+Phys 16×",
        family="asym_phys",
        ratio=16,
        latent_dim=4096,
        cls=ViTAE,
        kwargs={
            "patch_size": 16, "latent_channels": 64,
            "dim": 512, "depth": 8, "heads": 8,
            "dec_dim": 192, "dec_depth": 2, "dec_heads": 3,
            "latent_noise": 0.08,
            "phys_cond": True,
        },
        ckpt_globs=("outputs/bubblelat/*-asym_noise_phys_r16-s0/checkpoints/last.ckpt",),
        dfun_transform="tanh:0.5",
        color="#dc2626",
        marker="*",
    ),
}

for ratio in (64, 32, 16):
    baseline = REGISTRY[f"vits_r{ratio}"]
    key = f"phys_r{ratio}"
    REGISTRY[key] = replace(
        baseline, key=key, label=f"ViT-S+Phys {ratio}×", family="asym_phys",
        kwargs={**baseline.kwargs, "phys_cond": True},
        ckpt_globs=(f"outputs/bubblelat/*-{key}-s0/checkpoints/last.ckpt",),
        color="#d97706", marker="D",
    )


DEFAULT_HPC3_MODELS = [
    "vits_r512", "vits_r256", "vits_r128", "vits_r64", "vits_r32", "vits_r16", "vits_r8",
    "vitvae_b01_r64", "convae_r64", "pod_r64", "downsample_r64",
]


def resolve_ckpt(spec: ModelSpec, ckpt_override: str | None = None) -> Path | None:
    if ckpt_override:
        p = Path(ckpt_override)
        if not p.exists():
            raise FileNotFoundError(f"Explicit checkpoint not found: {p}")
        return p
    if not spec.ckpt_globs:
        return None
    for pattern in spec.ckpt_globs:
        matches = sorted(glob.glob(pattern))
        if matches:
            return Path(matches[-1])
    raise FileNotFoundError(
        f"No checkpoint found for {spec.key}. Checked globs: {spec.ckpt_globs}"
    )


def load_run_splits(data_dir: str) -> tuple[list[Run], list[Run], bool]:
    """Return (train_runs, eval_runs, is_subset).

    Full HPC3 cache uses the official 56 train / 18 test runs (`every=5`). On local `data/mini`
    (2 runs per directory, where `test` is empty), falls back to `train` (5 runs, 1 per regime)
    vs. `val` (5 runs, 1 per regime) so every regime appears in both training and evaluation.
    """
    runs = find_runs([data_dir])
    splits = split_runs(runs, every=5)
    if splits["test"]:
        return splits["train"], splits["test"], False
    return splits["train"], splits["val"], True


def get_norm_stats(data_dir: str, burn_in: int, dfun_transform: str | None,
                   is_subset: bool) -> tuple[torch.Tensor, torch.Tensor]:
    if is_subset:
        return ((HPC3_TANH_MEAN.clone(), HPC3_TANH_STD.clone()) if dfun_transform == "tanh:0.5"
                else (HPC3_RAW_MEAN.clone(), HPC3_RAW_STD.clone()))
    dm = BubbleMLData([data_dir], burn_in=burn_in, dfun_transform=dfun_transform)
    dm.setup()
    return dm.mean.clone(), dm.std.clone()


def build_model(spec: ModelSpec, train_runs: list[Run], burn_in: int,
                mean: torch.Tensor, std: torch.Tensor, device: torch.device,
                ckpt_override: str | None = None) -> Autoencoder:
    model = spec.cls(**spec.kwargs)
    ckpt_path = resolve_ckpt(spec, ckpt_override)
    if ckpt_path is not None:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = {k.removeprefix("model."): v for k, v in ckpt["state_dict"].items()
              if k.startswith("model.")}
        model.load_state_dict(sd, strict=True)
        print(f"  loaded checkpoint: {ckpt_path}", flush=True)
    elif isinstance(model, POD):
        ds = FrameDataset(train_runs, FIELDS, burn_in=burn_in, mean=mean, std=std, stride=1)
        n = min(model.snapshots, len(ds))
        idx = np.linspace(0, len(ds) - 1, n, dtype=int)
        x = torch.stack([ds[int(i)]["x"] for i in idx])
        model.shape = x.shape[1:]
        xf = x.flatten(1).double().to(device)
        mu = xf.mean(0)
        xc = xf - mu
        # Exact SVD via smaller Gram matrix (N x N) in float64 on GPU (~2s).
        gram = xc @ xc.T
        evals, evecs = torch.linalg.eigh(gram)
        order = torch.argsort(evals, descending=True)[:model.rank]
        sigma = evals[order].clamp(min=1e-12).sqrt()
        vh = (evecs[:, order].T @ xc) / sigma[:, None]
        model.mean = mu.float().cpu()
        model.modes = vh.float().cpu()
        print(f"  fitted POD rank={model.rank} on {n} frames", flush=True)
    if train_runs:
        model.init_phys_stats(torch.stack([r.phys for r in train_runs]))
    return model.to(device).eval()


def make_io_maps(model: Autoencoder, mean: torch.Tensor, std: torch.Tensor,
                 dfun_transform: str | None, device: torch.device):
    """Unified physical [tanh(dfun/0.5), theta, u, v] <-> model normalized input <-> latent z."""
    mu = mean.to(device)[None, :, None, None]
    sd = std.to(device)[None, :, None, None]

    def phys_to_norm(x_phys: torch.Tensor) -> torch.Tensor:
        x = x_phys.to(device).clone()
        if dfun_transform:
            fn, sc = dfun_transform.split(":")
            if fn == "tanh":
                x[:, 0] = torch.tanh(x[:, 0] / float(sc))
            elif fn == "clamp":
                x[:, 0] = (x[:, 0] / float(sc)).clamp(-1.0, 1.0)
        return (x - mu) / sd

    @torch.no_grad()
    def encode_phys(x_phys: torch.Tensor, phys: torch.Tensor | None = None) -> torch.Tensor:
        p = None if phys is None else phys.to(device)
        return model.encode(phys_to_norm(x_phys), p)

    @torch.no_grad()
    def decode_phys(z: torch.Tensor, phys: torch.Tensor | None = None) -> torch.Tensor:
        p = None if phys is None else phys.to(device)
        return model.decode(z.to(device), p) * sd + mu

    @torch.no_grad()
    def decode_to_unified(z: torch.Tensor, phys: torch.Tensor | None = None) -> torch.Tensor:
        return unify_physical(decode_phys(z, phys), dfun_is_phase=bool(dfun_transform))

    return encode_phys, decode_phys, decode_to_unified


@torch.no_grad()
def encode_runs(runs: list[Run], encode_phys, burn_in: int, stride: int,
                batch_size: int = 64, max_per_run: int | None = None,
                keep_frames: bool = False):
    """Encode frames across `runs` directly from mmap `.npy` arrays."""
    zs, run_ids, ts, wall_temps, phys_list, xs_unified = [], [], [], [], [], []
    for run in runs:
        ds = FrameDataset([run], FIELDS, burn_in=burn_in, mean=0.0, std=1.0, stride=stride)
        if max_per_run is not None and len(ds) > max_per_run:
            indices = np.linspace(0, len(ds) - 1, max_per_run, dtype=int)
        else:
            indices = np.arange(len(ds))
        buf_x = []
        for idx in indices:
            item = ds[int(idx)]
            buf_x.append(item["x"])
            run_ids.append(item["run"])
            ts.append(int(item["t"]))
            wall_temps.append(float(item["wall_temp"]))
            phys_list.append(run.phys)
            if len(buf_x) == batch_size:
                bx = torch.stack(buf_x)
                bp = run.phys[None].expand(len(bx), -1)
                zs.append(encode_phys(bx, bp).cpu().float())
                if keep_frames:
                    xs_unified.append(unify_physical(bx, dfun_is_phase=False).cpu().float())
                buf_x.clear()
        if buf_x:
            bx = torch.stack(buf_x)
            bp = run.phys[None].expand(len(bx), -1)
            zs.append(encode_phys(bx, bp).cpu().float())
            if keep_frames:
                xs_unified.append(unify_physical(bx, dfun_is_phase=False).cpu().float())
    out = {
        "z": torch.cat(zs, dim=0),
        "run": np.asarray(run_ids),
        "t": np.asarray(ts, dtype=np.int64),
        "wall_temp": np.asarray(wall_temps, dtype=np.float64),
        "phys": torch.stack(phys_list),
    }
    if keep_frames:
        out["x_unified"] = torch.cat(xs_unified, dim=0)
    return out


def sample_raw_frames(
    runs: list[Run], burn_in: int, max_frames: int
) -> tuple[torch.Tensor, np.ndarray, np.ndarray, torch.Tensor]:
    """Evenly spaced raw run-unit physical frames (N, 4, H, W) + run/t/phys metadata."""
    ds = FrameDataset(runs, FIELDS, burn_in=burn_in, mean=0.0, std=1.0, stride=1)
    idx = (np.linspace(0, len(ds) - 1, max_frames, dtype=int)
           if len(ds) > max_frames else np.arange(len(ds)))
    xs, rids, ts, ps = [], [], [], []
    for i in idx:
        item = ds[int(i)]
        xs.append(item["x"])
        rids.append(item["run"])
        ts.append(int(item["t"]))
        ps.append(item["phys"])
    return torch.stack(xs), np.asarray(rids), np.asarray(ts, dtype=np.int64), torch.stack(ps)


def sample_contiguous_segments(
    runs: list[Run], burn_in: int, seg_len: int = 128, max_runs: int = 10
) -> tuple[torch.Tensor, torch.Tensor]:
    """One contiguous (seg_len, 4, H, W) segment + (seg_len, PHYS_DIM) per run."""
    if len(runs) > max_runs:
        idx = np.linspace(0, len(runs) - 1, max_runs, dtype=int)
        runs = [runs[int(i)] for i in idx]
    segs, p_segs = [], []
    for run in runs:
        ds = FrameDataset([run], FIELDS, burn_in=burn_in, mean=0.0, std=1.0, stride=1)
        start = max(0, (len(ds) - seg_len) // 2)
        end = min(len(ds), start + seg_len)
        segs.append(torch.stack([ds[i]["x"] for i in range(start, end)]))
        p_segs.append(run.phys[None].expand(end - start, -1))
    min_t = min(s.shape[0] for s in segs)
    return torch.stack([s[:min_t] for s in segs]), torch.stack([p[:min_t] for p in p_segs])


def evaluate_model(
    spec: ModelSpec,
    data_dir: str,
    train_runs: list[Run],
    eval_runs: list[Run],
    is_subset: bool,
    burn_in: int,
    train_stride: int,
    eval_per_run: int,
    dit_cfg: FlowTrainConfig,
    device: torch.device,
    out_dir: Path,
    ckpt_override: str | None = None,
    skip_complexity: bool = False,
) -> dict:
    t0 = time.time()
    print(f"\n=== [{spec.key}] {spec.label} ===", flush=True)
    mean, std = get_norm_stats(data_dir, burn_in, spec.dfun_transform, is_subset)
    model = build_model(spec, train_runs, burn_in, mean, std, device, ckpt_override)
    encode_phys, decode_phys, decode_to_unified = make_io_maps(
        model, mean, std, spec.dfun_transform, device
    )

    # 1. Encode train & eval splits.
    print(f"  encoding {len(train_runs)} train runs (stride={train_stride})...", flush=True)
    tr = encode_runs(train_runs, encode_phys, burn_in, stride=train_stride)
    print(f"  encoding {len(eval_runs)} eval runs ({eval_per_run}/run)...", flush=True)
    ev = encode_runs(eval_runs, encode_phys, burn_in, stride=1,
                     max_per_run=eval_per_run, keep_frames=True)
    print(f"  latents: train={tuple(tr['z'].shape)}  eval={tuple(ev['z'].shape)}", flush=True)

    # 2. Paired reconstruction accuracy in unified physical units.
    x_real = ev["x_unified"]
    x_rec = decode_batched(decode_to_unified, ev["z"], phys=ev["phys"], device=device)
    fe = field_errors(x_rec, x_real, FIELDS)
    ve = vapor_errors(x_rec[:, 0], x_real[:, 0])
    recon = {
        **{f"vrmse_{f}": float(fe[f"vrmse/{f}"].item()) for f in FIELDS},
        "vrmse_mean4": float(np.mean([fe[f"vrmse/{f}"].item() for f in FIELDS])),
        "spec_high_mean4": float(np.mean([fe[f"spec_high/{f}"].item() for f in FIELDS])),
        "vapor_iou": float(ve["vapor/iou"].item()),
        "vapor_frac_err": float(ve["vapor/frac_err"].item()),
    }
    print(
        f"  recon: mean4={recon['vrmse_mean4']:.4f}  T={recon['vrmse_temperature']:.4f}  "
        f"u={recon['vrmse_velx']:.4f}  v={recon['vrmse_vely']:.4f}  "
        f"vIoU={recon['vapor_iou']:.4f}  hi={recon['spec_high_mean4']:.4f}",
        flush=True,
    )

    # 3. Black-box latent complexity proxies (on eval split + contiguous segments).
    complexity: dict = {}
    if not skip_complexity:
        dfun_is_phase = bool(spec.dfun_transform)
        z_mean, z_std = fit_latent_stats(tr["z"])
        print("  computing manifold geometry...", flush=True)
        z_cplx = encode_runs(eval_runs, encode_phys, burn_in, stride=8, max_per_run=256)
        man = manifold_metrics(z_cplx["z"], z_ref=tr["z"], run=z_cplx["run"], t=z_cplx["t"],
                               min_dt=64, device=device)
        x_probe, probe_run, probe_t, probe_phys = sample_raw_frames(eval_runs, burn_in, max_frames=192)
        print("  computing spectral sensitivity & decoder robustness...", flush=True)
        spec_m = spectral_sensitivity(encode_phys, x_probe, ks=DEFAULT_KS, device=device,
                                      phys=probe_phys)
        rob_m = decoder_robustness(
            encode_phys, decode_phys, x_probe, dfun_is_phase=dfun_is_phase,
            z_mean=z_mean, z_std=z_std, z_cloud=z_cplx["z"],
            cloud_run=z_cplx["run"], cloud_t=z_cplx["t"],
            probe_run=probe_run, probe_t=probe_t, phys=probe_phys,
            sigmas=DEFAULT_SIGMAS, device=device,
        )
        segs, seg_phys = sample_contiguous_segments(eval_runs, burn_in, seg_len=128, max_runs=8)
        r_seg, t_seg = segs.shape[:2]
        z_flat_seg = []
        with torch.no_grad():
            seg_all = segs.flatten(0, 1)
            p_all = seg_phys.flatten(0, 1)
            for i in range(0, len(seg_all), 64):
                z_flat_seg.append(encode_phys(seg_all[i:i + 64], p_all[i:i + 64]).cpu().float())
        z_seq = torch.cat(z_flat_seg, dim=0).unflatten(0, (r_seg, t_seg))
        tmp_m = temporal_continuity(
            z_seq, z_std=z_std, x_seq=segs, decode_phys=decode_phys,
            dfun_is_phase=dfun_is_phase, z_shape=tuple(tr["z"].shape[1:]),
            phys_seq=seg_phys, dts=DEFAULT_DTS, device=device,
        )
        complexity = {
            "manifold": man,
            "spectral": spec_m,
            "robustness": rob_m,
            "temporal": tmp_m,
        }
        print(
            f"  complexity: TwoNN={man['twonn_id']:.1f}  RankMe={man['rankme']:.1f}  "
            f"Fold={man['folding_ratio']:.2f}x  sW2={man['sliced_w2']:.3f}  "
            f"eta16={spec_m['eta_k16']:.3f}  "
            f"gamma_perp={rob_m['gamma_perp']:.2f}  cos1={tmp_m['turn_cos_dt1']:.3f}",
            flush=True,
        )

    # 4. Fixed-budget conditional Latent Flow Matching DiT.
    print(
        f"  training LatentDiT (d={dit_cfg.dim}, L={dit_cfg.depth}, steps={dit_cfg.steps})...",
        flush=True,
    )
    trained = train_flow_matching(
        tr["z"], tr["run"], tr["wall_temp"],
        ev["z"], ev["run"], ev["wall_temp"],
        cfg=dit_cfg, device=device, log_every=max(dit_cfg.steps // 5, 1),
    )
    print(
        f"  DiT done: params={trained.params/1e6:.2f}M  "
        f"train_loss={trained.train_loss_final:.4f}  test_fm_loss={trained.test_fm_loss:.4f}",
        flush=True,
    )
    z_gen = sample_flow_matching(
        trained, ev["run"], ev["wall_temp"],
        steps=dit_cfg.sample_steps, device=device, seed=dit_cfg.seed + 100,
    )
    x_gen = decode_batched(decode_to_unified, z_gen, phys=ev["phys"], device=device)

    print("  evaluating generated physics distributions...", flush=True)
    diff = evaluate_generation(x_real, x_rec, x_gen, ev["run"], device=device)
    diff["dit"] = {
        "dim": dit_cfg.dim,
        "depth": dit_cfg.depth,
        "heads": dit_cfg.heads,
        "steps": dit_cfg.steps,
        "sample_steps": dit_cfg.sample_steps,
        "params": trained.params,
        "latent_std": trained.std,
        "train_loss_final": trained.train_loss_final,
        "test_fm_loss": trained.test_fm_loss,
    }
    print(
        f"  gen vs rec: PSD_LSD {diff['gen']['psd_lsd_mean']:.4f} (rec {diff['rec']['psd_lsd_mean']:.4f})  "
        f"ObsW1 {diff['gen']['obs_w1_mean']:.3f} (rec {diff['rec']['obs_w1_mean']:.3f})  "
        f"ProfL2 {diff['gen']['profile_l2_mean']:.3f} (rec {diff['rec']['profile_l2_mean']:.3f})  "
        f"PhysFD {diff['gen']['phys_fd']:.2f} (rec {diff['rec']['phys_fd']:.2f})  "
        f"[{time.time() - t0:.1f}s]",
        flush=True,
    )

    # Save 1 representative frame per regime (real, recon, generated) for visual inspection.
    out_dir.mkdir(parents=True, exist_ok=True)
    regimes_ev = np.asarray([str(r).split("/")[0] for r in ev["run"]])
    rep_idx = []
    for g in sorted(set(regimes_ev.tolist())):
        pos = np.where(regimes_ev == g)[0]
        rep_idx.append(int(pos[len(pos) // 2]))
    np.savez_compressed(
        out_dir / f"samples_{spec.key}.npz",
        real=x_real[rep_idx].numpy().astype(np.float32),
        rec=x_rec[rep_idx].numpy().astype(np.float32),
        gen=x_gen[rep_idx].numpy().astype(np.float32),
        run=ev["run"][rep_idx],
        wall_temp=ev["wall_temp"][rep_idx],
    )

    result = {
        "key": spec.key,
        "label": spec.label,
        "family": spec.family,
        "ratio": spec.ratio,
        "latent_dim": spec.latent_dim,
        "color": spec.color,
        "marker": spec.marker,
        "data_dir": data_dir,
        "is_subset": is_subset,
        "n_train": len(tr["z"]),
        "n_eval": len(ev["z"]),
        "recon": recon,
        "complexity": complexity,
        "diffusion": diff,
        "elapsed_sec": float(time.time() - t0),
    }
    (out_dir / f"{spec.key}.json").write_text(json.dumps(result, indent=2))
    return result


# ---------------------------------------------------------------------------
# Summary table, proxy correlations, and publication plots
# ---------------------------------------------------------------------------


def print_summary(results: dict[str, dict]) -> None:
    fam_rank = {"vits_ratio": 0, "baseline_64x": 1, "asym_phys": 2}
    order = sorted(
        results.values(),
        key=lambda r: (fam_rank.get(r["family"], 3), -r["ratio"], r["key"]),
    )
    print(
        "\nModel                 | Ratio |  VRMSE | vIoU  | TwoNN | RankMe |  eta16 | g_perp |"
        " FM_loss | PSD(gen/rec)  | ObsW1(g/r)  | ProfL2(g/r) | PhysFD(g/r)"
    )
    print("-" * 145)
    for r in order:
        rec = r["recon"]
        d = r["diffusion"]
        c = r.get("complexity") or {}
        man = c.get("manifold", {})
        spec = c.get("spectral", {})
        rob = c.get("robustness", {})
        eta16 = spec.get("eta_k16", float("nan"))
        print(
            f"{r['label']:21s} | {r['ratio']:4d}× | {rec['vrmse_mean4']:6.3f} | "
            f"{rec['vapor_iou']:5.3f} | {man.get('twonn_id', float('nan')):5.1f} | "
            f"{man.get('rankme', float('nan')):6.1f} | {eta16:6.3f} | "
            f"{rob.get('gamma_perp', float('nan')):6.2f} | {d['dit']['test_fm_loss']:7.4f} | "
            f"{d['gen']['psd_lsd_mean']:5.3f} / {d['rec']['psd_lsd_mean']:5.3f} | "
            f"{d['gen']['obs_w1_mean']:5.3f}/{d['rec']['obs_w1_mean']:5.3f} | "
            f"{d['gen']['profile_l2_mean']:5.3f}/{d['rec']['profile_l2_mean']:5.3f} | "
            f"{d['gen']['phys_fd']:5.2f}/{d['rec']['phys_fd']:5.2f}"
        )

    # Spearman correlations between proxies and empirical diffusability across evaluated models.
    for subset_lbl, subset in [
        (f"all evaluated models (n={len(order)})", [r for r in order if r.get("complexity")]),
        ("ViT-S ratio sweep (n=7)", [r for r in order if r["family"] == "vits_ratio" and r.get("complexity")]),
    ]:
        if len(subset) < 4:
            continue
        print(f"\nSpearman correlations across {subset_lbl}:")
        proxies = {
            "TwoNN": [r["complexity"]["manifold"]["twonn_id"] for r in subset],
            "RankMe": [r["complexity"]["manifold"]["rankme"] for r in subset],
            "Folding": [r["complexity"]["manifold"]["folding_ratio"] for r in subset],
            "sW2": [r["complexity"]["manifold"]["sliced_w2"] for r in subset],
            "eta_16": [r["complexity"]["spectral"]["eta_k16"] for r in subset],
            "gamma_perp": [r["complexity"]["robustness"]["gamma_perp"] for r in subset],
            "Recon VRMSE": [r["recon"]["vrmse_mean4"] for r in subset],
        }
        targets = {
            "FM_loss": [r["diffusion"]["dit"]["test_fm_loss"] for r in subset],
            "PSD_gen": [r["diffusion"]["gen"]["psd_lsd_mean"] for r in subset],
            "PSD_gap": [r["diffusion"]["gap"]["psd_lsd_mean"] for r in subset],
            "PhysFD_gen": [r["diffusion"]["gen"]["phys_fd"] for r in subset],
            "ObsW1_gen": [r["diffusion"]["gen"]["obs_w1_mean"] for r in subset],
            "ObsW1_gap": [r["diffusion"]["gap"]["obs_w1_mean"] for r in subset],
        }
        hdr = f"{'Proxy':14s} | " + " | ".join(f"{t:>10s}" for t in targets)
        print(hdr)
        print("-" * len(hdr))
        for p_name, p_vals in proxies.items():
            row = [f"{spearmanr(p_vals, t_vals).statistic:+10.3f}" for t_vals in targets.values()]
            print(f"{p_name:14s} | " + " | ".join(row))


def plot_ratio_diffusability(results: dict[str, dict], out_path: Path) -> None:
    """4-panel Stage-3 figure: compression ratio sweep vs. reconstruction, diffusability & geometry."""
    vits = sorted(
        [r for r in results.values() if r["family"] == "vits_ratio"],
        key=lambda r: r["latent_dim"],
    )
    base = [r for r in results.values() if r["family"] == "baseline_64x"]
    if not vits and not base:
        return

    fig, axes = plt.subplots(2, 2, figsize=(10.6, 7.7), layout="constrained")
    ax_a, ax_b, ax_c, ax_d = axes.ravel()

    ratios_x = [r["ratio"] for r in vits]

    def _setup_ratio_ax(ax):
        if len(ratios_x) >= 2:
            ax.set_xscale("log", base=2)
            ax.invert_xaxis()  # Left = high compression (512x), Right = low compression (8x)
            ax.set_xticks(ratios_x)
            ax.set_xticklabels([f"{x}×" for x in ratios_x])
        ax.set_xlabel("Compression ratio  (higher $C_z$ / latent dim →)")

    # (a) Radial Power-Spectrum Log-RMSE: Decoder floor vs. Generated samples.
    if vits:
        ax_a.plot(ratios_x, [r["diffusion"]["rec"]["psd_lsd_mean"] for r in vits],
                  "o--", color="#1b7f5c", alpha=0.65, lw=1.6, label="ViT-S recon $D(E(x))$ (floor)")
        ax_a.plot(ratios_x, [r["diffusion"]["gen"]["psd_lsd_mean"] for r in vits],
                  "o-", color="#1b7f5c", lw=2.2, label="ViT-S DiT generated $D(\\hat{z})$")
    for b in base:
        ax_a.scatter([b["ratio"]], [b["diffusion"]["gen"]["psd_lsd_mean"]],
                     color=b["color"], marker=b["marker"], s=58, zorder=5,
                     label=f"{b['label']} (gen)")
        ax_a.scatter([b["ratio"]], [b["diffusion"]["rec"]["psd_lsd_mean"]],
                     facecolors="none", edgecolors=b["color"], marker=b["marker"],
                     s=48, lw=1.4, zorder=4)
    if base:
        ax_a.scatter([], [], facecolors="none", edgecolors="#555555", marker="o",
                     s=44, lw=1.3, label="64× baseline recon floor (hollow)")
    _setup_ratio_ax(ax_a)
    ax_a.set_ylabel("Radial PSD Log-RMSE (↓ better)")
    ax_a.set_title("(a) Spectral Fidelity: Decoder Floor vs. Generated")
    ax_a.legend(frameon=False, loc="upper right", fontsize=7.2)

    # (b) Physical Feature FD & Boiling Observable W1: Reconstruction vs. Generation.
    if vits:
        ax_b.plot(ratios_x, [r["diffusion"]["rec"]["obs_w1_mean"] for r in vits],
                  "o--", color="#1b7f5c", alpha=0.65, lw=1.6, label="ViT-S recon Obs W1 (floor)")
        ax_b.plot(ratios_x, [r["diffusion"]["gen"]["obs_w1_mean"] for r in vits],
                  "o-", color="#1b7f5c", lw=2.2, label="ViT-S DiT generated Obs W1")
        ax_b2 = ax_b.twinx()
        ax_b2.spines["top"].set_visible(False)
        ax_b2.plot(ratios_x, [r["diffusion"]["dit"]["test_fm_loss"] for r in vits],
                   "s:", color="#c94a38", lw=1.8, label="Held-out Flow-Matching MSE")
        ax_b2.set_ylabel("Held-out Flow Matching MSE (↓)", color="#c94a38")
        ax_b2.tick_params(axis="y", colors="#c94a38")
        lines1, labs1 = ax_b.get_legend_handles_labels()
        lines2, labs2 = ax_b2.get_legend_handles_labels()
        ax_b.legend(lines1 + lines2, labs1 + labs2, frameon=False, loc="upper right", fontsize=7.2)
    for b in base:
        ax_b.scatter([b["ratio"]], [b["diffusion"]["gen"]["obs_w1_mean"]],
                     color=b["color"], marker=b["marker"], s=55, zorder=5)
    _setup_ratio_ax(ax_b)
    ax_b.set_ylim(0.02, 1.38)
    ax_b.set_ylabel("Conditional Boiling Observable W1 (↓)")
    ax_b.set_title("(b) Physical Distribution Match & Velocity-Field Fit")

    # (c) Manifold geometry vs. compression ratio (TwoNN ID, RankMe, eta_16).
    vits_c = [r for r in vits if r.get("complexity")]
    if vits_c:
        rx_c = [r["ratio"] for r in vits_c]
        ax_c.plot(rx_c, [r["complexity"]["manifold"]["twonn_id"] for r in vits_c],
                  "o-", color="#1d5b79", lw=2.0, label="TwoNN intrinsic dim $\\hat{d}_Z$")
        ax_c.plot(rx_c, [r["complexity"]["manifold"]["rankme"] for r in vits_c],
                  "s--", color="#227c70", lw=1.8, label="RankMe effective rank")
        ax_c.set_yscale("log")
        ax_c2 = ax_c.twinx()
        ax_c2.spines["top"].set_visible(False)
        ax_c2.plot(rx_c, [r["complexity"]["spectral"]["eta_k16"] for r in vits_c],
                   "^:", color="#d97724", lw=1.9, label="High-$k$ sensitivity $\\eta(16)$")
        ax_c2.set_ylabel("High-$k$ sensitivity $\\eta(16)$", color="#d97724")
        ax_c2.tick_params(axis="y", colors="#d97724")
        l1, lb1 = ax_c.get_legend_handles_labels()
        l2, lb2 = ax_c2.get_legend_handles_labels()
        ax_c.legend(l1 + l2, lb1 + lb2, frameon=False, loc="upper left", fontsize=7.2)
    _setup_ratio_ax(ax_c)
    ax_c.set_ylabel("Latent Dimension / Effective Rank")
    ax_c.set_title("(c) Latent Manifold Geometry Across Compression Ratios")

    # (d) Reconstruction VRMSE vs. Generated Physical FD (the Pareto / U-curve).
    label_offsets: dict[str, tuple[int, int, str]] = {
        "vits_r8": (7, -2, "left"),
        "vits_r16": (7, 2, "left"),
        "vits_r32": (5, 6, "left"),
        "vits_r64": (4, 7, "left"),
        "vits_r128": (6, -11, "left"),
        "vits_r256": (6, -9, "left"),
        "vits_r512": (-6, 7, "right"),
        "vitvae_b01_r64": (-7, 6, "right"),
        "convae_r64": (7, 3, "left"),
        "pod_r64": (0, 8, "center"),
        "downsample_r64": (-8, -3, "right"),
    }
    all_runs = vits + base
    for r in all_runs:
        x_val = r["recon"]["vrmse_mean4"]
        y_val = r["diffusion"]["gen"]["phys_fd"]
        ax_d.scatter([x_val], [y_val], color=r["color"], marker=r["marker"], s=65, zorder=5)
        dx, dy, ha = label_offsets.get(r["key"], (6, 4, "left"))
        txt = (f"{r['ratio']}×*" if r["key"] == "vits_r32"
               else f"{r['ratio']}×" if r["family"] == "vits_ratio"
               else r["label"].replace(" (64×)", ""))
        ax_d.annotate(
            txt,
            (x_val, y_val),
            textcoords="offset points",
            xytext=(dx, dy),
            ha=ha,
            fontsize=7.6,
            fontweight="bold" if r["key"] in ("vits_r32", "vits_r64") else "normal",
            color=r["color"],
        )
    if len(vits) >= 2:
        ax_d.plot([r["recon"]["vrmse_mean4"] for r in vits],
                  [r["diffusion"]["gen"]["phys_fd"] for r in vits],
                  "-", color="#1b7f5c", alpha=0.55, lw=1.7, zorder=3)
    ax_d.set_xlim(0.02, 0.60)
    ax_d.set_ylim(-2.5, 84.0)
    ax_d.set_xlabel("Paired Reconstruction Error (4-field VRMSE, ↓)")
    ax_d.set_ylabel("Generated Physical Feature FD (↓)")
    ax_d.set_title("(d) Reconstruction vs. Empirical Diffusability Tradeoff")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"wrote {out_path}", flush=True)


def plot_sample_grid(sample_dir: Path, keys: list[str], out_path: Path) -> None:
    """Landscape 4-row grid comparing Real DNS, Decoder Floor D(E(x)), and DiT Gen D(z_hat)."""
    short_labels = {
        "vits_r512": "ViT-S\n512×",
        "vits_r256": "ViT-S\n256×",
        "vits_r128": "ViT-S\n128×",
        "vits_r64": "ViT-S\n64×",
        "vits_r32": "ViT-S\n32×*",
        "vits_r16": "ViT-S\n16×",
        "vits_r8": "ViT-S\n8×",
        "vitvae_b01_r64": "ViTVAE\nβ=0.1 64×",
        "convae_r64": "ConvAE\n64×",
        "pod_r64": "POD\n64×",
        "downsample_r64": "Downsamp.\n64×",
    }
    # Exclude non-learned Downsample from visual strip if all 10 learned/POD models are present.
    vis_keys = [k for k in keys if k != "downsample_r64"] or keys
    loaded = []
    for k in vis_keys:
        p = sample_dir / f"samples_{k}.npz"
        if p.exists():
            loaded.append((k, np.load(p, allow_pickle=True)))
    if not loaded:
        return

    d0 = loaded[0][1]
    idx = len(d0["run"]) - 1  # Subcooled-LN2 test run (simultaneous vapor bubbles + thermal plumes)
    run_str = str(d0["run"][idx])
    regime = run_str.split("/")[0].replace("PoolBoiling-", "").replace("-2D", "")
    twall = run_str.split("/")[-1].replace("Twall_", "")
    x_real = d0["real"][idx]

    n_cols = 1 + len(loaded)  # Col 0 = Held-out DNS target, Cols 1..N = models
    fig, axes = plt.subplots(4, n_cols, figsize=(1.22 * n_cols + 0.7, 5.35),
                             squeeze=False, layout="constrained")
    row_titles = [
        "Recon $D(E(x))$\nvapor / dfun",
        "DiT Gen $D(\\hat{z})$\nvapor / dfun",
        "Recon $D(E(x))$\ntemperature $\\theta$",
        "DiT Gen $D(\\hat{z})$\ntemperature $\\theta$",
    ]

    # Column 0: Ground-truth held-out DNS reference.
    dns_panels = [
        (x_real[0], "RdBu_r", -1.0, 1.0, True),
        (x_real[0], "RdBu_r", -1.0, 1.0, True),
        (np.clip(x_real[1], 0, 1) ** 0.45, "inferno", 0.0, 1.0, False),
        (np.clip(x_real[1], 0, 1) ** 0.45, "inferno", 0.0, 1.0, False),
    ]
    for r_i, (img, cmap, vmin, vmax, contour) in enumerate(dns_panels):
        ax = axes[r_i, 0]
        ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax, origin="lower")
        if contour:
            ax.contour(img, levels=[0.0], colors=["k"], linewidths=0.65)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_ylabel(row_titles[r_i], fontsize=7.8)
        if r_i == 0:
            ax.set_title(f"Held-out DNS\n({regime})", fontsize=8.0, fontweight="bold")

    # Columns 1..N: each model's decoder floor vs. conditional DiT sample.
    for c_i, (k, d) in enumerate(loaded, start=1):
        x_rec = d["rec"][idx] if "rec" in d else d["real"][idx]
        x_gen = d["gen"][idx]
        panels = [
            (x_rec[0], "RdBu_r", -1.0, 1.0, True),
            (x_gen[0], "RdBu_r", -1.0, 1.0, True),
            (np.clip(x_rec[1], 0, 1) ** 0.45, "inferno", 0.0, 1.0, False),
            (np.clip(x_gen[1], 0, 1) ** 0.45, "inferno", 0.0, 1.0, False),
        ]
        for r_i, (img, cmap, vmin, vmax, contour) in enumerate(panels):
            ax = axes[r_i, c_i]
            ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax, origin="lower")
            if contour and np.nanmin(img) < 0.0 < np.nanmax(img):
                ax.contour(img, levels=[0.0], colors=["k"], linewidths=0.65)
            ax.set_xticks([])
            ax.set_yticks([])
            if r_i == 0:
                lbl = short_labels.get(k, REGISTRY[k].label if k in REGISTRY else k)
                ax.set_title(
                    lbl,
                    fontsize=8.0,
                    fontweight="bold" if k in ("vits_r32", "vits_r64") else "normal",
                )

    fig.suptitle(
        f"Decoder Floor $D(E(x))$ vs. Conditional Latent Flow-Matching Generation $D(\\hat{{z}})$ "
        f"on Held-Out {regime} ($T_\\mathrm{{wall}}={twall}^\\circ$C)",
        fontsize=9.2,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"wrote {out_path}", flush=True)


def plot_physics_hints(results: dict[str, dict], out_path: Path) -> None:
    """Compare symmetric ViT-S controls and physics-conditioned runs at matched ratios."""
    ratios = [r for r in (64, 32, 16) if f"phys_r{r}" in results and f"vits_r{r}" in results]
    if not ratios:
        return
    xs = np.arange(len(ratios))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.35), layout="constrained")
    for offset, (prefix, label, color) in enumerate([
        ("vits", "Fields only", "#9aa6af"), ("phys", "Fields + physics hints", "#19756a"),
    ]):
        runs = [results[f"{prefix}_r{r}"] for r in ratios]
        reconstruction = [r["recon"]["vrmse_mean4"] for r in runs]
        generation = [r["diffusion"]["gen"]["phys_fd"] for r in runs]
        for ax, values, fmt in zip(axes, (reconstruction, generation), ("%.3f", "%.2f")):
            bars = ax.bar(xs + (offset - 0.5) * 0.39, values, width=0.37,
                          color=color, label=label, zorder=2)
            ax.bar_label(bars, fmt=fmt, fontsize=8.4, padding=2)
    for ax, title in zip(axes, ("Reconstruction (four-field VRMSE ↓)",
                                "Generation (PhysFD ↓)")):
        ax.set_title(title, fontsize=10)
        ax.set_xticks(xs, [f"{r}×" for r in ratios])
        ax.set_xlabel("Compression ratio")
        ax.margins(y=0.19)
        ax.grid(axis="x", visible=False)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center",
               ncols=2, frameon=False, fontsize=9)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=250)
    plt.close(fig)


def plot_asym_phys(results: dict[str, dict], out_path: Path) -> None:
    """Compare decoder and generator errors at matched compression ratios."""
    if not any(r["family"] == "asym_phys" for r in results.values()):
        return

    variants = {
        "vits": "Symmetric ViT-S",
        "phys": "Symmetric + physics",
        "asym": "Asymmetric",
        "asym_noise": "Asymmetric + noise",
        "asym_noise_phys": "Asymmetric + noise + physics",
    }
    styles = [(64, "#31835c", "s"), (32, "#166a91", "o"), (16, "#a94e11", "D")]
    styles = [(ratio, color, marker) for ratio, color, marker in styles
              if any(f"{v}_r{ratio}" in results for v in variants if v != "vits")]
    variants = {k: v for k, v in variants.items()
                if any(f"{k}_r{ratio}" in results for ratio, *_ in styles)}
    fig, axes = plt.subplots(1, 3, figsize=(9.0, 3.5), sharey=True, layout="constrained")
    for row, variant in enumerate(variants):
        for offset, (ratio, color, marker) in enumerate(styles):
            r = results.get(f"{variant}_r{ratio}")
            if r is None:
                continue
            y = row + 0.26 * (offset - (len(styles) - 1) / 2)
            axes[0].plot(r["recon"]["vrmse_mean4"], y, marker, color=color, mfc="white")
            for ax, metric in zip(axes[1:], ("phys_fd", "obs_w1_mean")):
                rec, gen = (r["diffusion"][source][metric] for source in ("rec", "gen"))
                ax.plot([rec, gen], [y, y], color=color, lw=1, alpha=0.65)
                ax.plot(rec, y, marker, color=color, mfc="white")
                ax.plot(gen, y, marker, color=color)

    axes[0].set_yticks(range(len(variants)), variants.values())
    axes[0].set_ylim(len(variants) - 0.5, -0.5)
    for ax, title, label in zip(
        axes,
        ("Paired reconstruction", "Physical feature distance", "Boiling observables"),
        ("Four-field VRMSE ↓", "PhysFD ↓", "Standardized Wasserstein-1 ↓"),
    ):
        ax.set(title=title, xlabel=label)
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
    handles = [plt.Line2D([], [], color=c, marker=m, ls="", label=f"{ratio}×")
               for ratio, c, m in styles]
    handles.extend(plt.Line2D([], [], color="0.25", marker="o", mfc=fill, ls="", label=label)
                   for fill, label in [("white", "Reconstruction"), ("0.25", "Generation")])
    fig.legend(handles=handles, loc="outside lower center", ncols=len(handles), frameon=False)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"wrote {out_path}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data/mini")
    p.add_argument("--models", nargs="+", default=["vits_r64", "convae_r64"],
                   choices=list(REGISTRY.keys()))
    p.add_argument("--ckpt", default=None, help="Optional checkpoint override (single model only)")
    p.add_argument("--burn-in", type=int, default=100)
    p.add_argument("--train-stride", type=int, default=None,
                   help="Frame stride for encoding DiT training latents (default: 2 full, 1 mini)")
    p.add_argument("--eval-per-run", type=int, default=64,
                   help="Test frames & conditional generated samples per held-out run")
    p.add_argument("--dit-dim", type=int, default=384)
    p.add_argument("--dit-depth", type=int, default=6)
    p.add_argument("--dit-heads", type=int, default=6)
    p.add_argument("--dit-steps", type=int, default=25000)
    p.add_argument("--dit-batch-size", type=int, default=128)
    p.add_argument("--dit-lr", type=float, default=3e-4)
    p.add_argument("--sample-steps", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--skip-complexity", action="store_true")
    p.add_argument("--out-dir", default="outputs/diffusability")
    p.add_argument("--merge-dir", default=None,
                   help="Skip training; load all *.json in directory, summarize, and plot.")
    p.add_argument("--fig-out", default="figures/ratio_diffusability.png")
    p.add_argument("--asym-fig", default="figures/asym_phys_diffusability.png")
    p.add_argument("--hints-fig", default="figures/physics_hints.png")
    p.add_argument("--samples-fig", default="figures/diffusability_samples.png")
    args = p.parse_args()

    out_dir = Path(args.merge_dir or args.out_dir)

    if args.merge_dir:
        results = {}
        for jf in sorted(out_dir.glob("*.json")):
            data = json.loads(jf.read_text())
            if isinstance(data, dict) and "key" in data and "diffusion" in data:
                results[data["key"]] = data
        if not results:
            raise FileNotFoundError(f"No diffusability JSON files found in {out_dir}")
        print_summary(results)
        plot_ratio_diffusability(results, Path(args.fig_out))
        plot_asym_phys(results, Path(args.asym_fig))
        plot_physics_hints(results, Path(args.hints_fig))
        sample_keys = [k for k in DEFAULT_HPC3_MODELS if k in results] or list(results.keys())
        plot_sample_grid(out_dir, sample_keys, Path(args.samples_fig))
        return

    if args.ckpt and len(args.models) != 1:
        raise ValueError("--ckpt can only be used with a single model in --models")

    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_runs, eval_runs, is_subset = load_run_splits(args.data_dir)
    train_stride = args.train_stride if args.train_stride is not None else (1 if is_subset else 2)
    print(
        f"data={args.data_dir}  train_runs={len(train_runs)}  eval_runs={len(eval_runs)}  "
        f"subset={is_subset}  device={device}",
        flush=True,
    )

    dit_cfg = FlowTrainConfig(
        dim=args.dit_dim,
        depth=args.dit_depth,
        heads=args.dit_heads,
        steps=args.dit_steps,
        batch_size=args.dit_batch_size,
        lr=args.dit_lr,
        sample_steps=args.sample_steps,
        seed=args.seed,
    )

    results = {}
    for key in args.models:
        results[key] = evaluate_model(
            REGISTRY[key],
            data_dir=args.data_dir,
            train_runs=train_runs,
            eval_runs=eval_runs,
            is_subset=is_subset,
            burn_in=args.burn_in,
            train_stride=train_stride,
            eval_per_run=args.eval_per_run,
            dit_cfg=dit_cfg,
            device=device,
            out_dir=out_dir,
            ckpt_override=args.ckpt,
            skip_complexity=args.skip_complexity,
        )

    print_summary(results)
    if len(results) >= 2:
        plot_ratio_diffusability(results, Path(args.fig_out))
    plot_sample_grid(out_dir, list(results.keys()), Path(args.samples_fig))


if __name__ == "__main__":
    main()
