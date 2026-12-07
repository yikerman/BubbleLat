"""Fixed-budget conditional Latent Flow Matching (DiT) and physical generative metrics.

Measures empirical diffusability of any frozen autoencoder latent space on BubbleML single frames:
  1. Packs any latent shape ((C, 8, 8), (C, 16, 16), or flat (D,)) into a uniform 64-token grid
     and applies global scalar standardization (mean-centered, unit RMS norm per scalar).
  2. Trains an identical adaLN-Zero DiT (`LatentDiT`) with Rectified Flow / Flow Matching
     conditioned on (regime_id, standardized wall_temp).
  3. Samples synthetic latents matched to held-out test run conditions via 50-step Heun ODE,
     decodes them into unified physical space [tanh(dfun/0.5), theta, u, v], and compares both
     decoded real test latents (decoder floor) and generated latents against real test frames.
"""

import copy
import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from scipy import linalg, ndimage
from scipy.stats import wasserstein_distance
from timm.layers.pos_embed_sincos import build_sincos2d_pos_embed
from torch import nn

from .complexity import fit_latent_stats
from .data import FIELDS
from .metrics import BANDS, band_slices, radial_power

# ---------------------------------------------------------------------------
# Latent packing & conditioning
# ---------------------------------------------------------------------------


def pack_tokens(z: torch.Tensor, grid: int = 8) -> tuple[torch.Tensor, tuple[int, ...]]:
    """Pack any latent tensor (B, ...) into (B, grid*grid, token_dim) plus original sample shape."""
    orig_shape = tuple(z.shape[1:])
    if z.ndim == 4:
        _b, _c, h, w = z.shape
        if h == w and h >= grid and h % grid == 0:
            scale = h // grid
            y = F.pixel_unshuffle(z, scale) if scale > 1 else z  # (B, C*scale^2, grid, grid)
            return y.flatten(2).transpose(1, 2).contiguous(), orig_shape
        raise ValueError(f"Unsupported spatial latent shape {tuple(z.shape)} for grid={grid}")
    if z.ndim == 2:
        b, d = z.shape
        n_tok = grid * grid
        if d % n_tok != 0:
            raise ValueError(f"Flat latent dim {d} is not divisible by grid^2={n_tok}")
        return z.view(b, n_tok, d // n_tok).contiguous(), orig_shape
    raise ValueError(f"Expected 2D or 4D latent tensor, got shape {tuple(z.shape)}")


def unpack_tokens(tok: torch.Tensor, orig_shape: tuple[int, ...], grid: int = 8) -> torch.Tensor:
    """Exact inverse of `pack_tokens`."""
    b = tok.shape[0]
    if len(orig_shape) == 3:
        c, h, _w = orig_shape
        scale = h // grid
        y = tok.transpose(1, 2).contiguous().view(b, c * scale * scale, grid, grid)
        return F.pixel_shuffle(y, scale) if scale > 1 else y
    if len(orig_shape) == 1:
        return tok.reshape(b, orig_shape[0]).contiguous()
    raise ValueError(f"Unsupported original latent shape {orig_shape}")


class ConditionEncoder:
    """Maps (run_id, wall_temp) -> (regime_idx, standardized wall_temp) fitted on train runs."""

    def __init__(self, regimes: list[str], stats: dict[str, tuple[float, float]]):
        self.regimes = regimes
        self.regime_to_id = {g: i for i, g in enumerate(regimes)}
        self.stats = stats

    @classmethod
    def fit(cls, run_ids: np.ndarray, wall_temps: np.ndarray) -> ConditionEncoder:
        groups = np.asarray([str(r).split("/")[0] for r in run_ids])
        temps = np.asarray(wall_temps, dtype=np.float64)
        regimes = sorted(set(groups.tolist()))
        stats: dict[str, tuple[float, float]] = {}
        for g in regimes:
            vals = temps[groups == g]
            mean = float(vals.mean())
            std = float(vals.std())
            stats[g] = (mean, std if std > 1e-6 else 1.0)
        return cls(regimes, stats)

    @property
    def num_regimes(self) -> int:
        return len(self.regimes)

    def encode(self, run_ids: np.ndarray,
               wall_temps: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        groups = [str(r).split("/")[0] for r in run_ids]
        temps = np.asarray(wall_temps, dtype=np.float64)
        reg = np.empty(len(groups), dtype=np.int64)
        tw = np.empty(len(groups), dtype=np.float32)
        for i, (g, val) in enumerate(zip(groups, temps)):
            reg[i] = self.regime_to_id[g]
            mean, std = self.stats[g]
            tw[i] = (val - mean) / std
        return torch.from_numpy(reg), torch.from_numpy(tw)


# ---------------------------------------------------------------------------
# adaLN-Zero DiT for 64-token latent Flow Matching
# ---------------------------------------------------------------------------


def _sinusoidal_embed(x: torch.Tensor, dim: int, max_period: float = 10000.0) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(half, device=x.device, dtype=torch.float32) / half
    )
    args = x.float()[:, None] * freqs[None, :]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        emb = F.pad(emb, (0, 1))
    return emb


def _modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1.0 + scale[:, None, :]) + shift[:, None, :]


class DiTBlock(nn.Module):
    """Pre-norm Transformer block with adaLN-Zero conditioning (Peebles & Xie, 2023)."""

    def __init__(self, dim: int, heads: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(approximate="tanh"),
                                 nn.Linear(hidden, dim))
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim, bias=True))
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        shift1, scale1, gate1, shift2, scale2, gate2 = self.ada(c).chunk(6, dim=-1)
        h = _modulate(self.norm1(x), shift1, scale1)
        b, n, d = h.shape
        q, k, v = self.qkv(h).view(b, n, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        attn = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, d)
        x = x + gate1[:, None, :] * self.proj(attn)
        x = x + gate2[:, None, :] * self.mlp(_modulate(self.norm2(x), shift2, scale2))
        return x


class LatentDiT(nn.Module):
    """Matched-budget 64-token conditional velocity network v_theta(x_t, t, regime, wall_temp)."""

    def __init__(self, token_dim: int, num_regimes: int, grid: int = 8,
                 dim: int = 384, depth: int = 6, heads: int = 6):
        super().__init__()
        self.grid = grid
        self.dim = dim
        self.in_proj = nn.Linear(token_dim, dim)
        self.t_mlp = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.tw_mlp = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.regime_emb = nn.Embedding(num_regimes, dim)
        self.blocks = nn.ModuleList([DiTBlock(dim, heads) for _ in range(depth)])
        self.final_norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.final_ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 2 * dim, bias=True))
        self.out_proj = nn.Linear(dim, token_dim)
        nn.init.zeros_(self.final_ada[-1].weight)
        nn.init.zeros_(self.final_ada[-1].bias)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

        pos = build_sincos2d_pos_embed([grid, grid], dim)  # (grid*grid, dim)
        self.register_buffer("pos_embed", pos[None], persistent=False)

    def forward(self, x: torch.Tensor, t: torch.Tensor,
                regime: torch.Tensor, wall_temp: torch.Tensor) -> torch.Tensor:
        c = (self.t_mlp(_sinusoidal_embed(t * 1000.0, self.dim))
             + self.tw_mlp(_sinusoidal_embed(wall_temp * 100.0, self.dim))
             + self.regime_emb(regime))
        h = self.in_proj(x) + self.pos_embed.to(dtype=x.dtype)
        for blk in self.blocks:
            h = blk(h, c)
        shift, scale = self.final_ada(c).chunk(2, dim=-1)
        return self.out_proj(_modulate(self.final_norm(h), shift, scale))


# ---------------------------------------------------------------------------
# Flow Matching training & Heun ODE sampling
# ---------------------------------------------------------------------------


@dataclass
class FlowTrainConfig:
    dim: int = 384
    depth: int = 6
    heads: int = 6
    steps: int = 25000
    batch_size: int = 128
    lr: float = 3e-4
    weight_decay: float = 1e-4
    ema_decay: float = 0.999
    sample_steps: int = 50
    seed: int = 0
    grid: int = 8


@dataclass
class TrainedFlowModel:
    model: LatentDiT
    mean: torch.Tensor          # flattened (D,)
    std: float                  # scalar RMS std
    orig_shape: tuple[int, ...]
    cond_enc: ConditionEncoder
    train_loss_final: float
    test_fm_loss: float
    params: int
    grid: int = 8


def _standardize_pack(z: torch.Tensor, mean: torch.Tensor, std: float,
                      grid: int) -> tuple[torch.Tensor, tuple[int, ...]]:
    orig_shape = tuple(z.shape[1:])
    zn = ((z.flatten(1) - mean[None]) / std).view_as(z)
    tok, _ = pack_tokens(zn, grid=grid)
    return tok, orig_shape


@torch.no_grad()
def eval_flow_loss(model: LatentDiT, tok: torch.Tensor, regime: torch.Tensor,
                   wall_temp: torch.Tensor, device: torch.device,
                   batch_size: int = 256, seed: int = 1234) -> float:
    """Deterministic stratified-t held-out Flow Matching MSE across t in {0.05, ..., 0.95}."""
    model.eval()
    t_grid = torch.linspace(0.05, 0.95, 10, device=device)
    gen = torch.Generator(device=device).manual_seed(seed)
    total, count = 0.0, 0
    for i in range(0, len(tok), batch_size):
        x1 = tok[i:i + batch_size].to(device)
        reg = regime[i:i + batch_size].to(device)
        tw = wall_temp[i:i + batch_size].to(device)
        for tv in t_grid:
            x0 = torch.randn(x1.shape, generator=gen, device=device, dtype=x1.dtype)
            t = torch.full((len(x1),), float(tv.item()), device=device)
            xt = (1.0 - t[:, None, None]) * x0 + t[:, None, None] * x1
            v_pred = model(xt, t, reg, tw)
            total += float(F.mse_loss(v_pred, x1 - x0, reduction="mean").item()) * len(x1)
            count += len(x1)
    return total / max(count, 1)


def train_flow_matching(
    z_train: torch.Tensor,
    run_train: np.ndarray,
    tw_train: np.ndarray,
    z_test: torch.Tensor,
    run_test: np.ndarray,
    tw_test: np.ndarray,
    cfg: FlowTrainConfig,
    device: torch.device | str = "cuda",
    log_every: int = 5000,
) -> TrainedFlowModel:
    """Train a matched-budget conditional Flow Matching DiT on frozen latents."""
    dev = torch.device(device)
    torch.manual_seed(cfg.seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(cfg.seed)

    cond_enc = ConditionEncoder.fit(run_train, tw_train)
    reg_tr, tw_tr = cond_enc.encode(run_train, tw_train)
    reg_te, tw_te = cond_enc.encode(run_test, tw_test)

    mean, std = fit_latent_stats(z_train)
    tok_tr, orig_shape = _standardize_pack(z_train.float(), mean, std, cfg.grid)
    tok_te, _ = _standardize_pack(z_test.float(), mean, std, cfg.grid)

    # Keep training latents GPU-resident if under ~3 GB to eliminate DataLoader overhead.
    on_gpu = dev.type == "cuda" and (tok_tr.numel() * 4) < 3_000_000_000
    if on_gpu:
        tok_tr, reg_tr, tw_tr = tok_tr.to(dev), reg_tr.to(dev), tw_tr.to(dev)

    model = LatentDiT(
        token_dim=tok_tr.shape[-1],
        num_regimes=cond_enc.num_regimes,
        grid=cfg.grid,
        dim=cfg.dim,
        depth=cfg.depth,
        heads=cfg.heads,
    ).to(dev)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    warmup = min(1000, max(cfg.steps // 10, 1))
    n_train = len(tok_tr)
    loss_accum = 0.0
    loss_n = 0

    use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()
    model.train()
    for step in range(1, cfg.steps + 1):
        # Cosine schedule with linear warmup.
        if step <= warmup:
            lr = cfg.lr * (step / warmup)
        else:
            prog = (step - warmup) / max(cfg.steps - warmup, 1)
            lr = 1e-5 + 0.5 * (cfg.lr - 1e-5) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr

        idx = torch.randint(0, n_train, (cfg.batch_size,), device=tok_tr.device)
        x1 = tok_tr[idx].to(dev, non_blocking=True)
        reg = reg_tr[idx].to(dev, non_blocking=True)
        tw = tw_tr[idx].to(dev, non_blocking=True)

        x0 = torch.randn_like(x1)
        # Logit-normal(0, 1) time sampling (SD3 / Rectified Flow standard).
        t = torch.sigmoid(torch.randn(len(x1), device=dev)).clamp(1e-4, 1.0 - 1e-4)
        xt = (1.0 - t[:, None, None]) * x0 + t[:, None, None] * x1
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            v_pred = model(xt, t, reg, tw)
            loss = F.mse_loss(v_pred.float(), x1 - x0)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        decay = min(cfg.ema_decay, (1.0 + step) / (10.0 + step))
        with torch.no_grad():
            for p_ema, p in zip(ema.parameters(), model.parameters()):
                p_ema.lerp_(p, 1.0 - decay)

        if step > cfg.steps - min(500, cfg.steps):
            loss_accum += float(loss.item())
            loss_n += 1
        if log_every and (step % log_every == 0 or step == cfg.steps):
            print(f"    step {step:6d}/{cfg.steps}  loss={loss.item():.4f}  lr={lr:.2e}", flush=True)

    test_fm_loss = eval_flow_loss(ema, tok_te, reg_te, tw_te, dev)
    return TrainedFlowModel(
        model=ema.eval(),
        mean=mean,
        std=std,
        orig_shape=orig_shape,
        cond_enc=cond_enc,
        train_loss_final=loss_accum / max(loss_n, 1),
        test_fm_loss=test_fm_loss,
        params=sum(p.numel() for p in ema.parameters()),
        grid=cfg.grid,
    )


@torch.no_grad()
def sample_flow_matching(
    trained: TrainedFlowModel,
    run_ids: np.ndarray,
    wall_temps: np.ndarray,
    steps: int = 50,
    batch_size: int = 128,
    device: torch.device | str = "cuda",
    seed: int = 0,
) -> torch.Tensor:
    """Generate synthetic latents conditioned on (run_ids, wall_temps) via Heun 2nd-order ODE."""
    dev = torch.device(device)
    model = trained.model.to(dev).eval()
    reg_all, tw_all = trained.cond_enc.encode(run_ids, wall_temps)
    n = len(reg_all)
    n_tok = trained.grid * trained.grid
    token_dim = int(np.prod(trained.orig_shape)) // n_tok
    ts = torch.linspace(0.0, 1.0, steps + 1, device=dev)
    gen = torch.Generator(device=dev).manual_seed(seed)

    outs = []
    for i in range(0, n, batch_size):
        reg = reg_all[i:i + batch_size].to(dev)
        tw = tw_all[i:i + batch_size].to(dev)
        b = len(reg)
        x = torch.randn((b, n_tok, token_dim), generator=gen, device=dev)
        for s in range(steps):
            t0, t1 = ts[s], ts[s + 1]
            dt = t1 - t0
            v0 = model(x, torch.full((b,), float(t0.item()), device=dev), reg, tw)
            x_euler = x + dt * v0
            if s < steps - 1:
                v1 = model(x_euler, torch.full((b,), float(t1.item()), device=dev), reg, tw)
                x = x + 0.5 * dt * (v0 + v1)
            else:
                x = x_euler
        z_norm = unpack_tokens(x.cpu(), trained.orig_shape, grid=trained.grid)
        z = (z_norm.flatten(1) * trained.std + trained.mean[None]).view_as(z_norm)
        outs.append(z)
    return torch.cat(outs, dim=0)


# ---------------------------------------------------------------------------
# Physics-grounded generative evaluation (unified physical run-units)
# ---------------------------------------------------------------------------


def _physical_observables(x: torch.Tensor) -> dict[str, np.ndarray]:
    """Frame-level boiling observables from unified physical tensor (N, 4, H, W).

    Channel 0 is tanh(dfun/0.5), whose zero level set > 0 is identical to dfun > 0.
    """
    vapor = (x[:, 0] > 0).cpu()
    edges = (
        (vapor[:, 1:] != vapor[:, :-1]).sum(dim=(1, 2))
        + (vapor[:, :, 1:] != vapor[:, :, :-1]).sum(dim=(1, 2))
    )
    count = np.array([ndimage.label(v)[1] for v in vapor.numpy()], dtype=np.float64)
    theta = x[:, 1].cpu().double()
    u, v = x[:, 2].cpu().double(), x[:, 3].cpu().double()
    return {
        "vapor_frac": vapor.float().mean(dim=(1, 2)).double().numpy(),
        "interface_len": edges.double().numpy(),
        "bubble_count": count,
        "mean_temp": theta.mean(dim=(1, 2)).numpy(),
        "temp_std": theta.std(dim=(1, 2), unbiased=False).numpy(),
        "ke": (0.5 * (u.pow(2) + v.pow(2))).mean(dim=(1, 2)).numpy(),
    }


def _physical_feature_matrix(x: torch.Tensor, obs: dict[str, np.ndarray],
                             power: torch.Tensor) -> np.ndarray:
    """18-D interpretable physical summary per frame: 6 boiling scalars + 12 log band-powers."""
    slices = band_slices(*x.shape[2:])
    nyq = min(x.shape[2:]) // 2
    slices = [slices[0], slices[1], slice(slices[2].start, nyq + 1)]
    cols = [obs[k] for k in ("vapor_frac", "interface_len", "bubble_count",
                             "mean_temp", "temp_std", "ke")]
    p_np = power.cpu().double().numpy()  # (N, 4, K)
    for c in range(4):
        for sl in slices:
            band_p = p_np[:, c, sl].sum(axis=-1)
            cols.append(np.log10(band_p + 1e-10))
    return np.stack(cols, axis=1)  # (N, 18)


def _frechet_distance(f_real: np.ndarray, f_hat: np.ndarray, eps: float = 1e-5) -> float:
    """Exact Gaussian Fréchet Distance between two (N, D) standardized feature matrices."""
    mu1, mu2 = f_real.mean(0), f_hat.mean(0)
    d = f_real.shape[1]
    cov1 = np.cov(f_real, rowvar=False) + eps * np.eye(d)
    cov2 = np.cov(f_hat, rowvar=False) + eps * np.eye(d)
    covmean = linalg.sqrtm(cov1 @ cov2)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    diff = mu1 - mu2
    return float(max(0.0, diff @ diff + np.trace(cov1 + cov2 - 2.0 * covmean)))


def _unbiased_mmd_rbf(f_real: np.ndarray, f_hat: np.ndarray) -> float:
    """Unbiased multi-scale RBF MMD^2 in standardized 18-D physical feature space."""
    a = torch.from_numpy(f_real).double()
    b = torch.from_numpy(f_hat).double()
    d_aa = torch.cdist(a, a).pow(2)
    d_bb = torch.cdist(b, b).pow(2)
    d_ab = torch.cdist(a, b).pow(2)
    n, m = len(a), len(b)
    if n < 2 or m < 2:
        return float("nan")
    # Standardized 18-D vectors have E[||u-v||^2] ~ 36; multi-scale covers 0.125x..4x.
    scales = (4.5, 9.0, 18.0, 36.0, 72.0, 144.0)
    total = 0.0
    eye_n = torch.eye(n, dtype=torch.bool)
    eye_m = torch.eye(m, dtype=torch.bool)
    for s2 in scales:
        k_aa = torch.exp(-d_aa / (2.0 * s2)).masked_fill(eye_n, 0.0).sum() / (n * (n - 1))
        k_bb = torch.exp(-d_bb / (2.0 * s2)).masked_fill(eye_m, 0.0).sum() / (m * (m - 1))
        k_ab = torch.exp(-d_ab / (2.0 * s2)).mean()
        total += float((k_aa + k_bb - 2.0 * k_ab).item())
    return max(0.0, total / len(scales))


def _batched_radial_power(x: torch.Tensor, batch_size: int = 128,
                          device: torch.device | str = "cpu") -> torch.Tensor:
    dev = torch.device(device)
    chunks = []
    for i in range(0, len(x), batch_size):
        chunks.append(radial_power(x[i:i + batch_size].to(dev)).cpu())
    return torch.cat(chunks, dim=0)


def _compare_distribution(
    x_real: torch.Tensor,
    x_hat: torch.Tensor,
    run_ids: np.ndarray,
    power_real: torch.Tensor,
    power_hat: torch.Tensor,
    obs_real: dict[str, np.ndarray],
    obs_hat: dict[str, np.ndarray],
    feat_real_std: np.ndarray,
    feat_hat_std: np.ndarray,
    field_stds: np.ndarray,
    obs_stds: dict[str, float],
    seed: int = 0,
) -> dict:
    """Compare a candidate sample set `x_hat` (either recon or generated) against `x_real`."""
    uniq_runs = sorted({str(r) for r in run_ids})
    run_arr = np.asarray([str(r) for r in run_ids])
    nyq = min(x_real.shape[2:]) // 2
    raw_slices = band_slices(*x_real.shape[2:])
    # Cap the high-wavenumber band at Nyquist (k <= 64 at 128px), excluding diagonal corners.
    slices = [raw_slices[0], raw_slices[1], slice(raw_slices[2].start, nyq + 1)]

    # 1. Conditional radial power-spectrum Log-RMSE (equal weight per log-spaced scale band).
    psd_lsd_band = {b: {f: [] for f in FIELDS} for b in BANDS}
    for r in uniq_runs:
        m = run_arr == r
        pr = power_real[m].mean(0).double().numpy()  # (4, K)
        ph = power_hat[m].mean(0).double().numpy()
        for c, f in enumerate(FIELDS):
            diff = np.log10((ph[c] + 1e-10) / (pr[c] + 1e-10))
            for b, sl in zip(BANDS, slices):
                psd_lsd_band[b][f].append(float(np.sqrt(np.mean(diff[sl] ** 2))))

    psd_per_field = {
        f: float(np.mean([np.mean(psd_lsd_band[b][f]) for b in BANDS])) for f in FIELDS
    }
    psd_by_band = {
        b: float(np.mean([np.mean(psd_lsd_band[b][f]) for f in FIELDS])) for b in BANDS
    }

    # 2. Conditional 1D Wasserstein on physical boiling observables (normalized by real std).
    obs_w1: dict[str, float] = {}
    for k in obs_real:
        vals = [
            wasserstein_distance(obs_hat[k][run_arr == r], obs_real[k][run_arr == r]) / obs_stds[k]
            for r in uniq_runs
        ]
        obs_w1[k] = float(np.mean(vals))

    # 3. Conditional 1D Wasserstein on pixel field marginals (subsampled evenly per run).
    rng = np.random.default_rng(seed)
    field_w1: dict[str, float] = {}
    for c, f in enumerate(FIELDS):
        vals = []
        for r in uniq_runs:
            xr = x_real[run_arr == r, c].reshape(-1).numpy()
            xh = x_hat[run_arr == r, c].reshape(-1).numpy()
            n_sub = min(32768, len(xr))
            idx = rng.choice(len(xr), size=n_sub, replace=False)
            vals.append(wasserstein_distance(xh[idx], xr[idx]) / field_stds[c])
        field_w1[f] = float(np.mean(vals))

    # 4. Mean vertical boiling profiles alpha(y) and theta(y), relative L2 per run.
    vap_prof_errs, temp_prof_errs = [], []
    for r in uniq_runs:
        m = run_arr == r
        ar = (x_real[m, 0] > 0).float().mean(dim=(0, 2)).numpy()  # (H,)
        ah = (x_hat[m, 0] > 0).float().mean(dim=(0, 2)).numpy()
        tr = x_real[m, 1].float().mean(dim=(0, 2)).numpy()
        th = x_hat[m, 1].float().mean(dim=(0, 2)).numpy()
        vap_prof_errs.append(float(np.linalg.norm(ah - ar) / (np.linalg.norm(ar) + 1e-8)))
        temp_prof_errs.append(float(np.linalg.norm(th - tr) / (np.linalg.norm(tr) + 1e-8)))

    # 5. 18-D physical feature Fréchet distance (global) & unbiased RBF MMD (global + per-run).
    phys_fd = _frechet_distance(feat_real_std, feat_hat_std)
    phys_mmd = _unbiased_mmd_rbf(feat_real_std, feat_hat_std)
    cond_mmds = [
        _unbiased_mmd_rbf(feat_real_std[run_arr == r], feat_hat_std[run_arr == r])
        for r in uniq_runs if int((run_arr == r).sum()) >= 4
    ]
    phys_mmd_cond = float(np.mean(cond_mmds)) if cond_mmds else float("nan")

    return {
        "psd_lsd_mean": float(np.mean(list(psd_per_field.values()))),
        "psd_lsd_per_field": psd_per_field,
        "psd_lsd_by_band": psd_by_band,
        "obs_w1_mean": float(np.mean(list(obs_w1.values()))),
        "obs_w1": obs_w1,
        "field_w1_mean": float(np.mean(list(field_w1.values()))),
        "field_w1": field_w1,
        "vapor_profile_l2": float(np.mean(vap_prof_errs)),
        "temp_profile_l2": float(np.mean(temp_prof_errs)),
        "profile_l2_mean": float(0.5 * (np.mean(vap_prof_errs) + np.mean(temp_prof_errs))),
        "phys_fd": phys_fd,
        "phys_mmd": phys_mmd,
        "phys_mmd_cond": phys_mmd_cond,
        "psd_curve": {
            f: power_hat[:, c].mean(0).double().tolist() for c, f in enumerate(FIELDS)
        },
    }


def evaluate_generation(
    x_real: torch.Tensor,
    x_rec: torch.Tensor,
    x_gen: torch.Tensor,
    run_ids: np.ndarray,
    device: torch.device | str = "cpu",
) -> dict:
    """Evaluate decoded real test latents (`rec`, decoder floor) and generated latents (`gen`)
    against `x_real` in unified physical run-units [tanh(dfun/0.5), theta, u, v]."""
    p_real = _batched_radial_power(x_real, device=device)
    p_rec = _batched_radial_power(x_rec, device=device)
    p_gen = _batched_radial_power(x_gen, device=device)

    obs_real = _physical_observables(x_real)
    obs_rec = _physical_observables(x_rec)
    obs_gen = _physical_observables(x_gen)
    obs_stds = {k: max(float(np.std(v)), 1e-6) for k, v in obs_real.items()}
    field_stds = np.array([max(float(x_real[:, c].std().item()), 1e-6) for c in range(4)])

    f_real = _physical_feature_matrix(x_real, obs_real, p_real)
    f_rec = _physical_feature_matrix(x_rec, obs_rec, p_rec)
    f_gen = _physical_feature_matrix(x_gen, obs_gen, p_gen)
    f_mu = f_real.mean(0, keepdims=True)
    f_sd = np.maximum(f_real.std(0, keepdims=True), 1e-6)
    f_real_s = (f_real - f_mu) / f_sd
    f_rec_s = (f_rec - f_mu) / f_sd
    f_gen_s = (f_gen - f_mu) / f_sd

    rec = _compare_distribution(
        x_real, x_rec, run_ids, p_real, p_rec, obs_real, obs_rec,
        f_real_s, f_rec_s, field_stds, obs_stds, seed=0,
    )
    gen = _compare_distribution(
        x_real, x_gen, run_ids, p_real, p_gen, obs_real, obs_gen,
        f_real_s, f_gen_s, field_stds, obs_stds, seed=1,
    )
    gap = {
        k: float(gen[k] - rec[k])
        for k in ("psd_lsd_mean", "obs_w1_mean", "field_w1_mean",
                  "profile_l2_mean", "phys_fd", "phys_mmd", "phys_mmd_cond")
    }
    return {
        "rec": rec,
        "gen": gen,
        "gap": gap,
        "psd_real": {f: p_real[:, c].mean(0).double().tolist() for c, f in enumerate(FIELDS)},
    }


@torch.no_grad()
def decode_batched(decode_fn: Callable, z: torch.Tensor,
                   phys: torch.Tensor | None = None,
                   batch_size: int = 64, device: torch.device | str = "cuda") -> torch.Tensor:
    """Run an autoencoder decoder in batches and return CPU float32 frames."""
    dev = torch.device(device)
    chunks = []
    for i in range(0, len(z), batch_size):
        zb = z[i:i + batch_size].to(dev)
        xb = decode_fn(zb) if phys is None else decode_fn(zb, phys[i:i + batch_size].to(dev))
        chunks.append(xb.detach().cpu().float())
    return torch.cat(chunks, dim=0)
