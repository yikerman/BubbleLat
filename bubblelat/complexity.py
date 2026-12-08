"""Architecture-agnostic black-box complexity metrics for latent manifolds.

Evaluates any autoencoder purely through its input/output maps E: X -> Z and D: Z -> X
(plus saved latent point clouds z = E(x)), making no assumptions about internal network
weights or spatial latent grid layout. Every latent metric uses global scalar standardization
so results are invariant to latent scale and orthogonal rotations across POD, ConvAE, and ViT.

Three metric families:
  1. `manifold_metrics`: latent point-cloud geometry (TwoNN intrinsic dimension with temporal
     decorrelation, RankMe effective rank, folding ratio, sliced W2 to N(0, I), excess kurtosis).
  2. `spectral_sensitivity`: encoder input-output frequency alignment eta(k) under physical 2D
     Fourier low-pass filtering F_k(x).
  3. `decoder_robustness`: physical VRMSE & vapor IoU degradation under variance-preserving
     isotropic latent noise, plus local tangent-vs-normal Jacobian amplification gamma_perp.

Standalone on saved `latents.npz` (z-only manifold metrics):
    uv run python -m bubblelat.complexity outputs/latents_hpc3/*/latents.npz
"""

import sys
from collections.abc import Callable

import numpy as np
import torch
from scipy.stats import norm

from .data import FIELDS, transform_dfun
from .metrics import mask_iou

DEFAULT_KS = (2, 4, 8, 12, 16, 24, 32, 48, 64)
DEFAULT_SIGMAS = (0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5)
DEFAULT_DTS = (1, 2, 4, 8, 16, 32)
DEFAULT_SHIFTS = (1, 2, 4, 8)


def to_tensor(x: np.ndarray | torch.Tensor, device: str | torch.device = "cpu") -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.detach().to(device=device, dtype=torch.float32)
    return torch.from_numpy(np.asarray(x, dtype=np.float32)).to(device=device)


def fit_latent_stats(z: np.ndarray | torch.Tensor) -> tuple[torch.Tensor, float]:
    """Global mean vector (m,) and scalar RMS std so E[||(z - mean) / std||^2] = m."""
    zt = to_tensor(z).flatten(1)
    # Chunked float64 accumulation: a full float64 copy of 8x-ratio train latents (52k x 8192)
    # plus its centered copy exceeds host RAM.
    chunks = zt.split(4096)
    mean = sum(c.double().sum(0) for c in chunks) / len(zt)
    sq = sum(float((c.double() - mean).pow(2).sum()) for c in chunks)
    std = max((sq / zt.numel()) ** 0.5, 1e-12)
    return mean.float(), std


def _decorrelation_mask(run: np.ndarray | None, t: np.ndarray | None, min_dt: int,
                        n: int, device: torch.device) -> torch.Tensor:
    """Boolean (n, n) mask of invalid neighbor pairs (self or same-run within min_dt)."""
    mask = torch.eye(n, dtype=torch.bool, device=device)
    if run is None or t is None or min_dt <= 0:
        return mask
    _, run_ids = np.unique(np.asarray(run), return_inverse=True)
    rid = torch.from_numpy(run_ids).to(device)
    tt = torch.from_numpy(np.asarray(t, dtype=np.int64)).to(device)
    return mask | ((rid[:, None] == rid[None, :]) & ((tt[:, None] - tt[None, :]).abs() < min_dt))


def twonn_id(z: np.ndarray | torch.Tensor, run: np.ndarray | None = None,
             t: np.ndarray | None = None, min_dt: int = 64, trim: float = 0.1,
             max_n: int = 4096, device: str | torch.device | None = None) -> float:
    """TwoNN intrinsic dimension (Facco et al. 2017) with temporal-decorrelation masking.

    Excludes same-run neighbors with |t_i - t_j| < min_dt so trajectory continuity does not
    collapse the estimate toward 1D. Uses the standard trimmed OLS slope through the origin.
    """
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    zf = to_tensor(z).flatten(1)
    if len(zf) > max_n:
        idx = np.linspace(0, len(zf) - 1, max_n, dtype=int)
        zf = zf[idx]
        run = np.asarray(run)[idx] if run is not None else None
        t = np.asarray(t)[idx] if t is not None else None
    zf = zf.to(dev)
    # Exact pairwise Euclidean distance without matrix-multiply cancellation near r1 -> 0.
    dist = torch.cdist(zf, zf, compute_mode="donot_use_mm_for_euclid_dist")
    invalid = _decorrelation_mask(run, t, min_dt, len(zf), dev)
    dist.masked_fill_(invalid, float("inf"))

    vals = torch.topk(dist, k=2, largest=False, dim=1).values
    r1, r2 = vals[:, 0], vals[:, 1]
    ok = torch.isfinite(r2) & (r1 > 1e-12) & (r2 > r1)
    mu = (r2[ok] / r1[ok]).sort().values.double().cpu().numpy()
    n = len(mu)
    if n < 16:
        return float("nan")
    keep = max(round(n * (1.0 - trim)), 2)
    x = np.log(mu[:keep])
    f_emp = (np.arange(keep, dtype=np.float64) + 1.0) / (n + 1.0)
    y = -np.log(1.0 - f_emp)
    return float(np.dot(x, y) / max(np.dot(x, x), 1e-12))


def rankme_and_pr(z: np.ndarray | torch.Tensor, max_n: int = 8192,
                  device: str | torch.device | None = None) -> tuple[float, float]:
    """Effective linear rank (RankMe, Garrido et al. 2023) and covariance participation ratio."""
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    zf = to_tensor(z).flatten(1)
    if len(zf) > max_n:
        zf = zf[np.linspace(0, len(zf) - 1, max_n, dtype=int)]
    zc = zf.to(dev)
    zc = zc - zc.mean(0, keepdim=True)
    # Exact singular values via the smaller Gram matrix (n x n or m x m) in float64.
    n, m = zc.shape
    gram = (zc @ zc.T if n <= m else zc.T @ zc).double()
    lam = torch.linalg.eigvalsh(gram).clamp(min=0.0)
    s = lam.sqrt()
    p = s / s.sum().clamp(min=1e-12)
    rankme = float(torch.exp(-(p * (p + 1e-12).log()).sum()).item())
    pr = float((lam.sum().pow(2) / lam.pow(2).sum().clamp(min=1e-24)).item())
    return rankme, pr


def gaussian_diagnostics(z_std: np.ndarray | torch.Tensor, n_proj: int = 256,
                         seed: int = 0) -> tuple[float, float]:
    """Rotation-invariant Sliced W2 to N(0, I) and mean 1D excess kurtosis of standardized z."""
    zf = to_tensor(z_std).flatten(1).double()
    n, m = zf.shape
    gen = torch.Generator().manual_seed(seed)
    u = torch.randn(m, n_proj, generator=gen, dtype=torch.float64)
    u = u / u.norm(dim=0, keepdim=True).clamp(min=1e-12)
    proj = (zf @ u).numpy()  # (N, n_proj)

    q = norm.ppf((np.arange(n, dtype=np.float64) + 0.5) / n)
    proj_sorted = np.sort(proj, axis=0)
    sliced_w2 = float(np.sqrt(np.mean((proj_sorted - q[:, None]) ** 2)))

    centered = proj - proj.mean(axis=0, keepdims=True)
    m2 = np.mean(centered**2, axis=0)
    m4 = np.mean(centered**4, axis=0)
    kurt = float(np.mean(m4 / np.maximum(m2**2, 1e-24) - 3.0))
    return sliced_w2, kurt


def manifold_metrics(z_eval: np.ndarray | torch.Tensor,
                     z_ref: np.ndarray | torch.Tensor | None = None,
                     run: np.ndarray | None = None, t: np.ndarray | None = None,
                     min_dt: int = 64, device: str | torch.device | None = None) -> dict[str, float]:
    """All z-only latent manifold complexity metrics."""
    mean, std = fit_latent_stats(z_eval if z_ref is None else z_ref)
    z_std = (to_tensor(z_eval).flatten(1) - mean) / std
    id_est = twonn_id(z_std, run=run, t=t, min_dt=min_dt, device=device)
    rankme, pr = rankme_and_pr(z_std, device=device)
    sw2, kurt = gaussian_diagnostics(z_std)
    return {
        "twonn_id": id_est,
        "rankme": rankme,
        "part_ratio": pr,
        "folding_ratio": rankme / max(id_est, 1e-8),
        "folding_pr": pr / max(id_est, 1e-8),
        "sliced_w2": sw2,
        "excess_kurtosis": kurt,
        "latent_std": std,
    }


def lowpass_2d(x: torch.Tensor, k: float) -> torch.Tensor:
    """Isotropic 2D Fourier low-pass filter keeping wavenumbers |k_vec| <= k (cycles/domain)."""
    h, w = x.shape[-2:]
    ky = torch.fft.fftfreq(h, 1.0 / h, device=x.device)[:, None]
    kx = torch.fft.rfftfreq(w, 1.0 / w, device=x.device)[None, :]
    mask = (ky.pow(2) + kx.pow(2)).sqrt() <= k
    return torch.fft.irfft2(torch.fft.rfft2(x) * mask, s=(h, w))


def _encode_batched(encode_fn: Callable, x: torch.Tensor, batch_size: int,
                    device: torch.device, phys: torch.Tensor | None = None) -> torch.Tensor:
    outs = []
    with torch.no_grad():
        for i in range(0, len(x), batch_size):
            xb = x[i:i + batch_size].to(device)
            zb = encode_fn(xb) if phys is None else encode_fn(xb, phys[i:i + batch_size].to(device))
            outs.append(zb.flatten(1).cpu())
    return torch.cat(outs, dim=0)


def spectral_sensitivity(encode_phys: Callable, x_phys: torch.Tensor,
                         ks: tuple[int, ...] = DEFAULT_KS, batch_size: int = 32,
                         device: str | torch.device | None = None,
                         phys: torch.Tensor | None = None) -> dict[str, object]:
    """Input-output frequency sensitivity eta(k) = E[||E(x) - E(F_k(x))||^2] / Var(E(x)).

    `encode_phys` maps physical run-unit frames (B, 4, H, W) to raw latent tensors.
    """
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    z0 = _encode_batched(encode_phys, x_phys, batch_size, dev, phys=phys).double()
    z_var = float((z0 - z0.mean(0)).pow(2).sum(1).mean().clamp(min=1e-12).item())

    eta = {}
    for k in ks:
        x_lp = lowpass_2d(x_phys.to(dev), float(k)).cpu()
        zk = _encode_batched(encode_phys, x_lp, batch_size, dev, phys=phys).double()
        eta[int(k)] = float((z0 - zk).pow(2).sum(1).mean().item() / z_var)
    return {
        "eta_by_k": eta,
        "eta_k4": eta.get(4, float("nan")),
        "eta_k16": eta.get(16, float("nan")),
        "eta_k32": eta.get(32, float("nan")),
    }


def unify_physical(x_run: torch.Tensor, dfun_is_phase: bool) -> torch.Tensor:
    """Convert run-unit (B, 4, H, W) into unified physical channels [tanh(dfun/0.5), theta, u, v]."""
    out = x_run.clone()
    if not dfun_is_phase:
        out[:, 0] = transform_dfun(out[:, 0], "tanh:0.5")
    return out


def _vrmse_against(pred: torch.Tensor, target: torch.Tensor,
                   ref_var: torch.Tensor) -> tuple[float, list[float]]:
    """Mean and per-field VRMSE using fixed ground-truth per-frame spatial variance `ref_var`."""
    mse = (pred - target).pow(2).mean(dim=(2, 3))  # (B, C)
    per_field = (mse / (ref_var + 1e-7)).sqrt().mean(dim=0)  # (C,)
    return float(per_field.mean().item()), [float(v) for v in per_field]


def _decode_batched(decode_fn: Callable, z: torch.Tensor, z_shape: tuple[int, ...],
                    batch_size: int, device: torch.device,
                    phys: torch.Tensor | None = None) -> torch.Tensor:
    outs = []
    with torch.no_grad():
        for i in range(0, len(z), batch_size):
            zb = z[i:i + batch_size].to(device).view(-1, *z_shape)
            xb = decode_fn(zb) if phys is None else decode_fn(zb, phys[i:i + batch_size].to(device))
            outs.append(xb.cpu())
    return torch.cat(outs, dim=0)


def decoder_robustness(
    encode_phys: Callable,
    decode_phys: Callable,
    x_phys: torch.Tensor,
    dfun_is_phase: bool,
    z_mean: torch.Tensor,
    z_std: float,
    z_cloud: torch.Tensor,
    cloud_run: np.ndarray | None = None,
    cloud_t: np.ndarray | None = None,
    probe_run: np.ndarray | None = None,
    probe_t: np.ndarray | None = None,
    phys: torch.Tensor | None = None,
    sigmas: tuple[float, ...] = DEFAULT_SIGMAS,
    n_noise_draws: int = 4,
    sigma_tan: float = 0.05,
    d_tan: int = 16,
    k_nn: int = 64,
    n_tan_draws: int = 8,
    min_dt: int = 64,
    batch_size: int = 32,
    seed: int = 0,
    device: str | torch.device | None = None,
) -> dict[str, object]:
    """Isotropic noise-degradation curve and local tangent-vs-normal sensitivity ratio gamma_perp."""
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    gt_u = unify_physical(x_phys, dfun_is_phase=False)
    ref_var = gt_u.var(dim=(2, 3), unbiased=False)  # (N, 4)

    with torch.no_grad():
        p0 = None if phys is None else phys[:1].to(dev)
        sample_z = encode_phys(x_phys[:1].to(dev)) if p0 is None else encode_phys(x_phys[:1].to(dev), p0)
    z_shape = tuple(sample_z.shape[1:])
    z0 = _encode_batched(encode_phys, x_phys, batch_size, dev, phys=phys)  # (N, m)
    n, m = z0.shape
    mean_f = z_mean.to(dtype=torch.float32).flatten()
    sigma_norm = z_std * float(np.sqrt(m))

    x0_u = unify_physical(_decode_batched(decode_phys, z0, z_shape, batch_size, dev, phys=phys), dfun_is_phase)

    # (a) Variance-preserving isotropic noise degradation curve
    gen = torch.Generator().manual_seed(seed)
    curve_gt, curve_shift, curve_iou, curve_fields = {}, {}, {}, {}
    for sig in sigmas:
        if sig == 0.0:
            v_gt, f_gt = _vrmse_against(x0_u, gt_u, ref_var)
            iou = float(mask_iou(x0_u[:, 0] > 0, gt_u[:, 0] > 0).mean().item())
            curve_gt[sig], curve_shift[sig], curve_iou[sig], curve_fields[sig] = v_gt, 0.0, iou, f_gt
            continue
        v_gt_acc, v_sh_acc, iou_acc = 0.0, 0.0, 0.0
        f_acc = np.zeros(len(FIELDS), dtype=np.float64)
        alpha = float(np.sqrt(max(1.0 - sig**2, 0.0)))
        for _ in range(n_noise_draws):
            eps = torch.randn((n, m), generator=gen, dtype=torch.float32)
            z_sig = mean_f + alpha * (z0 - mean_f) + sig * z_std * eps
            xs_u = unify_physical(
                _decode_batched(decode_phys, z_sig, z_shape, batch_size, dev, phys=phys), dfun_is_phase
            )
            vg, fg = _vrmse_against(xs_u, gt_u, ref_var)
            vs, _ = _vrmse_against(xs_u, x0_u, ref_var)
            v_gt_acc += vg
            v_sh_acc += vs
            f_acc += np.asarray(fg)
            iou_acc += float(mask_iou(xs_u[:, 0] > 0, gt_u[:, 0] > 0).mean().item())
        curve_gt[sig] = v_gt_acc / n_noise_draws
        curve_shift[sig] = v_sh_acc / n_noise_draws
        curve_iou[sig] = iou_acc / n_noise_draws
        curve_fields[sig] = (f_acc / n_noise_draws).tolist()

    # (b) Local tangent vs. normal perturbation sensitivity at sigma_tan
    zc_std = ((to_tensor(z_cloud).flatten(1) - mean_f) / z_std).to(dev)
    zp_std = ((z0 - mean_f) / z_std).to(dev)
    dist = torch.cdist(zp_std, zc_std, compute_mode="donot_use_mm_for_euclid_dist")
    if cloud_run is not None and cloud_t is not None and probe_run is not None and probe_t is not None:
        all_runs = np.concatenate([np.asarray(probe_run), np.asarray(cloud_run)])
        _, inv = np.unique(all_runs, return_inverse=True)
        pr_id = torch.from_numpy(inv[:n]).to(dev)
        cl_id = torch.from_numpy(inv[n:]).to(dev)
        pr_t = torch.from_numpy(np.asarray(probe_t, dtype=np.int64)).to(dev)
        cl_t = torch.from_numpy(np.asarray(cloud_t, dtype=np.int64)).to(dev)
        invalid = (pr_id[:, None] == cl_id[None, :]) & ((pr_t[:, None] - cl_t[None, :]).abs() < min_dt)
        dist.masked_fill_(invalid, float("inf"))
    k_eff = min(k_nn, len(zc_std) - 1)
    nn_idx = torch.topk(dist, k=k_eff, largest=False, dim=1).indices  # (N, k)
    nbrs = zc_std[nn_idx]  # (N, k, m)
    nbrs = nbrs - nbrs.mean(dim=1, keepdim=True)
    # Local SVD per probe point in batches to find the d_tan-dimensional tangent basis
    d_eff = min(d_tan, k_eff - 1, m - 1)
    v_tan = torch.linalg.svd(nbrs, full_matrices=False).Vh[:, :d_eff, :].cpu()  # (N, d_eff, m)

    s_tan_v, s_norm_v = 0.0, 0.0
    s_tan_l2, s_norm_l2 = 0.0, 0.0
    step = sigma_tan * sigma_norm
    for _ in range(n_tan_draws):
        g = torch.randn((n, m), generator=gen, dtype=torch.float32)
        proj = torch.einsum("ndm,nm->nd", v_tan, g)
        g_tan = torch.einsum("nd,ndm->nm", proj, v_tan)
        g_norm = g - g_tan
        u_tan = g_tan / g_tan.norm(dim=1, keepdim=True).clamp(min=1e-12)
        u_norm = g_norm / g_norm.norm(dim=1, keepdim=True).clamp(min=1e-12)

        xt_u = unify_physical(
            _decode_batched(decode_phys, z0 + step * u_tan, z_shape, batch_size, dev, phys=phys),
            dfun_is_phase,
        )
        xn_u = unify_physical(
            _decode_batched(decode_phys, z0 + step * u_norm, z_shape, batch_size, dev, phys=phys),
            dfun_is_phase,
        )
        vt, _ = _vrmse_against(xt_u, x0_u, ref_var)
        vn, _ = _vrmse_against(xn_u, x0_u, ref_var)
        s_tan_v += vt / sigma_tan
        s_norm_v += vn / sigma_tan
        s_tan_l2 += float((xt_u - x0_u).flatten(1).norm(dim=1).mean().item() / sigma_tan)
        s_norm_l2 += float((xn_u - x0_u).flatten(1).norm(dim=1).mean().item() / sigma_tan)

    s_tan_v /= n_tan_draws
    s_norm_v /= n_tan_draws
    s_tan_l2 /= n_tan_draws
    s_norm_l2 /= n_tan_draws

    return {
        "noise_vrmse_gt": curve_gt,
        "noise_vrmse_shift": curve_shift,
        "noise_vapor_iou": curve_iou,
        "noise_fields_gt": curve_fields,
        "clean_vrmse": curve_gt.get(0.0, float("nan")),
        "clean_vapor_iou": curve_iou.get(0.0, float("nan")),
        "noise_vrmse_010": curve_gt.get(0.1, float("nan")),
        "noise_shift_010": curve_shift.get(0.1, float("nan")),
        "noise_iou_010": curve_iou.get(0.1, float("nan")),
        "s_tan": s_tan_v,
        "s_norm": s_norm_v,
        "gamma_perp": s_norm_v / max(s_tan_v, 1e-12),
        "gamma_perp_l2": s_norm_l2 / max(s_tan_l2, 1e-12),
        "d_tan": d_eff,
        "sigma_tan": sigma_tan,
    }


def temporal_continuity(
    z_seq: torch.Tensor,
    z_std: float,
    x_seq: torch.Tensor | None = None,
    decode_phys: Callable | None = None,
    dfun_is_phase: bool = False,
    z_shape: tuple[int, ...] | None = None,
    phys_seq: torch.Tensor | None = None,
    dts: tuple[int, ...] = DEFAULT_DTS,
    interp_dts: tuple[int, ...] = (2, 4, 8),
    batch_size: int = 32,
    device: str | torch.device | None = None,
) -> dict[str, object]:
    """Naive physics-continuity metrics on contiguous trajectory segments z_seq of shape (R, T, m).

    Measures:
      - step_dist[dt]: RMS step ||z_{t+dt} - z_t|| / sqrt(2 * Var(z)) (0 = identical, 1 = random).
      - turn_cos[dt]: mean cosine similarity between consecutive steps (1 = straight, 0 = 90 deg).
      - accel_ratio[dt]: RMS ||z_{t+dt} - 2 z_t + z_{t-dt}|| / RMS ||z_{t+dt} - z_t|| (0 = linear).
      - lip_cv_dt1 / lip_p95_p50_dt1: temporal stretch jitter of ||dz||/||dx|| at dt=1 (with x_seq).
      - interp_vrmse[dt] & interp_excess[dt]: decoded latent-midpoint VRMSE vs ground truth x_{t+dt}
        (if decode_phys and x_seq are provided).
    """
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    zf = z_seq.flatten(2).double()  # (R, T, m)
    r_runs, t_len, m = zf.shape
    denom = float(np.sqrt(2.0 * m) * max(z_std, 1e-12))

    step_dist, turn_cos, accel_ratio = {}, {}, {}
    for dt in dts:
        if 2 * dt >= t_len:
            continue
        dz = zf[:, dt:] - zf[:, :-dt]  # (R, T-dt, m)
        step_rms = float(dz.pow(2).sum(-1).mean().sqrt().item())
        step_dist[int(dt)] = step_rms / denom

        a, b = dz[:, :-dt], dz[:, dt:]
        cos = (a * b).sum(-1) / (a.norm(dim=-1).clamp(min=1e-12) * b.norm(dim=-1).clamp(min=1e-12))
        turn_cos[int(dt)] = float(cos.mean().item())

        d2 = b - a  # z_{t+dt} - 2 z_t + z_{t-dt}
        acc_rms = float(d2.pow(2).sum(-1).mean().sqrt().item())
        accel_ratio[int(dt)] = acc_rms / max(step_rms, 1e-12)

    out: dict[str, object] = {
        "step_dist": step_dist,
        "turn_cos": turn_cos,
        "accel_ratio": accel_ratio,
        "step_dt1": step_dist.get(1, float("nan")),
        "step_dt8": step_dist.get(8, float("nan")),
        "turn_cos_dt1": turn_cos.get(1, float("nan")),
        "turn_cos_dt4": turn_cos.get(4, float("nan")),
        "accel_dt1": accel_ratio.get(1, float("nan")),
    }

    if x_seq is not None:
        # Per-step physical norms in unified standardized space for dt=1 temporal Lipschitz jitter
        xu = unify_physical(x_seq.flatten(0, 1), dfun_is_phase=False).unflatten(0, (r_runs, t_len))
        ch_std = xu.std(dim=(0, 1, 3, 4), keepdim=True).clamp(min=1e-6)
        xn = (xu / ch_std).flatten(2).double()  # (R, T, D)
        dx1 = (xn[:, 1:] - xn[:, :-1]).norm(dim=-1)
        dz1 = (zf[:, 1:] - zf[:, :-1]).norm(dim=-1)
        ratios = (dz1 / dx1.clamp(min=1e-8)).flatten().numpy()
        p50, p95 = float(np.percentile(ratios, 50)), float(np.percentile(ratios, 95))
        out["lip_cv_dt1"] = float(np.std(ratios) / max(np.mean(ratios), 1e-12))
        out["lip_p95_p50_dt1"] = p95 / max(p50, 1e-12)

        if decode_phys is not None and z_shape is not None:
            # Evaluate decoded midpoint D(0.5 * (z_t + z_{t+2*dt})) vs true x_{t+dt}
            interp_vrmse, interp_excess, interp_iou = {}, {}, {}
            for dt in interp_dts:
                if 2 * dt >= t_len:
                    continue
                idx = np.linspace(0, t_len - 2 * dt - 1, min(32, t_len - 2 * dt), dtype=int)
                z_a = z_seq[:, idx].flatten(0, 1)
                z_b = z_seq[:, idx + 2 * dt].flatten(0, 1)
                z_mid_true = z_seq[:, idx + dt].flatten(0, 1)
                z_mid_lin = 0.5 * (z_a + z_b)
                x_mid_gt = xu[:, idx + dt].flatten(0, 1)
                ref_var = x_mid_gt.var(dim=(2, 3), unbiased=False)

                p_mid = None if phys_seq is None else phys_seq[:, idx + dt].flatten(0, 1)
                pred_lin = unify_physical(
                    _decode_batched(decode_phys, z_mid_lin.flatten(1), z_shape, batch_size, dev, phys=p_mid),
                    dfun_is_phase,
                )
                pred_true = unify_physical(
                    _decode_batched(decode_phys, z_mid_true.flatten(1), z_shape, batch_size, dev, phys=p_mid),
                    dfun_is_phase,
                )
                v_lin, _ = _vrmse_against(pred_lin, x_mid_gt, ref_var)
                v_true, _ = _vrmse_against(pred_true, x_mid_gt, ref_var)
                interp_vrmse[int(dt)] = v_lin
                interp_excess[int(dt)] = v_lin - v_true
                iou_mid = mask_iou(pred_lin[:, 0] > 0, x_mid_gt[:, 0] > 0).mean().item()
                interp_iou[int(dt)] = float(iou_mid)
            out["interp_vrmse"] = interp_vrmse
            out["interp_excess"] = interp_excess
            out["interp_iou"] = interp_iou
            out["interp_vrmse_dt4"] = interp_vrmse.get(4, float("nan"))
            out["interp_excess_dt4"] = interp_excess.get(4, float("nan"))
            out["interp_vrmse_dt8"] = interp_vrmse.get(8, float("nan"))
            out["interp_excess_dt8"] = interp_excess.get(8, float("nan"))

    return out


def shift_sensitivity(
    encode_phys: Callable,
    x_phys: torch.Tensor,
    z_std: float,
    shifts: tuple[int, ...] = DEFAULT_SHIFTS,
    batch_size: int = 32,
    device: str | torch.device | None = None,
    phys: torch.Tensor | None = None,
) -> dict[str, object]:
    """Normalized latent jump under small horizontal spatial shifts x -> roll(x, s) along width."""
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    z0 = _encode_batched(encode_phys, x_phys, batch_size, dev, phys=phys).double()
    m = z0.shape[1]
    denom = float(np.sqrt(2.0 * m) * max(z_std, 1e-12))

    by_shift = {}
    for s in shifts:
        xs = torch.roll(x_phys, shifts=int(s), dims=-1)
        zs = _encode_batched(encode_phys, xs, batch_size, dev, phys=phys).double()
        by_shift[int(s)] = float((z0 - zs).pow(2).sum(-1).mean().sqrt().item() / denom)
    return {"shift_by_px": by_shift, "shift_1px": by_shift.get(1, float("nan")),
            "shift_4px": by_shift.get(4, float("nan"))}


def evaluate_npz(path: str, min_dt: int = 64) -> dict[str, float]:
    """Run all z-only manifold complexity metrics on a saved `latents.npz` file."""
    data = dict(np.load(path))
    return manifold_metrics(
        z_eval=data["test/z"],
        z_ref=data["train/z"],
        run=data["test/run"],
        t=data["test/t"],
        min_dt=min_dt,
    )


if __name__ == "__main__":
    for path in sys.argv[1:]:
        print(path)
        for name, val in evaluate_npz(path).items():
            print(f"  {name:20s} {val: .4f}")
