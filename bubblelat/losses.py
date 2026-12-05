"""Training losses. A loss takes the model's output dict and the normalized target and
returns a dict of scalars: "loss" is what gets optimized, and any other entries are only logged.
"""

import torch
from torch import nn


class MSE(nn.Module):
    """Mean squared error on normalized fields, with optional per-field weights."""

    def __init__(self, weights: list[float] | None = None):
        super().__init__()
        self.weights = weights

    def forward(self, out: dict, x: torch.Tensor) -> dict[str, torch.Tensor]:
        per_field = (out["xhat"] - x).pow(2).mean(dim=(0, 2, 3))  # (C,)
        if self.weights is None:
            return {"loss": per_field.mean()}
        w = per_field.new_tensor(self.weights)
        return {"loss": (w * per_field).sum() / w.sum()}


class L1(nn.Module):
    """Mean absolute error on normalized fields, with optional per-field weights."""

    def __init__(self, weights: list[float] | None = None):
        super().__init__()
        self.weights = weights

    def forward(self, out: dict, x: torch.Tensor) -> dict[str, torch.Tensor]:
        per_field = (out["xhat"] - x).abs().mean(dim=(0, 2, 3))  # (C,)
        if self.weights is None:
            return {"loss": per_field.mean()}
        w = per_field.new_tensor(self.weights)
        return {"loss": (w * per_field).sum() / w.sum()}


class L1MSE(nn.Module):
    """MSE plus L1 on normalized fields (sharpens interfaces/velocities without L1's thermal bias)."""

    def __init__(self, l1_weight: float = 0.5, weights: list[float] | None = None):
        super().__init__()
        self.l1_weight, self.mse, self.l1 = l1_weight, MSE(weights), L1(weights)

    def forward(self, out: dict, x: torch.Tensor) -> dict[str, torch.Tensor]:
        mse, l1 = self.mse(out, x)["loss"], self.l1(out, x)["loss"]
        return {"loss": mse + self.l1_weight * l1, "mse": mse, "l1": l1}


def _weighted_mean(per_field: torch.Tensor, weights: list[float] | None) -> torch.Tensor:
    if weights is None:
        return per_field.mean()
    w = per_field.new_tensor(weights)
    return (w * per_field).sum() / w.sum()


def _grad_mse_per_field(err: torch.Tensor) -> torch.Tensor:
    dx = (err[..., :, 1:] - err[..., :, :-1]).pow(2).mean(dim=(0, 2, 3))
    dy = (err[..., 1:, :] - err[..., :-1, :]).pow(2).mean(dim=(0, 2, 3))
    return 0.5 * (dx + dy)


class GradMSE(nn.Module):
    """MSE plus finite-difference spatial gradient MSE (sharpens interfaces and boundary layers)."""

    def __init__(self, grad_weight: float = 1.0, weights: list[float] | None = None):
        super().__init__()
        self.grad_weight, self.weights, self.mse = grad_weight, weights, MSE(weights)

    def forward(self, out: dict, x: torch.Tensor) -> dict[str, torch.Tensor]:
        grad = _weighted_mean(_grad_mse_per_field(out["xhat"] - x), self.weights)
        mse = self.mse(out, x)["loss"]
        return {"loss": mse + self.grad_weight * grad, "mse": mse, "grad": grad}


class FocalFreqGradMSE(nn.Module):
    """MSE + Focal Frequency Loss (Jiang et al., ICCV 2021) + mild spatial gradient MSE.

    Dynamically weights Fourier modes by their normalized residual amplitude |F(xhat)-F(x)|^alpha
    (detached), concentrating gradient on whichever mid/high wavenumbers lag behind.
    """

    def __init__(self, ffl_weight: float = 2.0, alpha: float = 1.0, grad_weight: float = 0.25,
                 weights: list[float] | None = None):
        super().__init__()
        self.ffl_weight, self.alpha = ffl_weight, alpha
        self.grad_weight, self.weights, self.mse = grad_weight, weights, MSE(weights)

    def forward(self, out: dict, x: torch.Tensor) -> dict[str, torch.Tensor]:
        err = out["xhat"] - x
        dist2 = torch.view_as_real(torch.fft.rfft2(err, norm="ortho")).pow(2).sum(-1)
        with torch.no_grad():
            w = dist2.add(1e-8).pow(0.5 * self.alpha)
            w = w / w.amax(dim=(2, 3), keepdim=True).clamp(min=1e-8)
        ffl = _weighted_mean((w * dist2).mean(dim=(0, 2, 3)), self.weights)
        grad = _weighted_mean(_grad_mse_per_field(err), self.weights)
        mse = self.mse(out, x)["loss"]
        loss = mse + self.ffl_weight * ffl + self.grad_weight * grad
        return {"loss": loss, "mse": mse, "ffl": ffl, "grad": grad}


class VRMSECombo(nn.Module):
    """Per-frame VRMSE + mild spatial gradient MSE + mild L1, with optional per-field weights.

    Per-frame VRMSE is affine-invariant (identical in normalized and physical units), weighting
    every boiling regime equally instead of letting high-variance subcooled runs dominate MSE.
    """

    def __init__(self, grad_weight: float = 0.25, l1_weight: float = 0.25,
                 weights: list[float] | None = None):
        super().__init__()
        self.grad_weight, self.l1_weight, self.weights = grad_weight, l1_weight, weights

    def forward(self, out: dict, x: torch.Tensor) -> dict[str, torch.Tensor]:
        err = out["xhat"] - x
        mse_bc = err.pow(2).mean(dim=(2, 3))
        var_bc = x.var(dim=(2, 3), unbiased=False).clamp(min=1e-3)
        vrmse = _weighted_mean((mse_bc / var_bc).add(1e-8).sqrt().mean(dim=0), self.weights)
        grad = _weighted_mean(_grad_mse_per_field(err), self.weights)
        l1 = _weighted_mean(err.abs().mean(dim=(0, 2, 3)), self.weights)
        loss = vrmse + self.grad_weight * grad + self.l1_weight * l1
        return {"loss": loss, "vrmse": vrmse, "grad": grad, "l1": l1}


class SpectralMSE(nn.Module):
    """MSE plus smoothed complex Fourier L1 (penalizes mid/high-wavenumber amplitudes directly)."""

    def __init__(self, spec_weight: float = 0.25, weights: list[float] | None = None):
        super().__init__()
        self.spec_weight, self.mse = spec_weight, MSE(weights)

    def forward(self, out: dict, x: torch.Tensor) -> dict[str, torch.Tensor]:
        err = out["xhat"] - x
        fft = torch.view_as_real(torch.fft.rfft2(err, norm="ortho"))
        spec = fft.pow(2).sum(-1).add(1e-8).sqrt().mean()
        mse = self.mse(out, x)["loss"]
        return {"loss": mse + self.spec_weight * spec, "mse": mse, "spec": spec}


class BetaVAE(nn.Module):
    """MSE + beta * KL(q(z|x) || N(0, I)) (Higgins et al. 2017), for models that return "mu" and
    "logvar". The KL is in nats per data element (summed over the latent, divided by C*H*W), the
    same normalization as the MSE; in these units beta = 2 is the ELBO of a unit-variance decoder.
    """

    def __init__(self, beta: float = 0.01, weights: list[float] | None = None):
        super().__init__()
        self.beta, self.mse = beta, MSE(weights)

    def forward(self, out: dict, x: torch.Tensor) -> dict[str, torch.Tensor]:
        mu, logvar = out["mu"], out["logvar"]
        kl = 0.5 * (mu.pow(2) + logvar.exp() - 1 - logvar).flatten(1).sum(1).mean() / x[0].numel()
        mse = self.mse(out, x)["loss"]
        return {"loss": mse + self.beta * kl, "mse": mse, "kl": kl}
