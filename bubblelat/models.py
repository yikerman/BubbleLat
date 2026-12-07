"""Autoencoders. Every model maps x (B, C, H, W) to a latent z and back to a reconstruction.

To add a model, subclass `Autoencoder` and implement `encode` and `decode`. Anything
extra a loss needs (for a VAE, mu and logvar) goes in the dict that `forward` returns.
"""

import math
from collections.abc import Callable

import torch
import torch.nn.functional as F
from timm.layers.pos_embed_sincos import build_sincos2d_pos_embed
from timm.models.vision_transformer import Block
from torch import nn

from .data import PHYS_DIM


class Autoencoder(nn.Module):
    # Values the encoder head emits per latent element: 1 for a point code, 2 for GaussianLatent.
    latent_moments = 1

    def init_from_data(self, train_frames: Callable[[int], torch.Tensor]) -> None:
        """Closed-form initialization, called once before any other use. `train_frames(n)`
        returns n evenly spaced normalized training frames (n, C, H, W). Nothing by default."""

    def init_phys_stats(self, train_phys: torch.Tensor) -> None:
        """Record training-split mean/std of dimensionless PDE parameters if conditioned."""

    def encode(self, x: torch.Tensor, phys: torch.Tensor | None = None) -> torch.Tensor:
        raise NotImplementedError

    def decode(self, z: torch.Tensor, phys: torch.Tensor | None = None) -> torch.Tensor:
        raise NotImplementedError

    def forward(self, x: torch.Tensor, phys: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        z = self.encode(x, phys)
        return {"z": z, "xhat": self.decode(z, phys)}


class Downsample(Autoencoder):
    """Baseline with no parameters: average-pool by `factor`, then nearest-neighbor upsample."""

    def __init__(self, factor: int = 4):
        super().__init__()
        self.factor = factor

    def encode(self, x, phys=None):
        return F.avg_pool2d(x, self.factor)

    def decode(self, z, phys=None):
        return F.interpolate(z, scale_factor=self.factor, mode="nearest")


class POD(Autoencoder):
    """Proper orthogonal decomposition (PCA): project onto the top `rank` modes of `snapshots`
    training frames. The optimal linear autoencoder for MSE (Baldi & Hornik 1989), so it is the
    floor any learned model of the same latent size has to beat. Fitted in closed form, so run
    `test`, not `fit`.
    """

    def __init__(self, rank: int = 1024, snapshots: int = 8192):
        super().__init__()
        self.rank, self.snapshots = rank, snapshots
        self.register_buffer("mean", torch.empty(0))   # (D,)
        self.register_buffer("modes", torch.empty(0))  # (rank, D), orthonormal rows

    def init_from_data(self, train_frames):
        x = train_frames(self.snapshots)
        assert len(x) > self.rank, f"POD rank {self.rank} needs more than {len(x)} snapshots"
        self.shape = x.shape[1:]
        x = x.flatten(1)
        self.mean = x.mean(0)
        self.modes = torch.linalg.svd(x - self.mean, full_matrices=False).Vh[:self.rank]

    def encode(self, x, phys=None):
        return (x.flatten(1) - self.mean) @ self.modes.T

    def decode(self, z, phys=None):
        return (z @ self.modes + self.mean).unflatten(1, self.shape)


def conv_block(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1), nn.GroupNorm(8, c_out), nn.GELU(),
                         nn.Conv2d(c_out, c_out, 3, padding=1), nn.GroupNorm(8, c_out), nn.GELU())


class ConvAE(Autoencoder):
    """Plain CNN autoencoder. Each entry of `channels` halves the resolution once."""

    def __init__(self, in_channels: int = 4, channels: tuple[int, ...] = (32, 64, 128),
                 latent_channels: int = 4):
        super().__init__()
        channels = list(channels)
        enc, c = [], in_channels
        for c_out in channels:
            enc += [conv_block(c, c_out), nn.AvgPool2d(2)]
            c = c_out
        self.encoder = nn.Sequential(*enc, nn.Conv2d(c, self.latent_moments * latent_channels, 1))

        dec = [nn.Conv2d(latent_channels, channels[-1], 1)]
        for c_in, c_out in zip(channels[::-1], channels[::-1][1:] + [channels[0]]):
            dec += [nn.Upsample(scale_factor=2, mode="nearest"), conv_block(c_in, c_out)]
        self.decoder = nn.Sequential(*dec, nn.Conv2d(channels[0], in_channels, 1))

    def encode(self, x, phys=None):
        return self.encoder(x)

    def decode(self, z, phys=None):
        return self.decoder(z)


class GaussianLatent(Autoencoder):
    """Mixin that turns a backbone into a VAE: its encoder emits a diagonal Gaussian q(z|x), the
    mean and log-variance stacked along dim 1, for each latent element. Same latent shape as the
    backbone, so the two differ only in the loss (`BetaVAE`). List it before the backbone.

    The latent is the mean: `encode` returns it, and outside training the reconstruction decodes
    it, so metrics and probes see the same deterministic code. Training decodes a sample.
    """

    latent_moments = 2

    def moments(self, x: torch.Tensor,
                phys: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        mu, logvar = super().encode(x, phys).chunk(2, dim=1)
        return mu, logvar

    def encode(self, x, phys=None):
        return self.moments(x, phys)[0]

    def forward(self, x, phys=None):
        mu, logvar = self.moments(x, phys)
        z = mu + torch.randn_like(mu) * (0.5 * logvar).exp() if self.training else mu
        return {"z": z, "xhat": self.decode(z, phys), "mu": mu, "logvar": logvar}


class ConvVAE(GaussianLatent, ConvAE):
    """ConvAE with a Gaussian latent."""


def to_tokens(x: torch.Tensor) -> torch.Tensor:
    return x.flatten(2).transpose(1, 2)  # (B, D, h, w) -> (B, h*w, D)


def from_tokens(t: torch.Tensor, grid: torch.Size) -> torch.Tensor:
    return t.transpose(1, 2).unflatten(2, grid)  # (B, h*w, D) -> (B, D, h, w)


class PixelShuffleUp(nn.Module):
    """DC-AE style 2x upsample: residual conv + PixelShuffle with zero-param channel-to-space skip."""

    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        if (c_out * 4) % c_in != 0:
            raise ValueError(f"PixelShuffleUp requires (4*c_out) % c_in == 0, got {c_in}->{c_out}")
        groups = min(16, c_out)
        while c_out % groups:
            groups //= 2
        self.main = nn.Sequential(
            nn.Conv2d(c_in, c_out * 4, 3, padding=1),
            nn.PixelShuffle(2),
            nn.GroupNorm(groups, c_out),
            nn.GELU(),
            nn.Conv2d(c_out, c_out, 3, padding=1),
        )
        self.skip_repeat = (c_out * 4) // c_in
        self.shuffle = nn.PixelShuffle(2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skip = self.shuffle(x.repeat_interleave(self.skip_repeat, dim=1))
        return skip + self.main(x)


class PhysAdaBlock(nn.Module):
    """Pre-norm ViT block with zero-initialized FiLM/adaLN modulation from PDE parameters."""

    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.block = Block(dim, heads, qkv_bias=True)
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 4 * dim))
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        sh1, sc1, sh2, sc2 = self.ada(c)[:, None, :].chunk(4, dim=-1)
        b = self.block
        x = x + b.drop_path1(b.ls1(b.attn(b.norm1(x) * (1.0 + sc1) + sh1)))
        x = x + b.drop_path2(b.ls2(b.mlp(b.norm2(x) * (1.0 + sc2) + sh2)))
        return x


class PhysAdaNorm(nn.Module):
    """LayerNorm with zero-initialized FiLM/adaLN modulation."""

    def __init__(self, dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 2 * dim))
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        sh, sc = self.ada(c)[:, None, :].chunk(2, dim=-1)
        return self.norm(x) * (1.0 + sc) + sh


class ViTAE(Autoencoder):
    """Vision transformer autoencoder: MAE (He et al. 2022) without the masking. The encoder embeds
    `patch_size` patches, runs `depth` pre-norm transformer blocks and projects each token to
    `latent_channels`; the decoder mirrors it (or uses asymmetric `dec_dim`/`dec_depth`/`dec_heads`)
    and ends in a linear map back to the patch pixels (or DC-AE `pixelshuffle=True`).

    Optional Stage-3 extensions (all default off, preserving exact `state_dict` compatibility):
      - `dec_dim`, `dec_depth`, `dec_heads`: asymmetric encoder/decoder capacity (e.g. heavy encoder
        + shallow lightweight decoder).
      - `latent_noise`: scale-invariant RAE training-time noise `z + alpha * rms(z) * N(0, I)`
        before decoding so off-manifold generative ODE perturbations stay smooth.
      - `phys_cond`: zero-initialized FiLM/adaLN conditioning on the 10-D dimensionless continuum
        PDE & boundary-condition similarity vector (Re, Pr, St, theta_sat, gas/liquid ratios, etc.).
    """

    def __init__(self, in_channels: int = 4, patch_size: int = 8, latent_channels: int = 4,
                 dim: int = 192, depth: int = 4, heads: int = 3, refine: bool = False,
                 pixelshuffle: bool = False, dec_dim: int | None = None,
                 dec_depth: int | None = None, dec_heads: int | None = None,
                 latent_noise: float = 0.0, phys_cond: bool = False, phys_dim: int = PHYS_DIM):
        super().__init__()
        self.patch_size = patch_size
        self.latent_noise = float(latent_noise)
        self.phys_cond = bool(phys_cond)
        d_dec = dim if dec_dim is None else dec_dim
        l_dec = depth if dec_depth is None else dec_depth
        h_dec = heads if dec_heads is None else dec_heads

        self.patch_embed = nn.Conv2d(in_channels, dim, patch_size, stride=patch_size)
        self.latent_embed = nn.Linear(latent_channels, d_dec)

        if self.phys_cond:
            self.register_buffer("phys_mean", torch.zeros(phys_dim))
            self.register_buffer("phys_std", torch.ones(phys_dim))
            self.register_buffer("phys_fitted", torch.tensor(False))
            self.enc_phys_mlp = nn.Sequential(nn.Linear(phys_dim, dim), nn.SiLU(),
                                              nn.Linear(dim, dim))
            self.enc_blocks = nn.ModuleList([PhysAdaBlock(dim, heads) for _ in range(depth)])
            self.enc_norm = PhysAdaNorm(dim)
            self.enc_head = nn.Linear(dim, self.latent_moments * latent_channels)

            self.dec_phys_mlp = nn.Sequential(nn.Linear(phys_dim, d_dec), nn.SiLU(),
                                              nn.Linear(d_dec, d_dec))
            self.dec_blocks = nn.ModuleList([PhysAdaBlock(d_dec, h_dec) for _ in range(l_dec)])
            self.dec_norm = PhysAdaNorm(d_dec)
            self.dec_head = None if pixelshuffle else nn.Linear(d_dec, in_channels * patch_size ** 2)
        else:
            self.encoder = nn.Sequential(*[Block(dim, heads, qkv_bias=True) for _ in range(depth)],
                                         nn.LayerNorm(dim),
                                         nn.Linear(dim, self.latent_moments * latent_channels))
            dec_blocks = [*[Block(d_dec, h_dec, qkv_bias=True) for _ in range(l_dec)],
                          nn.LayerNorm(d_dec)]
            if pixelshuffle:
                self.decoder = nn.Sequential(*dec_blocks)
            else:
                self.decoder = nn.Sequential(*dec_blocks,
                                             nn.Linear(d_dec, in_channels * patch_size ** 2))

        if pixelshuffle:
            steps = round(math.log2(patch_size))
            if 2 ** steps != patch_size:
                raise ValueError(f"pixelshuffle requires power-of-2 patch_size, got {patch_size}")
            ups, c = [], d_dec
            for _ in range(steps):
                c_next = max(c // 2, 16)
                ups.append(PixelShuffleUp(c, c_next))
                c = c_next
            groups = min(16, c)
            while c % groups:
                groups //= 2
            self.upsample = nn.Sequential(*ups, nn.GroupNorm(groups, c), nn.GELU(),
                                          nn.Conv2d(c, in_channels, 3, padding=1))
        else:
            self.upsample = None

        if refine:
            # Tiny zero-initialized residual conv head to smooth cross-patch boundary seams.
            last = nn.Conv2d(32, in_channels, 3, padding=1)
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)
            self.refine = nn.Sequential(nn.Conv2d(in_channels, 32, 3, padding=1), nn.GELU(), last)
        else:
            self.refine = None

    def init_phys_stats(self, train_phys: torch.Tensor) -> None:
        if not self.phys_cond or bool(self.phys_fitted.item()):
            return
        tp = train_phys.to(dtype=torch.float32, device=self.phys_mean.device)
        self.phys_mean.copy_(tp.mean(dim=0))
        self.phys_std.copy_(tp.std(dim=0, unbiased=False).clamp(min=1e-4))
        self.phys_fitted.fill_(True)

    def _norm_phys(self, phys: torch.Tensor | None, batch: int, like: torch.Tensor) -> torch.Tensor:
        if phys is None:
            return torch.zeros((batch, self.phys_mean.numel()), device=like.device, dtype=like.dtype)
        p = phys.to(device=like.device, dtype=like.dtype)
        if p.ndim == 1:
            p = p[None].expand(batch, -1)
        mu = self.phys_mean.to(device=like.device, dtype=like.dtype)
        sd = self.phys_std.to(device=like.device, dtype=like.dtype)
        return (p - mu) / sd

    def pos_embed(self, grid: torch.Size, like: torch.Tensor) -> torch.Tensor:
        return build_sincos2d_pos_embed(list(grid), like.shape[-1], device=like.device,
                                        dtype=like.dtype)

    def encode(self, x, phys=None):
        h = self.patch_embed(x)
        t = to_tokens(h)
        t = t + self.pos_embed(h.shape[2:], t)
        if self.phys_cond:
            c = self.enc_phys_mlp(self._norm_phys(phys, len(x), t))
            for blk in self.enc_blocks:
                t = blk(t, c)
            t = self.enc_head(self.enc_norm(t, c))
        else:
            t = self.encoder(t)
        return from_tokens(t, h.shape[2:])

    def decode(self, z, phys=None):
        t = self.latent_embed(to_tokens(z))
        t = t + self.pos_embed(z.shape[2:], t)
        if self.phys_cond:
            c = self.dec_phys_mlp(self._norm_phys(phys, len(z), t))
            for blk in self.dec_blocks:
                t = blk(t, c)
            t = self.dec_norm(t, c)
            if self.dec_head is not None:
                t = self.dec_head(t)
        else:
            t = self.decoder(t)
        if self.upsample is not None:
            xhat = self.upsample(from_tokens(t, z.shape[2:]))
        else:
            xhat = F.pixel_shuffle(from_tokens(t, z.shape[2:]), self.patch_size)
        return xhat + self.refine(xhat) if self.refine is not None else xhat

    def forward(self, x, phys=None):
        z = self.encode(x, phys)
        z_dec = z
        if self.training and self.latent_noise > 0.0:
            rms = z.pow(2).mean().clamp(min=1e-8).sqrt()
            z_dec = z + self.latent_noise * rms * torch.randn_like(z)
        return {"z": z, "xhat": self.decode(z_dec, phys)}


class ViTVAE(GaussianLatent, ViTAE):
    """ViTAE with a Gaussian latent."""
