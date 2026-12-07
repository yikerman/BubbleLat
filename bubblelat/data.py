"""BubbleML data. One sample is one frame (C, H, W) of one simulation run.

Reads the cache written by `bubblelat.cache`: each run is a `<group>/<stem>.npy` array of
shape (T, C, H, W), float32 and already at training resolution, plus a `<stem>.json` holding
its metadata, field names and simulation frame indices "t". A run's id is "<group>/<stem>",
e.g. "PoolBoiling-Subcooled-FC72-2D/Twall_100". Splits are made by run, never by frame,
because neighboring frames are nearly identical.

Normalization is one affine map per run and field, x_norm = (x - shift) / scale. It composes
the run's own units (`Run.units`: temperature becomes (T - T_bulk) / (T_wall - T_bulk), which is
0..1 for every fluid) with the training mean and std of the resulting fields. Every sample
carries its "shift" and "scale", and `denormalize` inverts the map back to physical units.
"""

import json
import math
from pathlib import Path

import lightning as L
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

FIELDS = ["dfun", "temperature", "velx", "vely"]
SPLITS = ["train", "val", "test"]

# Dimensionless continuum PDE & heater boundary-condition similarity parameters from Flash-X metadata.
PHYS_NAMES = [
    "log_reynolds",  # -log(inv_reynolds) = log(Re_l)
    "log_prandtl",   # log(Pr_l) = log(nu_l / alpha_l)
    "stefan",        # St = c_pl * (T_wall - T_bulk) / h_fg
    "theta_sat",     # (T_sat - T_bulk) / (T_wall - T_bulk) in [0, 1)
    "log_rhogas",    # log(rho_v / rho_l)
    "log_mugas",     # log(mu_v / mu_l)
    "cpgas",         # c_pv / c_pl
    "thcogas",       # k_v / k_l
    "nuc_density",   # active nucleation sites per dimensionless heater length
    "nuc_wait",      # heater nucleation waiting time
]
PHYS_DIM = len(PHYS_NAMES)


def extract_phys_params(meta: dict) -> np.ndarray:
    """Extract the 10-D dimensionless PDE + boundary-condition parameter vector from run metadata."""
    h = meta["heater"]
    tw = float(h["wallTemp"])
    tb = float(meta["bulk_temp"])
    ts = float(meta.get("sat_temp", tb))
    span = max(float(h.get("xMax", 5.25)) - float(h.get("xMin", -5.25)), 1e-6)
    return np.array([
        -math.log(max(float(meta["inv_reynolds"]), 1e-8)),
        math.log(max(float(meta["prandtl"]), 1e-8)),
        float(meta["stefan"]),
        (ts - tb) / max(tw - tb, 1e-6),
        math.log(max(float(meta["rhogas"]), 1e-8)),
        math.log(max(float(meta["mugas"]), 1e-8)),
        float(meta["cpgas"]),
        float(meta["thcogas"]),
        len(meta.get("nuc_sites_x", ())) / span,
        float(h.get("nucWaitTime", 0.5)),
    ], dtype=np.float32)


def transform_dfun(x: torch.Tensor, spec: str | None) -> torch.Tensor:
    """Optional point-wise transform of dfun that preserves its zero level set (vapor: dfun > 0).

    Spec is "<fn>:<scale>", e.g. "tanh:0.5" or "clamp:1".
    """
    if not spec:
        return x
    fn, scale = spec.split(":")
    s = float(scale)
    if fn == "tanh":
        return torch.tanh(x / s)
    if fn == "clamp":
        return (x / s).clamp(-1.0, 1.0)
    raise ValueError(f"unknown dfun_transform {spec!r}")


def transform_temp(theta: torch.Tensor, spec: str | None) -> torch.Tensor:
    """Optional invertible transform on run-rescaled temperature theta = (T - T_bulk)/(T_wall - T_bulk).

    Spec is "asinh:<scale>", e.g. "asinh:0.05", compressing the thin wall spike while giving
    rising thermal plumes dynamic range.
    """
    if not spec:
        return theta
    fn, scale = spec.split(":")
    s = float(scale)
    if fn == "asinh":
        return torch.asinh(theta / s)
    raise ValueError(f"unknown temp_transform {spec!r}")


def invert_temp(y: torch.Tensor, spec: str | None) -> torch.Tensor:
    """Exact inverse of `transform_temp`, clamped safely before sinh to prevent early-epoch overflow."""
    if not spec:
        return y
    fn, scale = spec.split(":")
    s = float(scale)
    if fn == "asinh":
        return s * torch.sinh(y.clamp(-8.0, 8.0))
    raise ValueError(f"unknown temp_transform {spec!r}")


class Run:
    """One cached simulation run and its metadata."""

    def __init__(self, path: Path):
        self.path = path
        self.id = f"{path.parent.name}/{path.stem}"
        self.meta = json.loads(path.with_suffix(".json").read_text())
        self.fluid = self.meta.get("liquid", "unknown")
        self.wall_temp = float(self.meta["heater"]["wallTemp"])
        # Store as numpy so pickling 56+ Runs across Python 3.14 forkserver sends 0 torch SHM FDs.
        self._phys = extract_phys_params(self.meta)
        self.fields: list[str] = self.meta["fields"]
        self.t: list[int] = self.meta["t"]  # simulation frame index of each stored frame

    @property
    def phys(self) -> torch.Tensor:
        return torch.from_numpy(self._phys.copy())

    def units(self, fields: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-field (shift, scale) that make this run's fields comparable across runs.

        Temperature is stored in degrees, and the fluids sit hundreds of degrees apart while a
        frame varies by T_wall - T_bulk, so it is rescaled to that range. The other fields are
        already non-dimensional (identity).
        """
        bulk = float(self.meta["bulk_temp"])
        shift = torch.tensor([bulk if f == "temperature" else 0.0 for f in fields])
        scale = torch.tensor([self.wall_temp - bulk if f == "temperature" else 1.0 for f in fields])
        return shift, scale


def find_runs(roots: list[str]) -> list[Run]:
    """All runs (<group>/<stem>.npy) under the given cache roots."""
    paths = sorted(p for d in roots for p in Path(d).expanduser().glob("*/*.npy"))
    if not paths:
        raise FileNotFoundError(f"no <group>/<stem>.npy runs under {roots}")
    return [Run(p) for p in paths]


def split_runs(runs: list[Run], every: int) -> dict[str, list[Run]]:
    """Fixed split by wall temperature, separately for each directory (fluid and regime).

    Runs are sorted by wall temperature; position i goes to val if i % every == 1, to test
    if i % every == 3, and to train otherwise. Held-out runs are spread over the temperature
    range, and the coldest and hottest runs are always in train, so val and test measure
    interpolation between training wall temperatures.
    """
    splits = {"train": [], "val": [], "test": []}
    for d in sorted({r.path.parent.name for r in runs}):
        group = sorted((r for r in runs if r.path.parent.name == d), key=lambda r: r.wall_temp)
        for i, run in enumerate(group):
            split = {1: "val", 3: "test"}.get(i % every, "train")
            splits[split].append(run)
    return splits


class FrameDataset(Dataset):
    """Every `stride`-th stored frame with simulation index t >= `burn_in` of the given runs."""

    def __init__(self, runs: list[Run], fields: list[str], burn_in: int,
                 mean: torch.Tensor | float = 0.0, std: torch.Tensor | float = 1.0, stride: int = 1,
                 dfun_transform: str | None = None, temp_transform: str | None = None):
        self.runs = runs
        units = [run.units(fields) for run in runs]
        # Stack per-run affine vectors into single tensors (4 FDs total, not 4*R FDs for forkserver).
        self.unit_shift = torch.stack([s for s, _ in units])  # (R, C)
        self.unit_scale = torch.stack([s for _, s in units])  # (R, C)
        self.mean = torch.as_tensor(mean, dtype=torch.float32).broadcast_to(len(fields)).clone()
        self.std = torch.as_tensor(std, dtype=torch.float32).broadcast_to(len(fields)).clone()
        self.shift = self.unit_shift + self.unit_scale * self.mean  # (R, C)
        self.scale = self.unit_scale * self.std  # (R, C)
        self.channels = [[run.fields.index(f) for f in fields] for run in runs]
        self.dfun_idx = fields.index("dfun") if ("dfun" in fields and dfun_transform) else None
        self.dfun_transform = dfun_transform
        self.temp_idx = fields.index("temperature") if ("temperature" in fields and temp_transform) else None
        self.temp_transform = temp_transform
        self.index = [(r, i) for r, run in enumerate(runs)
                      for i, t in enumerate(run.t) if t >= burn_in][::stride]
        self.arrays: dict[int, np.ndarray] = {}  # memory-mapped lazily, once per worker

    def __len__(self) -> int:
        return len(self.index)

    def read(self, r: int, i: int) -> torch.Tensor:
        if r not in self.arrays:
            self.arrays[r] = np.load(self.runs[r].path, mmap_mode="r")
        x = torch.from_numpy(np.array(self.arrays[r][i, self.channels[r]]))  # (C, H, W)
        if self.dfun_idx is not None:
            x[self.dfun_idx] = transform_dfun(x[self.dfun_idx], self.dfun_transform)
        return x

    def __getitem__(self, k: int) -> dict:
        r, i = self.index[k]
        run = self.runs[r]
        t = run.t[i]
        shift, scale = self.shift[r], self.scale[r]
        if self.temp_idx is None:
            x = (self.read(r, i) - shift[:, None, None]) / scale[:, None, None]
            return {"x": x, "shift": shift, "scale": scale, "run": run.id, "t": t,
                    "fluid": run.fluid, "wall_temp": run.wall_temp, "phys": run.phys}
        u_sh, u_sc = self.unit_shift[r], self.unit_scale[r]
        x = (self.read(r, i) - u_sh[:, None, None]) / u_sc[:, None, None]
        x[self.temp_idx] = transform_temp(x[self.temp_idx], self.temp_transform)
        x = (x - self.mean[:, None, None]) / self.std[:, None, None]
        return {"x": x, "shift": shift, "scale": scale, "mean": self.mean, "std": self.std,
                "unit_shift": u_sh, "unit_scale": u_sc, "temp_idx": self.temp_idx,
                "temp_transform": self.temp_transform, "run": run.id, "t": t,
                "fluid": run.fluid, "wall_temp": run.wall_temp, "phys": run.phys}


def denormalize(x: torch.Tensor, batch: dict) -> torch.Tensor:
    """Normalized (B, C, H, W) fields back to physical units, with the batch's own maps."""
    out = x * batch["scale"][:, :, None, None].to(x) + batch["shift"][:, :, None, None].to(x)
    if "temp_transform" not in batch:
        return out
    c = int(batch["temp_idx"][0])
    spec = batch["temp_transform"][0]
    u_t = x[:, c] * batch["std"][:, c, None, None].to(x) + batch["mean"][:, c, None, None].to(x)
    theta = invert_temp(u_t, spec)
    out = out.clone()
    out[:, c] = (theta * batch["unit_scale"][:, c, None, None].to(x)
                 + batch["unit_shift"][:, c, None, None].to(x))
    return out


class BubbleMLData(L.LightningDataModule):
    """Splits runs into train/val/test and standardizes each field with training statistics
    (taken after each run's own `units`).

    Args:
        data_dirs: cache roots written by `bubblelat.cache` (each holds <group>/<stem>.npy).
        holdout_every: see `split_runs`. With 20 runs per directory, 5 gives 12/4/4.
        burn_in: skip frames with simulation index below this (the initial transient).
        predict_stride: `predict` dumps the latent of every n-th frame of each split
            (neighboring frames are nearly identical).
    """

    def __init__(self, data_dirs: list[str], holdout_every: int = 5, fields: list[str] = FIELDS,
                 burn_in: int = 100, batch_size: int = 16, num_workers: int = 4,
                 stats_frames: int = 64, predict_stride: int = 8,
                 dfun_transform: str | None = None, temp_transform: str | None = None):
        super().__init__()
        self.predict_stride = predict_stride
        self.data_dirs, self.fields = data_dirs, fields
        self.holdout_every = holdout_every
        self.burn_in = burn_in
        self.batch_size, self.num_workers = batch_size, num_workers
        self.stats_frames = stats_frames
        self.dfun_transform = dfun_transform
        self.temp_transform = temp_transform

    def setup(self, stage: str | None = None) -> None:
        if hasattr(self, "mean"):
            return
        self.splits = split_runs(find_runs(self.data_dirs), self.holdout_every)
        self.mean, self.std = self._stats(self.splits["train"])

    @staticmethod
    def _spaced(ds: FrameDataset, n: int) -> torch.Tensor:
        """At most n evenly spaced frames of a dataset, (n, C, H, W)."""
        n = min(n, len(ds))
        return torch.stack([ds[i]["x"] for i in np.linspace(0, len(ds) - 1, n).astype(int)])

    def _stats(self, runs: list[Run]) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-field mean and std over evenly spaced training frames, in run units."""
        ds = FrameDataset(runs, self.fields, self.burn_in, dfun_transform=self.dfun_transform,
                          temp_transform=self.temp_transform)
        x = self._spaced(ds, self.stats_frames * len(runs))
        return x.mean(dim=(0, 2, 3)), x.std(dim=(0, 2, 3))

    def train_frames(self, n: int) -> torch.Tensor:
        """At most n evenly spaced normalized training frames, for closed-form model fits."""
        train = FrameDataset(self.splits["train"], self.fields, self.burn_in, self.mean, self.std,
                             dfun_transform=self.dfun_transform, temp_transform=self.temp_transform)
        return self._spaced(train, n)

    def train_phys(self) -> torch.Tensor:
        """(N_train_runs, PHYS_DIM) dimensionless PDE parameter matrix over training runs."""
        return torch.stack([r.phys for r in self.splits["train"]])

    def describe(self) -> dict:
        """Split summary, logged to wandb so every run records exactly what it saw."""
        return {f"data/{s}_runs": [r.id for r in runs] for s, runs in self.splits.items()}

    def _loader(self, split: str, shuffle: bool = False, stride: int = 1) -> DataLoader:
        ds = FrameDataset(self.splits[split], self.fields, self.burn_in, self.mean, self.std,
                          stride, dfun_transform=self.dfun_transform,
                          temp_transform=self.temp_transform)
        return DataLoader(ds, batch_size=self.batch_size, shuffle=shuffle,
                          num_workers=self.num_workers, persistent_workers=self.num_workers > 0)

    def train_dataloader(self):
        return self._loader("train", shuffle=True)

    def val_dataloader(self):
        return self._loader("val")

    def test_dataloader(self):
        return self._loader("test")

    def predict_dataloader(self):
        return [self._loader(s, stride=self.predict_stride) for s in SPLITS]
