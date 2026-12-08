# BubbleLat

Learned compression of BubbleML 2.0 single frames, evaluated on three axes: compute cost,
physical-unit reconstruction, and latent quality (linear readout and diffusability).

## Layout

| path | role |
| --- | --- |
| `bubblelat/cache.py` | builds the 128×128 cache: one `(T, C, H, W)` float32 `.npy` + `.json` per run, from HDF5 or WDS |
| `bubblelat/data.py` | memory-mapped cache reader, fixed split by wall temperature, optional `dfun_transform`, standardization |
| `bubblelat/models.py` | `Autoencoder` interface (`encode`, `decode`), `Downsample`, `POD`, `ConvAE`, `ConvVAE`, `ViTAE`, `ViTVAE` |
| `bubblelat/losses.py` | `MSE`, `L1`, `L1MSE`, `GradMSE`, `FocalFreqGradMSE`, `VRMSECombo`, `SpectralMSE`, `BetaVAE` |
| `bubblelat/metrics.py` | physical-unit MAE, RMSE, VRMSE, radial power spectrum & wavenumber-band error, vapor-mask IoU/fraction |
| `bubblelat/module.py` | Lightning module: training (AdamW + cosine decay), val/test metrics, sample images, latent dump |
| `bubblelat/probe.py` | per-frame labels, ridge readout probes (4 scalars + fluid), and 32×32 spatial vapor-map probe |
| `bubblelat/runs.py` | fetches latest finished wandb runs (excluding pre-cosine `constant-lr` runs) for figures/tables |
| `bubblelat/cli.py` | `bubblelat` LightningCLI entry point and automatic wandb run naming |
| `configs/` | `base.yaml` (shared trainer/data), `hpc3.yaml` (cluster overrides), `configs/model/*.yaml` |
| `scripts/*.slurm` | Slurm jobs on HPC3 (`common.sh` provides `evaluate`, `fit_test`, `probe`) |
| `scripts/{pipeline,scatter,spectrum,spectrum_vits,cost,ablation,recon_vis,tables}.py` | reproduce paper figures (`figures/*.png`) and result tables from wandb & checkpoints |
| `paper/` | report (`paper/main.tex`, `paper/refs.bib`); `slides/`: check-in and final decks, talk script; build with `scripts/build_tex.sh` |

## Setup & local smoke test

```bash
uv sync
# Build a local cache from HDF5 sample runs once:
uv run python -m bubblelat.cache hdf5 ../BubbleGen/samples --out data/samples

# Evaluate a parameter-free baseline locally (offline wandb):
WANDB_MODE=offline uv run bubblelat test --config configs/base.yaml --config configs/model/downsample.yaml

# Train, test, and probe a learned model:
WANDB_MODE=offline uv run bubblelat fit  --config configs/base.yaml --config configs/model/vit_ae.yaml
WANDB_MODE=offline uv run bubblelat test --config outputs/wandb/<run>/files/config.yaml \
    --ckpt_path outputs/bubblelat/<id>/checkpoints/last.ckpt --trainer.logger.init_args.name null
WANDB_MODE=offline uv run bubblelat predict --config outputs/wandb/<run>/files/config.yaml \
    --ckpt_path outputs/bubblelat/<id>/checkpoints/last.ckpt --trainer.default_root_dir outputs/latents/<id>
```

Override any argument on the CLI, e.g. `--model.model.factor 8`, `--data.dfun_transform tanh:0.5`,
or `--model.loss.class_path bubblelat.losses.L1`. Re-run probes on any saved `latents.npz` without
a GPU via `uv run python -m bubblelat.probe <path/to/latents.npz>`.

## Reproducing experiments & paper artifacts

On HPC3, all jobs read the 128×128 cache (94 runs across 5 fluid/regime directories; `burn_in=100`,
per-run normalized temperature, fixed split by wall temperature: within each directory, `i % 5 == 1`
val, `i % 5 == 3` test, rest train) staged into `$TMPDIR`:

```bash
# Baselines & compression sweep (4x-256x)
sbatch scripts/downsample.slurm
sbatch scripts/pod.slurm
sbatch scripts/conv_ae_ratio.slurm

# 64x ViT backbone, VAE variants, and untrained controls
sbatch scripts/vit_vae.slurm
sbatch scripts/conv_ae_random.slurm
sbatch scripts/vit_ae_random.slurm

# 64x ViTAE ablations: Wave 1 (SDF/fields/losses), Wave 2 (max-recon), Wave 3 (p16/p32/scale), Wave 4 (high-freq/temp)
sbatch scripts/vit_ablation.slurm
sbatch scripts/vit_recon.slurm
sbatch scripts/vit_p16.slurm
sbatch scripts/vit_highfreq.slurm

# Re-probe saved 64x checkpoints and refresh persistent latents
sbatch scripts/reprobe.slurm
```

For Stage 3, first train the symmetric ViT-S ratio sweep and evaluate its frozen latents.
The 64× reference and cross-backbone controls also need their Stage 1 and 2 checkpoints.
The follow-up uses the same generation budget for four autoencoder variants at 32× and 16×
and a physics-conditioned ViT-S at 64×. Pass `--array=8` to both follow-up submissions
to run the 64× comparison on its own.

```bash
ratio_job=$(sbatch --parsable scripts/vit_ratio.slurm)
sbatch --dependency=afterok:"$ratio_job" scripts/diffusability.slurm
variant_job=$(sbatch --parsable scripts/vit_asym_phys.slurm)
sbatch --dependency=afterok:"$variant_job" scripts/diffusability_asym_phys.slurm
```

Each evaluation writes a metrics JSON and a sample archive to `outputs/diffusability/`.
With both evaluation arrays' files in that directory, regenerate the compression sweep,
sample grid, and matched-ratio physics-hint and architecture figures locally with
`uv run python scripts/eval_diffusability.py --merge-dir outputs/diffusability`.

Generate all figures and tables from the finished wandb runs (and local GPU for `cost.py`):

```bash
uv run python scripts/pipeline.py     # figures/pipeline.png (requires the 8× sweep JSON and sample archive)
uv run python scripts/arch_settled.py # figures/arch_settled.png (settled Stage 2 ViT-S schematic)
uv run python scripts/scatter.py      # figures/scatter.png, figures/scatter64.png
uv run python scripts/spectrum.py     # figures/spectrum.png (pass field names e.g. `dfun` for single-field)
uv run python scripts/spectrum_vits.py # figures/spectrum_vits.png (64x per-field Stage 1 vs Stage 2 ViT-S)
uv run python scripts/cost.py         # figures/cost.png
uv run python scripts/ablation.py     # figures/ablation.png
uv run python scripts/recon_vis.py    # figures/recon.png, figures/recon_saturated.png (from 64x ckpts)
uv run python scripts/tables.py       # full recon, spectral, vapor IoU, probe, and Wave 1-4 tables
uv run python scripts/slides_figs.py  # figures/slides_*.png for slides/final.tex (from outputs/diffusability)
```

The figures are tracked in `figures/`, so the documents build without rerunning the above:

```bash
scripts/build_tex.sh                  # paper/main.pdf, slides/final.pdf, slides/script.pdf, slides/checkin.pdf
scripts/build_tex.sh slides/final.tex # one document; `scripts/build_tex.sh clean` removes build files
```

## Extending

- **Model:** subclass `Autoencoder` in `bubblelat/models.py` (`encode`, `decode`) and add `configs/model/<name>.yaml`.
- **Loss:** add an `nn.Module` in `bubblelat/losses.py` with `forward(out, x) -> {"loss": ..., ...}`.
- **Experiment:** copy a `scripts/*.slurm`, set `--job-name` (used as wandb group and tag), and call `fit_test` or `evaluate`.
