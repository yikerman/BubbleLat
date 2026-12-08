#!/bin/bash
# Stage 3 follow-up: factorial ablation of (1) Asymmetric Heavy-Enc/Simple-Dec (d=512 L=8 enc,
# d=192 L=2 dec), (2) Scale-invariant RAE latent noise (alpha=0.08), and (3) 10-D dimensionless
# continuum PDE + nucleation physics conditioning (Re, Pr, St, theta_sat, gas/liq ratios, etc.)
# at 32x and 16x, plus the symmetric physics-conditioned model at 64x.
#   0: asym_r32             Asym (B8/T2) at 32x
#   1: asym_r16             Asym (B8/T2) at 16x
#   2: asym_noise_r32       Asym (B8/T2) + latent_noise=0.08 at 32x
#   3: asym_noise_r16       Asym (B8/T2) + latent_noise=0.08 at 16x
#   4: phys_r32             ViT-S (S6/S6) + phys_cond=True at 32x
#   5: phys_r16             ViT-S (S6/S6) + phys_cond=True at 16x
#   6: asym_noise_phys_r32  Asym (B8/T2) + latent_noise=0.08 + phys_cond=True at 32x
#   7: asym_noise_phys_r16  Asym (B8/T2) + latent_noise=0.08 + phys_cond=True at 16x
#   8: phys_r64             ViT-S (S6/S6) + phys_cond=True at 64x
#SBATCH --job-name=vit_asym_phys
#SBATCH --array=0-8
#SBATCH --partition=free-gpu32
#SBATCH --requeue
#SBATCH --gres=gpu:1       # free-gpu32 has only L40S / RTX6000 (all cu130-compatible)
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --tmp=100G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%A_%a.out

source scripts/common.sh

BASE=(--seed_everything 0 --data.dfun_transform tanh:0.5
      --model.model.patch_size 16
      --model.loss.class_path bubblelat.losses.VRMSECombo
      --model.loss.init_args.grad_weight 2.0 --model.loss.init_args.l1_weight 0.5
      --model.loss.init_args.weights "[1,2,1,1]")

VITS=(--model.model.dim 384 --model.model.depth 6 --model.model.heads 6 --model.lr 5e-4)
ASYM=(--model.model.dim 512 --model.model.depth 8 --model.model.heads 8
      --model.model.dec_dim 192 --model.model.dec_depth 2 --model.model.dec_heads 3
      --model.lr 3e-4)

case "$SLURM_ARRAY_TASK_ID" in
    0) fit_test asym_r32-s0            configs/model/vit_ae.yaml "${BASE[@]}" "${ASYM[@]}" \
           --model.model.latent_channels 32 ;;
    1) fit_test asym_r16-s0            configs/model/vit_ae.yaml "${BASE[@]}" "${ASYM[@]}" \
           --model.model.latent_channels 64 ;;
    2) fit_test asym_noise_r32-s0      configs/model/vit_ae.yaml "${BASE[@]}" "${ASYM[@]}" \
           --model.model.latent_channels 32 --model.model.latent_noise 0.08 ;;
    3) fit_test asym_noise_r16-s0      configs/model/vit_ae.yaml "${BASE[@]}" "${ASYM[@]}" \
           --model.model.latent_channels 64 --model.model.latent_noise 0.08 ;;
    4) fit_test phys_r32-s0            configs/model/vit_ae.yaml "${BASE[@]}" "${VITS[@]}" \
           --model.model.latent_channels 32 --model.model.phys_cond true ;;
    5) fit_test phys_r16-s0            configs/model/vit_ae.yaml "${BASE[@]}" "${VITS[@]}" \
           --model.model.latent_channels 64 --model.model.phys_cond true ;;
    6) fit_test asym_noise_phys_r32-s0 configs/model/vit_ae.yaml "${BASE[@]}" "${ASYM[@]}" \
           --model.model.latent_channels 32 --model.model.latent_noise 0.08 --model.model.phys_cond true ;;
    7) fit_test asym_noise_phys_r16-s0 configs/model/vit_ae.yaml "${BASE[@]}" "${ASYM[@]}" \
           --model.model.latent_channels 64 --model.model.latent_noise 0.08 --model.model.phys_cond true ;;
    8) fit_test phys_r64-s0            configs/model/vit_ae.yaml "${BASE[@]}" "${VITS[@]}" \
           --model.model.latent_channels 16 --model.model.phys_cond true ;;
    *) echo "unknown SLURM_ARRAY_TASK_ID=$SLURM_ARRAY_TASK_ID" >&2; exit 1 ;;
esac
