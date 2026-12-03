#!/bin/bash
# ViTAE 64x ablations (1 seed each): SDF representation, input/output field subsets, and training
# losses, compared against the 4-field raw-dfun MSE ViTAE baseline (vit_vae task 0).
# One array task per variant; resubmit individual tasks with --array=<idx> if needed.
#SBATCH --job-name=vit_ablation
#SBATCH --array=0-9
#SBATCH --partition=gpu
#SBATCH --gres=gpu:A30:1   # torch 2.14 cu130 has no kernels for the V100s in this partition
#SBATCH --account=eecs195221_class_gpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --tmp=100G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%A_%a.out

source scripts/common.sh

case "$SLURM_ARRAY_TASK_ID" in
    # 1. SDF representation (preserves zero-level set dfun > 0)
    0) fit_test clamp1-s0   configs/model/vit_ae.yaml --seed_everything 0 \
           --data.dfun_transform clamp:1 ;;
    1) fit_test tanh0.5-s0  configs/model/vit_ae.yaml --seed_everything 0 \
           --data.dfun_transform tanh:0.5 ;;
    2) fit_test tanh0.25-s0 configs/model/vit_ae.yaml --seed_everything 0 \
           --data.dfun_transform tanh:0.25 ;;

    # 2. Symmetric input/output field subsets at the same 64x compression ratio
    3) fit_test dfun-s0     configs/model/vit_ae.yaml --seed_everything 0 \
           --data.fields "[dfun]" --model.model.in_channels 1 --model.model.latent_channels 1 ;;
    4) fit_test dfun_T-s0   configs/model/vit_ae.yaml --seed_everything 0 \
           --data.fields "[dfun,temperature]" --model.model.in_channels 2 --model.model.latent_channels 2 ;;

    # 3. Training losses on all 4 fields
    5) fit_test l1-s0       configs/model/vit_ae.yaml --seed_everything 0 \
           --model.loss.class_path bubblelat.losses.L1 ;;
    6) fit_test w_dfun-s0   configs/model/vit_ae.yaml --seed_everything 0 \
           --model.loss.init_args.weights "[4,1,1,1]" ;;
    7) fit_test w_temp-s0   configs/model/vit_ae.yaml --seed_everything 0 \
           --model.loss.init_args.weights "[1,4,1,1]" ;;
    8) fit_test grad-s0     configs/model/vit_ae.yaml --seed_everything 0 \
           --model.loss.class_path bubblelat.losses.GradMSE --model.loss.init_args.grad_weight 1.0 ;;
    9) fit_test spec-s0     configs/model/vit_ae.yaml --seed_everything 0 \
           --model.loss.class_path bubblelat.losses.SpectralMSE --model.loss.init_args.spec_weight 0.25 ;;
    *) echo "unknown SLURM_ARRAY_TASK_ID=$SLURM_ARRAY_TASK_ID" >&2; exit 1 ;;
esac
