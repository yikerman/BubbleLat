#!/bin/bash
# Wave 2: push ViTAE 64x reconstruction to its limit on top of the Wave-1 winner tanh(dfun / 0.5).
# All 7 tasks keep exact 64x compression (1024 latent scalars), 1 seed each, fp32 on A30:
#   0: tanh0.5 + GradMSE(1.0)
#   1: tanh0.5 + L1MSE(0.5)
#   2: tanh0.5 + residual pixel-refinement head (deblocking 8x8 patch seams)
#   3: tanh0.5 for 100 epochs (training budget vs. capacity)
#   4: ViT-S (dim=384, depth=6, heads=6) + tanh0.5 + GradMSE + refine
#   5: finer spatial grid p4 c1 -> latent (1, 32, 32)
#   6: coarser spatial grid p16 c16 -> latent (16, 8, 8) with ViT-S (dim=384, depth=6, heads=6)
#SBATCH --job-name=vit_recon
#SBATCH --array=0-6
#SBATCH --partition=gpu
#SBATCH --gres=gpu:A30:1   # torch 2.14 cu130 has no kernels for the V100s in this partition
#SBATCH --account=eecs195221_class_gpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --tmp=100G
#SBATCH --time=14:00:00
#SBATCH --output=logs/%x-%A_%a.out

source scripts/common.sh

TANH=(--data.dfun_transform tanh:0.5)
VITS=(--model.model.dim 384 --model.model.depth 6 --model.model.heads 6 --model.lr 5e-4)

case "$SLURM_ARRAY_TASK_ID" in
    0) fit_test grad-s0       configs/model/vit_ae.yaml --seed_everything 0 "${TANH[@]}" \
           --model.loss.class_path bubblelat.losses.GradMSE --model.loss.init_args.grad_weight 1.0 ;;
    1) fit_test l1mse-s0      configs/model/vit_ae.yaml --seed_everything 0 "${TANH[@]}" \
           --model.loss.class_path bubblelat.losses.L1MSE --model.loss.init_args.l1_weight 0.5 ;;
    2) fit_test refine-s0     configs/model/vit_ae.yaml --seed_everything 0 "${TANH[@]}" \
           --model.model.refine true ;;
    3) fit_test ep100-s0      configs/model/vit_ae.yaml --seed_everything 0 "${TANH[@]}" \
           --trainer.max_epochs 100 ;;
    4) fit_test vits_full-s0  configs/model/vit_ae.yaml --seed_everything 0 "${TANH[@]}" "${VITS[@]}" \
           --model.model.refine true \
           --model.loss.class_path bubblelat.losses.GradMSE --model.loss.init_args.grad_weight 1.0 ;;
    5) fit_test p4_c1-s0      configs/model/vit_ae.yaml --seed_everything 0 "${TANH[@]}" \
           --model.model.patch_size 4 --model.model.latent_channels 1 ;;
    6) fit_test vits_p16-s0   configs/model/vit_ae.yaml --seed_everything 0 "${TANH[@]}" "${VITS[@]}" \
           --model.model.patch_size 16 --model.model.latent_channels 16 ;;
    *) echo "unknown SLURM_ARRAY_TASK_ID=$SLURM_ARRAY_TASK_ID" >&2; exit 1 ;;
esac
