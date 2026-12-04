#!/bin/bash
# Wave 3: controlled p16/p32/scale sweep at exact 64x compression (1024 latent scalars) on tanh:0.5.
# Isolates latent shape ((4,16,16) vs (16,8,8) vs (64,4,4)) from backbone scale (Tiny/S/B), and
# pushes the vits_p16 winner with 100 epochs, GradMSE, and L1MSE (no refine head).
#   0: tiny_p16       d192 L4 h3, (16, 8, 8), MSE, 50 ep      (~40m)
#   1: vits_p8        d384 L6 h6, (4, 16, 16), MSE, 50 ep     (~3.5h)
#   2: vits_p32       d384 L6 h6, (64, 4, 4), MSE, 50 ep      (~45m)
#   3: vits_p16_ep100 d384 L6 h6, (16, 8, 8), MSE, 100 ep     (~2.6h)
#   4: vits_p16_grad  d384 L6 h6, (16, 8, 8), GradMSE, 50 ep  (~1.5h)
#   5: vits_p16_l1mse d384 L6 h6, (16, 8, 8), L1MSE, 50 ep    (~1.5h)
#   6: vitb_p16       d512 L8 h8, (16, 8, 8), MSE, 50 ep      (~2.6h)
#SBATCH --job-name=vit_p16
#SBATCH --array=0-6
#SBATCH --partition=gpu
#SBATCH --gres=gpu:A30:1   # torch 2.14 cu130 has no kernels for the V100s in this partition
#SBATCH --account=eecs195221_class_gpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --tmp=100G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%A_%a.out

source scripts/common.sh

TANH=(--data.dfun_transform tanh:0.5)
P16=(--model.model.patch_size 16 --model.model.latent_channels 16)
VITS=(--model.model.dim 384 --model.model.depth 6 --model.model.heads 6 --model.lr 5e-4)
VITB=(--model.model.dim 512 --model.model.depth 8 --model.model.heads 8 --model.lr 3e-4)

case "$SLURM_ARRAY_TASK_ID" in
    0) fit_test tiny_p16-s0       configs/model/vit_ae.yaml --seed_everything 0 "${TANH[@]}" "${P16[@]}" ;;
    1) fit_test vits_p8-s0        configs/model/vit_ae.yaml --seed_everything 0 "${TANH[@]}" "${VITS[@]}" ;;
    2) fit_test vits_p32-s0       configs/model/vit_ae.yaml --seed_everything 0 "${TANH[@]}" "${VITS[@]}" \
           --model.model.patch_size 32 --model.model.latent_channels 64 ;;
    3) fit_test vits_p16_ep100-s0 configs/model/vit_ae.yaml --seed_everything 0 "${TANH[@]}" "${VITS[@]}" "${P16[@]}" \
           --trainer.max_epochs 100 ;;
    4) fit_test vits_p16_grad-s0  configs/model/vit_ae.yaml --seed_everything 0 "${TANH[@]}" "${VITS[@]}" "${P16[@]}" \
           --model.loss.class_path bubblelat.losses.GradMSE --model.loss.init_args.grad_weight 1.0 ;;
    5) fit_test vits_p16_l1mse-s0 configs/model/vit_ae.yaml --seed_everything 0 "${TANH[@]}" "${VITS[@]}" "${P16[@]}" \
           --model.loss.class_path bubblelat.losses.L1MSE --model.loss.init_args.l1_weight 0.5 ;;
    6) fit_test vitb_p16-s0       configs/model/vit_ae.yaml --seed_everything 0 "${TANH[@]}" "${VITB[@]}" "${P16[@]}" ;;
    *) echo "unknown SLURM_ARRAY_TASK_ID=$SLURM_ARRAY_TASK_ID" >&2; exit 1 ;;
esac
