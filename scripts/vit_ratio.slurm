#!/bin/bash
# Stage 3: compression-ratio sweep on our settled ViT-S p16 + tanh(dfun/0.5) + VRMSECombo [1,2,1,1]
# recipe at fixed 64 tokens (C_z, 8, 8) and constant 2.90 GFLOP/frame backbone compute.
# Sweeps C_z across 512x..8x (64x / C_z=16 is already trained in vit_highfreq-60319719):
#   0: c2_r512   C_z=2   (2, 8, 8)    128 scalars   512x compression
#   1: c4_r256   C_z=4   (4, 8, 8)    256 scalars   256x compression
#   2: c8_r128   C_z=8   (8, 8, 8)    512 scalars   128x compression
#   3: c32_r32   C_z=32  (32, 8, 8)  2048 scalars    32x compression
#   4: c64_r16   C_z=64  (64, 8, 8)  4096 scalars    16x compression
#   5: c128_r8   C_z=128 (128, 8, 8) 8192 scalars     8x compression
#SBATCH --job-name=vit_ratio
#SBATCH --array=0-5
#SBATCH --partition=gpu
#SBATCH --gres=gpu:A30:1   # torch 2.14 cu130 has no kernels for the V100s in this partition
#SBATCH --account=eecs195221_class_gpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --tmp=100G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%A_%a.out

source scripts/common.sh

BASE=(--seed_everything 0 --data.dfun_transform tanh:0.5
      --model.model.patch_size 16
      --model.model.dim 384 --model.model.depth 6 --model.model.heads 6 --model.lr 5e-4
      --model.loss.class_path bubblelat.losses.VRMSECombo
      --model.loss.init_args.grad_weight 2.0 --model.loss.init_args.l1_weight 0.5
      --model.loss.init_args.weights "[1,2,1,1]")

case "$SLURM_ARRAY_TASK_ID" in
    0) fit_test c2_r512-s0   configs/model/vit_ae.yaml "${BASE[@]}" --model.model.latent_channels 2 ;;
    1) fit_test c4_r256-s0   configs/model/vit_ae.yaml "${BASE[@]}" --model.model.latent_channels 4 ;;
    2) fit_test c8_r128-s0   configs/model/vit_ae.yaml "${BASE[@]}" --model.model.latent_channels 8 ;;
    3) fit_test c32_r32-s0   configs/model/vit_ae.yaml "${BASE[@]}" --model.model.latent_channels 32 ;;
    4) fit_test c64_r16-s0   configs/model/vit_ae.yaml "${BASE[@]}" --model.model.latent_channels 64 ;;
    5) fit_test c128_r8-s0   configs/model/vit_ae.yaml "${BASE[@]}" --model.model.latent_channels 128 ;;
    *) echo "unknown SLURM_ARRAY_TASK_ID=$SLURM_ARRAY_TASK_ID" >&2; exit 1 ;;
esac
