#!/bin/bash
# Wave 4: targeted high-frequency & temperature reconstruction refinement on top of our locked-in
# ViT-S p16 (16, 8, 8) + tanh(dfun / 0.5) baseline (exact 64x compression, 64 tokens, 1 seed each):
#   0: vits_p16_ps    DC-AE style feature-space PixelShuffle + Conv residual decoder + GradMSE(1.0)
#   1: vits_p16_ffl   Focal Frequency Loss (Jiang et al., ICCV 2021) + mild GradMSE(0.25)
#   2: vits_p16_vrmse Per-frame VRMSE + mild GradMSE(2.0) + mild L1(0.5), weights [1,2,1,1]
#   3: vits_p16_asinh Invertible temperature transform asinh(theta / 0.05) + GradMSE(1.0)
#SBATCH --job-name=vit_highfreq
#SBATCH --array=0-3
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
      --model.model.patch_size 16 --model.model.latent_channels 16
      --model.model.dim 384 --model.model.depth 6 --model.model.heads 6 --model.lr 5e-4)
GRAD=(--model.loss.class_path bubblelat.losses.GradMSE --model.loss.init_args.grad_weight 1.0)

case "$SLURM_ARRAY_TASK_ID" in
    0) fit_test vits_p16_ps-s0    configs/model/vit_ae.yaml "${BASE[@]}" "${GRAD[@]}" \
           --model.model.pixelshuffle true ;;
    1) fit_test vits_p16_ffl-s0   configs/model/vit_ae.yaml "${BASE[@]}" \
           --model.loss.class_path bubblelat.losses.FocalFreqGradMSE \
           --model.loss.init_args.ffl_weight 2.0 --model.loss.init_args.alpha 1.0 \
           --model.loss.init_args.grad_weight 0.25 ;;
    2) fit_test vits_p16_vrmse-s0 configs/model/vit_ae.yaml "${BASE[@]}" \
           --model.loss.class_path bubblelat.losses.VRMSECombo \
           --model.loss.init_args.grad_weight 2.0 --model.loss.init_args.l1_weight 0.5 \
           --model.loss.init_args.weights "[1,2,1,1]" ;;
    3) fit_test vits_p16_asinh-s0 configs/model/vit_ae.yaml "${BASE[@]}" "${GRAD[@]}" \
           --data.temp_transform asinh:0.05 ;;
    *) echo "unknown SLURM_ARRAY_TASK_ID=$SLURM_ARRAY_TASK_ID" >&2; exit 1 ;;
esac
