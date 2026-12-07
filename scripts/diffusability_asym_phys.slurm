#!/bin/bash
# Stage 3 follow-up diffusability evaluation: black-box complexity + fixed-budget 64-token
# conditional Latent Flow Matching DiT on the 8 asymmetric / noise / physics-conditioned AEs.
# Chain directly after vit_asym_phys.slurm:
#     JID=$(sbatch --parsable scripts/vit_asym_phys.slurm)
#     sbatch --dependency=afterok:$JID scripts/diffusability_asym_phys.slurm
#SBATCH --job-name=diff_asym_phys
#SBATCH --array=0-7
#SBATCH --partition=gpu
#SBATCH --gres=gpu:A30:1   # torch 2.14 cu130 has no kernels for the V100s in this partition
#SBATCH --account=eecs195221_class_gpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --tmp=100G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x-%A_%a.out

source scripts/common.sh
stage_cache

MODELS=(
    asym_r32
    asym_r16
    asym_noise_r32
    asym_noise_r16
    phys_r32
    phys_r16
    asym_noise_phys_r32
    asym_noise_phys_r16
)

MODEL="${MODELS[$SLURM_ARRAY_TASK_ID]}"
echo "evaluating diffusability for MODEL=$MODEL"

uv run --frozen --no-sync python scripts/eval_diffusability.py \
    --data-dir "$TMPDIR/cache" \
    --models "$MODEL" \
    --train-stride 2 \
    --eval-per-run 64 \
    --dit-dim 384 \
    --dit-depth 6 \
    --dit-heads 6 \
    --dit-steps 20000 \
    --dit-batch-size 128 \
    --sample-steps 50 \
    --out-dir outputs/diffusability
