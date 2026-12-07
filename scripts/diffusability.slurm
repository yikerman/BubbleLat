#!/bin/bash
# Stage 3: black-box complexity + fixed-budget conditional Latent Flow Matching DiT across
# the ViT-S p16 compression-ratio sweep (512x..8x) and 64x cross-architecture controls.
# Can be chained directly after vit_ratio.slurm:
#     JID=$(sbatch --parsable scripts/vit_ratio.slurm)
#     sbatch --dependency=afterok:$JID scripts/diffusability.slurm
# After all array tasks finish, merge and plot:
#     uv run python scripts/eval_diffusability.py --merge-dir outputs/diffusability
#SBATCH --job-name=diffusability
#SBATCH --array=0-10
#SBATCH --partition=gpu
#SBATCH --gres=gpu:A30:1   # torch 2.14 cu130 has no kernels for the V100s in this partition
#SBATCH --account=eecs195221_class_gpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --tmp=100G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%A_%a.out

source scripts/common.sh
stage_cache

MODELS=(
    vits_r512
    vits_r256
    vits_r128
    vits_r64
    vits_r32
    vits_r16
    vits_r8
    downsample_r64
    pod_r64
    convae_r64
    vitvae_b01_r64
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
