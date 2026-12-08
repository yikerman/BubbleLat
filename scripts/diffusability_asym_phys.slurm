#!/bin/bash
# Stage 3 follow-up diffusability evaluation: black-box complexity + fixed-budget 64-token
# conditional Latent Flow Matching DiT on the asymmetric / noise / physics-conditioned AEs.
# Chain directly after vit_asym_phys.slurm:
#     JID=$(sbatch --parsable scripts/vit_asym_phys.slurm)
#     sbatch --dependency=afterok:$JID scripts/diffusability_asym_phys.slurm
#SBATCH --job-name=diff_asym_phys
#SBATCH --array=0-8
#SBATCH --partition=free-gpu32
#SBATCH --requeue
#SBATCH --gres=gpu:1       # free-gpu32 has only L40S / RTX6000 (all cu130-compatible)
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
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
    phys_r64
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
