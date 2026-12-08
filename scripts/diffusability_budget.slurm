#!/bin/bash
# Stage 3 control: is the 8x generation collapse a generator-budget artifact?
# Retrains the latent flow-matching DiT on frozen ViT-S latents with 4x the steps (80k vs 20k),
# plus a wider DiT at 8x. Same data, conditioning, sampler, and metrics as diffusability.slurm;
# writes to its own directory so the fixed-budget results stay untouched.
#   0: vits_r32  DiT-S (384/6/6),   80k steps
#   1: vits_r16  DiT-S (384/6/6),   80k steps
#   2: vits_r8   DiT-S (384/6/6),   80k steps
#   3: vits_r8   DiT-B (768/12/12), 80k steps
#SBATCH --job-name=diff_budget
#SBATCH --array=0-3
#SBATCH --partition=free-gpu32
#SBATCH --requeue
#SBATCH --gres=gpu:1       # free-gpu32 has only L40S / RTX6000 (all cu130-compatible)
#SBATCH --exclude=hpc3-gpu-n54-02   # broken CUDA driver ("CUDA unknown error"), 2026-12-06
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --tmp=100G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%A_%a.out

source scripts/common.sh
stage_cache

DIT_S=(--dit-dim 384 --dit-depth 6 --dit-heads 6)
DIT_B=(--dit-dim 768 --dit-depth 12 --dit-heads 12)
case "$SLURM_ARRAY_TASK_ID" in
    0) MODEL=vits_r32; DIT=("${DIT_S[@]}"); OUT=dits_80k ;;
    1) MODEL=vits_r16; DIT=("${DIT_S[@]}"); OUT=dits_80k ;;
    2) MODEL=vits_r8;  DIT=("${DIT_S[@]}"); OUT=dits_80k ;;
    3) MODEL=vits_r8;  DIT=("${DIT_B[@]}"); OUT=ditb_80k ;;
    *) echo "unknown SLURM_ARRAY_TASK_ID=$SLURM_ARRAY_TASK_ID" >&2; exit 1 ;;
esac
echo "diffusability budget control: MODEL=$MODEL DIT=${DIT[*]} OUT=$OUT"

uv run --frozen --no-sync python scripts/eval_diffusability.py \
    --data-dir "$TMPDIR/cache" \
    --models "$MODEL" \
    --train-stride 2 \
    --eval-per-run 64 \
    "${DIT[@]}" \
    --dit-steps 80000 \
    --dit-batch-size 128 \
    --sample-steps 50 \
    --skip-complexity \
    --out-dir "outputs/diffusability_budget/$OUT"
