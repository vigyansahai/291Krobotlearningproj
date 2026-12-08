#!/bin/bash
# Qwen rewrites Luna's solutions (rewrite.py), on 1-4 GPUs. Extra args go to rewrite.py:
#   sbatch run_rewrite.sbatch --n 30                     # both modes, both models, 30 problems x 3 formats
#   MODELS=Qwen3-1.7B MODES=whole sbatch --time=02:00:00 run_rewrite.sbatch --n 1000 --balanced
# Optional env vars: MODELS, MODES (default: all), DEST (where collected rewrites go, default rewrites/v3).
#SBATCH --job-name=rewrite
#SBATCH --partition=gpu
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out

cd /home/vigyan/robotlearning291Kproj
source /sw/miniconda/miniconda-3.13/etc/profile.d/conda.sh
conda activate ./.venv
export HF_HUB_OFFLINE=1
export VLLM_USE_V1=${VLLM_USE_V1:-0}

IFS=',' read -ra GPUS <<< "$CUDA_VISIBLE_DEVICES"
N=${#GPUS[@]}
OUT=results/rewrite/$SLURM_JOB_ID
echo "Running on $(hostname) with $N GPU(s): $CUDA_VISIBLE_DEVICES"

for MODE in ${MODES:-whole pieces}; do
    for MODEL in ${MODELS:-Qwen3-0.6B Qwen3-1.7B}; do
        PIDS=()
        for i in "${!GPUS[@]}"; do
            CUDA_VISIBLE_DEVICES=${GPUS[$i]} python rewrite.py --model models/$MODEL --mode $MODE \
                --out-dir $OUT/$MODE --shard $i --num-shards $N "$@" \
                > logs/${SLURM_JOB_ID}_${MODE}_${MODEL}_shard$i.log 2>&1 &
            PIDS+=($!)
        done
        for pid in "${PIDS[@]}"; do
            wait $pid || { echo "$MODE $MODEL: a shard failed, see logs/${SLURM_JOB_ID}_${MODE}_${MODEL}_*.log"; exit 1; }
        done
    done
    python rewrite.py --collect $OUT/$MODE --dest ${DEST:-rewrites/v3}/$MODE
done
