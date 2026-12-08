#!/bin/bash
# One run of sft_compare.py on one GPU, e.g.  sbatch run_sft.sbatch rewrite principle
#SBATCH --job-name=sft
#SBATCH --partition=gpu
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out

cd /home/vigyan/robotlearning291Kproj
source /sw/miniconda/miniconda-3.13/etc/profile.d/conda.sh
conda activate ./.venv
export HF_HUB_OFFLINE=1
export VLLM_USE_V1=0
export PYTHONUNBUFFERED=1

python -B sft_compare.py "$@"
