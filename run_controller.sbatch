#!/bin/bash
# One controller run (LoRA training + Reward evaluation) on one GPU. Args go to controller.py:
#   sbatch run_controller.sbatch --policy thompson --run v100-thompson --rounds 180 --n 25
# Keep --n equal to round_budget.questions in the config. Rerunning the same command resumes the run.
# Optional env var: CONFIG (default student/controller-v100.json).
#SBATCH --job-name=controller
#SBATCH --partition=gpu
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out

cd /home/vigyan/robotlearning291Kproj
source /sw/miniconda/miniconda-3.13/etc/profile.d/conda.sh
conda activate ./.venv
export HF_HUB_OFFLINE=1
export VLLM_USE_V1=0
export PYTHONUNBUFFERED=1

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -B controller.py --backend lora --student-config ${CONFIG:-student/controller-v100.json} "$@"
