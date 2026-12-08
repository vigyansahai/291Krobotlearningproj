#!/bin/bash
# The whole 1.7B-teacher experiment: generate the data, collect it, then one SFT run per style. Submit 1-3 copies:
# they share the work (a task is claimed with mkdir), and a single copy also does all of it.
#   for i in 1 2 3; do sbatch run_teacher_qwen17.sbatch; done
#SBATCH --job-name=teach17
#SBATCH --partition=gpu
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out

cd /home/vigyan/robotlearning291Kproj
source /sw/miniconda/miniconda-3.13/etc/profile.d/conda.sh
conda activate ./.venv
export HF_HUB_OFFLINE=1
export VLLM_USE_V1=0
export PYTHONUNBUFFERED=1

D=results/teacher_qwen17/full
mkdir -p $D
claim() { mkdir $D/claim-$1 2>/dev/null; }
wait_for() {  # give up after 45 minutes, in case the job that claimed the task died
    for i in $(seq 1 270); do ls $D/$1 >/dev/null 2>&1 && return; sleep 10; done
    echo "gave up waiting for $1"; exit 1
}

for s in 0 1 2; do
    claim shard$s || continue
    python -B teacher_qwen17.py generate $D --shard $s --num-shards 3 --limit 600 --samples 2 || exit 1
    touch $D/done-shard$s
done
for s in 0 1 2; do wait_for done-shard$s; done
if claim collect; then
    python -B teacher_qwen17.py collect $D || exit 1
    touch $D/done-collect
fi
wait_for done-collect
for f in mathOnly principle mistake; do
    claim sft-$f && python -B sft_compare.py teacher17 $f
done
