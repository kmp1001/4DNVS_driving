#!/bin/bash
# the ONE V2 overfit run (user 2026-11-29): 4 fixed training samples, from the formal step-1000 weights, <= 3000 steps,
# 2 GPUs, evaluation on the same samples at 1000 / 2000 / 3000; resumes from results/v2_overfit/latest.pt
#SBATCH --job-name=s9-v2train
#SBATCH --partition=gamma --account=gamma --qos=gamma-huge-long --time=01:00:00
#SBATCH --nodes=1 --gres=gpu:l40s:2 --cpus-per-task=16 --mem=120G
#SBATCH --output=/fs/gamma-projects/FFD3D/dggt_scene_20261127/stage9/logs/%x-%j.log
set -euo pipefail
source /fs/gamma-projects/FFD3D/dggt_scene_20261127/scripts/env.sh
export OMP_NUM_THREADS=4
S=$B/stage9; O=$S/results/v2_overfit; cd $S/scripts
mkdir -p $O
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader -l 30 >> $O/gpu_util_$SLURM_JOB_ID.csv & G=$!
torchrun --standalone --nproc_per_node=2 train_flow.py --out $O --overfit 4 --steps 3000 --scenes nus_0062 nus_0420 nus_0120 nus_0804 \
    --init $S/results/train/model_1000.pt --eval-every 1000
kill $G
echo "v2 overfit done $(date)"
