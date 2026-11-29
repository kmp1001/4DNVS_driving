#!/bin/bash
# exercises the in-training evaluation with all training scenes loaded: 4 steps, then evaluate_step (2 GPUs)
#SBATCH --job-name=s9-evaltest
#SBATCH --partition=gamma --account=gamma --qos=gamma-huge-long
#SBATCH --gres=gpu:l40s:2 --cpus-per-task=16 --mem=120G --time=01:00:00
#SBATCH --output=/fs/gamma-projects/FFD3D/dggt_scene_20261127/stage9/logs/%x-%j.log
set -euo pipefail
source /fs/gamma-projects/FFD3D/dggt_scene_20261127/scripts/env.sh
export OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
S=$B/stage9; cd $S/scripts
torchrun --standalone --nproc_per_node=2 train_flow.py --out $S/results/evaltest --steps 4 --eval-every 4 > $S/logs/pre_evaltest.log 2>&1
echo "evaltest ok $(date +%T)"
