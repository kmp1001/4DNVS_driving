#!/bin/bash
# final Feature Diffusion localisation evaluation on the scavenger partition (never preempts anybody; requeued and
# resumed per chunk if preempted)
#SBATCH --job-name=s9-final
#SBATCH --partition=scavenger --account=scavenger --qos=scavenger --requeue
#SBATCH --gres=gpu:rtxa5000:1 --cpus-per-task=4 --mem=24G --time=02:00:00
#SBATCH --nodelist=gammagpu08
#SBATCH --array=0-3
#SBATCH --output=/fs/gamma-projects/FFD3D/dggt_scene_20261127/stage9/logs/%x-%A_%a.log
set -euo pipefail
source /fs/gamma-projects/FFD3D/dggt_scene_20261127/scripts/env.sh
export OMP_NUM_THREADS=4 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONWARNINGS=ignore::FutureWarning
cd $B/stage9/scripts
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -u eval_final.py --shard $SLURM_ARRAY_TASK_ID 4
