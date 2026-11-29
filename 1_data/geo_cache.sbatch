#!/bin/bash
# LiDAR-empty label volumes of the train + val scenes (geo.py), 4 shards on 4 GPUs
#SBATCH --job-name=s9-empty
#SBATCH --partition=gamma --account=gamma --qos=gamma-huge-long
#SBATCH --gres=gpu:rtxa6000:1 --cpus-per-task=4 --mem=24G --time=02:00:00
#SBATCH --array=0-3
#SBATCH --output=/fs/gamma-projects/FFD3D/dggt_scene_20261127/stage9/logs/%x-%A_%a.log
set -euo pipefail
source /fs/gamma-projects/FFD3D/dggt_scene_20261127/scripts/env.sh
export OMP_NUM_THREADS=4
cd $B/stage9/scripts
python -u geo.py --shard $SLURM_ARRAY_TASK_ID 4
