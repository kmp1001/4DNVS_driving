#!/bin/bash
# one pre-training step as its own job: sbatch [--gres ...] --export=ALL,NAME=<name> check.sbatch <command...>
#SBATCH --job-name=s9-chk
#SBATCH --partition=gamma --account=gamma --qos=gamma-huge-long
#SBATCH --gres=gpu:l40s:1 --cpus-per-task=8 --mem=64G --time=04:00:00
#SBATCH --output=/fs/gamma-projects/FFD3D/dggt_scene_20261127/stage9/logs/%x-%j.log
set -euo pipefail
source /fs/gamma-projects/FFD3D/dggt_scene_20261127/scripts/env.sh
export OMP_NUM_THREADS=4
cd $B/stage9/scripts; M=$B/stage9/results/pretrain; mkdir -p $M
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "$NAME start $(date +%T)"; "$@" > ../logs/pre_$NAME.log 2>&1; touch $M/$NAME.ok; echo "$NAME ok $(date +%T)"
