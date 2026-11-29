#!/bin/bash
# 12-vehicle evaluation of the adapted Object Encoder / Decoder, one shard per single-GPU job (needs the stage-6 cache)
#SBATCH --job-name=oe-eval
#SBATCH --partition=gamma --account=gamma --qos=gamma-huge-long
#SBATCH --gres=gpu:1 --cpus-per-task=4 --mem=48G --time=02:00:00
#SBATCH --output=/fs/gamma-projects/FFD3D/dggt_scene_20261127/objenc/logs/%x-%j.log
set -euo pipefail
source /fs/gamma-projects/FFD3D/dggt_scene_20261127/scripts/env.sh
export OMP_NUM_THREADS=2
cd $B/objenc/scripts
test -f /scratch1/jlin1219/dggt_s6_cache_s1/.copied
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
mkdir -p ../results/eval/images
python -u eval12.py $SHARD $SHARDS
echo "shard done $(date)"
