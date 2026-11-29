#!/bin/bash
# one shard of a cache build in its own allocation: submit 4 of them (4 x 6 = 24 CPUs, one GPU each: processes sharing
# a GPU run slower). usage: sbatch --export=ALL,NAME=<log name>,SHARD=<i>,SHARDS=4 build.sbatch <build.py arguments>
#SBATCH --job-name=s9-build
#SBATCH --partition=gamma --account=gamma --qos=gamma-huge-long
#SBATCH --gres=gpu:1 --cpus-per-task=6 --mem=32G --time=06:00:00
#SBATCH --output=/fs/gamma-projects/FFD3D/dggt_scene_20261127/stage9/logs/%x-%j.log
set -euo pipefail
source /fs/gamma-projects/FFD3D/dggt_scene_20261127/scripts/env.sh
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
cd $B/stage9/scripts
test -f /scratch1/jlin1219/dggt_s6_cache_s1/.copied
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
start=$(date +%s)
python -u build.py "$@" --shard $SHARD $SHARDS > ../logs/${NAME}_$SHARD.log 2>&1
echo "$NAME shard $SHARD done in $(( $(date +%s) - start )) s"
