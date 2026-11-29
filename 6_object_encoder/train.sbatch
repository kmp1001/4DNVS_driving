#!/bin/bash
# Object Encoder + Decoder joint training on N GPUs of one node (global batch unchanged): benchmark, then training
#SBATCH --job-name=oe-train
#SBATCH --partition=gamma --account=gamma --qos=gamma-huge-long
#SBATCH --gres=gpu:l40s:4 --cpus-per-task=16 --mem=120G --time=03:00:00
#SBATCH --output=/fs/gamma-projects/FFD3D/dggt_scene_20261127/objenc/logs/%x-%j.log
set -euo pipefail
source /fs/gamma-projects/FFD3D/dggt_scene_20261127/scripts/env.sh
export OMP_NUM_THREADS=2
cd $B/objenc/scripts
test -f /fs/nexus-scratch/jlin1219/dggt_objenc_cache/.done
N=$(nvidia-smi -L | wc -l); nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
run(){ torchrun --standalone --nproc_per_node=$N train.py "$@"; }
[ -f ../results/train/bench.json ] || run --bench
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader -l 10 >> ../results/gpu_util.csv & S=$!
run --steps ${STEPS:-10000}
kill $S
echo "all done $(date)"
