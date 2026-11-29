#!/bin/bash
# the ONE full-condition Stage-9 model: ALWAYS 2 GPUs x batch 1 = global batch 2, 10000 optimiser steps, resumes from
# results/train/latest.pt (submit with submit_train.sh)
#SBATCH --job-name=s9-train
#SBATCH --partition=gamma --account=gamma --qos=gamma-huge-long --time=3-00:00:00
#SBATCH --nodes=1 --output=/fs/gamma-projects/FFD3D/dggt_scene_20261127/stage9/logs/%x-%j.log
set -euo pipefail
source /fs/gamma-projects/FFD3D/dggt_scene_20261127/scripts/env.sh
export OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True      # less fragmentation, same results
S=$B/stage9; A=$S/agent; L=$A/train.lock; cd $S/scripts
# atomic lock (symlink to the owner's job id): only the job that creates it trains
if ! ln -s $SLURM_JOB_ID $L 2>/dev/null; then
  holder=$(readlink $L)
  if [ "$holder" != "$SLURM_JOB_ID" ]; then
    if squeue -h -j "$holder" 2>/dev/null | grep -q .; then echo "job $holder owns the lock"; exit 0; fi
    mv $L $L.stale.$SLURM_JOB_ID 2>/dev/null || { echo "lost the take-over"; exit 0; }      # rename: only one succeeds
    ln -s $SLURM_JOB_ID $L 2>/dev/null || { echo "lost the take-over"; exit 0; }
  fi
fi
[ "$(readlink $L)" = "$SLURM_JOB_ID" ]
echo $SLURM_JOB_ID > $A/jobid
for j in $(cat $A/train_candidates 2>/dev/null); do [ $j = $SLURM_JOB_ID ] || scancel $j 2>/dev/null || true; done
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
[ $(nvidia-smi -L | wc -l) = 2 ]
mkdir -p $S/results/train
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader -l 60 >> $S/results/train/gpu_util_$SLURM_JOB_ID.csv & G=$!
torchrun --standalone --nproc_per_node=2 train_flow.py --out $S/results/train --steps 10000
kill $G
echo "training done $(date)"
