#!/bin/bash
# the ONE full-condition Stage-9 model on whichever configuration started first (submit with submit_train.sh): global
# batch = number of GPUs, at most 10000 steps, resumes from results/train/latest.pt
#SBATCH --job-name=s9-train
#SBATCH --partition=gamma --account=gamma --qos=gamma-huge-long --time=3-00:00:00
#SBATCH --output=/fs/gamma-projects/FFD3D/dggt_scene_20261127/stage9/logs/%x-%j.log
set -euo pipefail
source /fs/gamma-projects/FFD3D/dggt_scene_20261127/scripts/env.sh
export OMP_NUM_THREADS=4
S=$B/stage9; A=$S/agent; cd $S/scripts
# only one candidate may train: the first to start takes the lock and cancels the others
if ! mkdir $A/train.lock 2>/dev/null; then
  holder=$(cat $A/train.lock/id 2>/dev/null || true)
  if [ "$holder" != "$SLURM_JOB_ID" ] && [ -n "$holder" ] && squeue -h -j $holder -t R 2>/dev/null | grep -q .; then echo "job $holder already trains"; exit 0; fi
fi
echo $SLURM_JOB_ID > $A/train.lock/id; echo $SLURM_JOB_ID > $A/jobid
for j in $(cat $A/train_candidates 2>/dev/null); do [ $j = $SLURM_JOB_ID ] || scancel $j 2>/dev/null || true; done
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
per=$(nvidia-smi -L | wc -l); extra=""
nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | grep -q A5000 && extra="--checkpoint-blocks"
echo "nodes $SLURM_JOB_NUM_NODES, GPUs per node $per $extra"
mkdir -p $S/results/train
run="torchrun --nproc_per_node=$per train_flow.py --out $S/results/train --steps 10000 $extra"
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader -l 60 >> $S/results/train/gpu_util_$SLURM_JOB_ID.csv & G=$!
if [ $SLURM_JOB_NUM_NODES = 1 ]; then
  ${run/torchrun/torchrun --standalone}
else
  head=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -1)
  srun --propagate=NONE --ntasks-per-node=1 ${run/torchrun/torchrun --nnodes=$SLURM_JOB_NUM_NODES --rdzv_id=$SLURM_JOB_ID --rdzv_backend=c10d --rdzv_endpoint=$head:$((20000 + SLURM_JOB_ID % 20000))}
fi
kill $G
echo "training done $(date)"
