#!/bin/bash
# FORMAL training of one pipeline stage on all 32 training scenes (submit with submit_pipe.sh <geo|feat> <steps>).
# One job per stage; several GPU configurations queue and the first one to start takes agent/pipe_<stage>.lock and cancels
# the others. Resumes from results/pipe_<stage>/latest.pt (every 1000 steps), also with another GPU configuration.
# When both stages have model_<steps>.pt the end-to-end evaluation is submitted once.
#SBATCH --partition=gamma --account=gamma --qos=gamma-huge-long --time=12:00:00 --requeue
#SBATCH --ntasks-per-node=1
#SBATCH --output=/fs/gamma-projects/FFD3D/dggt_scene_20261127/stage9/logs/%x-%j.log
set -euo pipefail
stage=$1; steps=$2
source /fs/gamma-projects/FFD3D/dggt_scene_20261127/scripts/env.sh
export OMP_NUM_THREADS=4 PYTHONWARNINGS=ignore::FutureWarning
S=$B/stage9; A=$S/agent; L=$A/pipe_$stage.lock; O=$S/results/pipe_$stage; mkdir -p $O; cd $S/scripts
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
echo $SLURM_JOB_ID > $A/pipe_$stage.jobid
for j in $(cat $A/pipe_${stage}_candidates 2>/dev/null); do [ $j = $SLURM_JOB_ID ] || scancel $j 2>/dev/null || true; done
echo "nodes $SLURM_JOB_NODELIST"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
G=$(nvidia-smi -L | wc -l)
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader -l 60 >> $O/gpu_util_$SLURM_JOB_ID.csv & U=$!
HEAD=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -1); PORT=$((20000 + SLURM_JOB_ID % 20000))
srun --ntasks=$SLURM_JOB_NUM_NODES --ntasks-per-node=1 --cpus-per-task=$SLURM_CPUS_PER_TASK torchrun --nnodes=$SLURM_JOB_NUM_NODES --nproc_per_node=$G \
    --rdzv_id=$SLURM_JOB_ID --rdzv_backend=c10d --rdzv_endpoint=$HEAD:$PORT train_pipeline.py --stage $stage --out $O --steps $steps
kill $U
echo "$stage training done $(date)"
if [ -f $S/results/pipe_geo/model_$steps.pt ] && [ -f $S/results/pipe_feat/model_$steps.pt ] && mkdir $A/pipe_eval_$steps.lock 2>/dev/null; then
  sbatch --parsable eval_pipeline.sbatch $steps | tee $A/pipe_eval_$steps.jobid
fi
