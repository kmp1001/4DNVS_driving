#!/bin/bash
# submit_pipe.sh <geo|feat> <steps>: the GPU configurations the user allows, first come first served. Each is tried alone
# for 45 s; if none starts, all are queued and the first one to start cancels the others (train_pipeline.sbatch lock).
stage=$1; steps=$2
S=/fs/gamma-projects/FFD3D/dggt_scene_20261127/stage9; A=$S/agent; cd $S/scripts
if squeue -h -u $USER -n s9-$stage -t R,CG | grep -q .; then echo "a $stage training job is already running"; exit 1; fi
for j in $(squeue -h -u $USER -n s9-$stage -o %i); do scancel $j; done
rm -f $A/pipe_$stage.lock; : > $A/pipe_${stage}_candidates
C=("--nodes=1 --gres=gpu:l40s:4 --cpus-per-task=8 --mem=64G"
   "--nodes=1 --gres=gpu:rtxa6000:4 --cpus-per-task=8 --mem=64G"
   "--nodes=2 --gres=gpu:rtxa6000:4 --cpus-per-task=8 --mem=64G --propagate=NONE"
   "--nodes=1 --gres=gpu:rtxa5000:8 --cpus-per-task=16 --mem=120G")
one() { sbatch --parsable --job-name=s9-$stage $1 train_pipeline.sbatch $stage $steps; }
for c in "${C[@]}"; do
  j=$(one "$c") || continue
  echo $j > $A/pipe_${stage}_candidates; echo $j > $A/pipe_$stage.jobid; sleep 45
  if [ "$(squeue -h -j $j -o %t)" != PD ]; then echo "started job $j: $c"; exit 0; fi
  scancel $j
done
: > $A/pipe_${stage}_candidates
for c in "${C[@]}"; do j=$(one "$c") && echo "$j  $c" && echo $j >> $A/pipe_${stage}_candidates; done
