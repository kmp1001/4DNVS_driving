#!/bin/bash
# first come, first served over the allowed configurations. To avoid preempting several jobs at once, each configuration
# is first tried alone for 40 s; if none starts, all of them are submitted and the first to start cancels the rest.
S=/fs/gamma-projects/FFD3D/dggt_scene_20261127/stage9; A=$S/agent; cd $S/scripts
rm -rf $A/train.lock; : > $A/train_candidates
declare -a C=(
  "--nodes=1 --gres=gpu:l40s:4 --cpus-per-task=32 --mem=200G"
  "--nodes=2 --ntasks-per-node=1 --gres=gpu:rtxa6000:4 --cpus-per-task=15 --mem=100G"
  "--nodes=1 --gres=gpu:rtxa5000:8 --cpus-per-task=32 --mem=180G"
  "--nodes=1 --gres=gpu:rtxa6000:4 --cpus-per-task=15 --mem=100G"
  "--nodes=1 --gres=gpu:l40s:2 --cpus-per-task=16 --mem=100G"
  "--nodes=1 --gres=gpu:rtxa5000:4 --cpus-per-task=16 --mem=100G")
for c in "${C[@]}"; do
  j=$(sbatch --parsable $c train.sbatch) || continue
  echo $j > $A/train_candidates; echo $j > $A/jobid; sleep 40
  if [ "$(squeue -h -j $j -o %t)" != PD ]; then echo "started job $j: $c"; exit 0; fi
  scancel $j
done
: > $A/train_candidates
for c in "${C[@]}"; do j=$(sbatch --parsable $c train.sbatch) && echo $j >> $A/train_candidates; done
head -1 $A/train_candidates > $A/jobid
# the watcher follows agent/jobid: wait here until one candidate holds the lock
until [ -f $A/train.lock/id ]; do sleep 20; done
echo "started job $(cat $A/train.lock/id)"
