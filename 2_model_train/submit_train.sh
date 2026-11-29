#!/bin/bash
# no queueing, same training everywhere: 2 GPUs of one type (global batch 2). Each type is tried alone for 40 s; if none
# starts, both are submitted and the one that takes the lock cancels the others.
S=/fs/gamma-projects/FFD3D/dggt_scene_20261127/stage9; A=$S/agent; cd $S/scripts
if squeue -h -u $USER -n s9-train -t R,CG | grep -q .; then echo "a training job is already running"; exit 1; fi
for j in $(squeue -h -u $USER -n s9-train -o %i); do scancel $j; done
rm -f $A/train.lock; : > $A/train_candidates
# 48 GB cards only: the 32 loaded scenes took 26.5 GB per GPU before the free volumes were bit-packed
C=("--gres=gpu:l40s:2 --cpus-per-task=16 --mem=120G" "--gres=gpu:rtxa6000:2 --cpus-per-task=8 --mem=60G")
for c in "${C[@]}"; do
  j=$(sbatch --parsable $c train.sbatch) || continue
  echo $j > $A/train_candidates; echo $j > $A/jobid; sleep 40
  if [ "$(squeue -h -j $j -o %t)" != PD ]; then echo "started job $j: $c"; exit 0; fi
  scancel $j
done
: > $A/train_candidates
for c in "${C[@]}"; do j=$(sbatch --parsable $c train.sbatch) && echo $j >> $A/train_candidates; done
head -1 $A/train_candidates > $A/jobid
until [ -L $A/train.lock ]; do sleep 20; done
echo "started job $(readlink $A/train.lock)"
