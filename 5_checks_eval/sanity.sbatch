#!/bin/bash
# real 2-GPU step benchmark, then the joint overfit run and its pure-noise evaluation
#SBATCH --job-name=s9-sanity
#SBATCH --partition=gamma --account=gamma --qos=gamma-huge-long
#SBATCH --gres=gpu:l40s:2 --cpus-per-task=16 --mem=120G --time=06:00:00
#SBATCH --output=/fs/gamma-projects/FFD3D/dggt_scene_20261127/stage9/logs/%x-%j.log
set -euo pipefail
source /fs/gamma-projects/FFD3D/dggt_scene_20261127/scripts/env.sh
export OMP_NUM_THREADS=4
S=$B/stage9; cd $S/scripts; M=$S/results/pretrain; mkdir -p $M
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
run(){ name=$1; shift; [ -f $M/$name.ok ] && return 0; echo "$name start $(date +%T)"; "$@" > $S/logs/pre_$name.log 2>&1; touch $M/$name.ok; echo "$name ok $(date +%T)"; }
TRAIN4="nus_0062 nus_0420 nus_0120 nus_0804"
run bench2 torchrun --standalone --nproc_per_node=2 train_flow.py --out $S/results/bench2 --steps 80 --eval-every 0
run sanity_train torchrun --standalone --nproc_per_node=2 train_flow.py --out $S/results/sanity_final --overfit 4 --steps 1500 --scenes $TRAIN4 --eval-every 0
run sanity env CUDA_VISIBLE_DEVICES=0 python -u checks.py sanity --ckpt $S/results/sanity_final/model_1500.pt --samples $S/results/sanity_final/overfit_samples.json
echo "sanity job done $(date)"
