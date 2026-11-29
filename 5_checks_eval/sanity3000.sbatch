#!/bin/bash
# the same overfit run resumed from 1500 to 3000 steps (do the continuous variables get learned?), pure-noise evaluation
#SBATCH --job-name=s9-sanity3k
#SBATCH --partition=gamma --account=gamma --qos=gamma-huge-long
#SBATCH --gres=gpu:l40s:2 --cpus-per-task=16 --mem=120G --time=02:00:00
#SBATCH --output=/fs/gamma-projects/FFD3D/dggt_scene_20261127/stage9/logs/%x-%j.log
set -euo pipefail
source /fs/gamma-projects/FFD3D/dggt_scene_20261127/scripts/env.sh
export OMP_NUM_THREADS=4
S=$B/stage9; cd $S/scripts
cp $S/results/checks/sanity.json $S/results/checks/sanity_1500.json
torchrun --standalone --nproc_per_node=2 train_flow.py --out $S/results/sanity_final --overfit 4 --steps 3000 --scenes nus_0062 nus_0420 nus_0120 nus_0804 --eval-every 0 > $S/logs/pre_sanity_train3000.log 2>&1
CUDA_VISIBLE_DEVICES=0 python -u checks.py sanity --ckpt $S/results/sanity_final/model_3000.pt --samples $S/results/sanity_final/overfit_samples.json > $S/logs/pre_sanity3000.log 2>&1
echo "sanity3000 ok $(date +%T)"
