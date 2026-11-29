#!/bin/bash
# one GPU on a node holding the stage-6 training cache; steps are run into it with srun --overlap
#SBATCH --job-name=s9-check
#SBATCH --partition=gamma --account=gamma --qos=gamma-huge-long
#SBATCH --gres=gpu:1 --cpus-per-task=6 --mem=64G --time=06:00:00
#SBATCH --output=/fs/gamma-projects/FFD3D/dggt_scene_20261127/stage9/logs/%x-%j.log
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
test -f /scratch1/jlin1219/dggt_s6_cache_s1/.copied && echo cache ok
sleep 6h
