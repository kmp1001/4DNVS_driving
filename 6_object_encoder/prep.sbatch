#!/bin/bash
# compact point cache of the Object Encoder adaptation (needs the node-local stage-6 cache); 2 GPUs x 3 processes
#SBATCH --job-name=oe-prep
#SBATCH --partition=gamma --account=gamma --qos=gamma-huge-long
#SBATCH --gres=gpu:2 --cpus-per-task=8 --mem=60G --time=01:00:00
#SBATCH --output=/fs/gamma-projects/FFD3D/dggt_scene_20261127/objenc/logs/%x-%j.log
set -euo pipefail
source /fs/gamma-projects/FFD3D/dggt_scene_20261127/scripts/env.sh
export OMP_NUM_THREADS=2
cd $B/objenc/scripts
test -f /scratch1/jlin1219/dggt_s6_cache_s1/.copied
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "start $(date +%T)"; p=()
for i in 0 1 2 3 4 5; do CUDA_VISIBLE_DEVICES=$(echo $CUDA_VISIBLE_DEVICES | cut -d, -f$((i % 2 + 1))) python -u prep.py $i 6 > ../logs/prep_$i.log 2>&1 & p+=($!); done
for q in ${p[@]}; do wait $q; done
du -sh /fs/nexus-scratch/jlin1219/dggt_objenc_cache; touch /fs/nexus-scratch/jlin1219/dggt_objenc_cache/.done
echo "prep end $(date +%T)"
