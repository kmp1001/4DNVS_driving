#!/bin/bash
# end-to-end evaluation of the two stages at one step on all chunks of the 8 validation scenes (test stays isolated)
#   sbatch eval_pipeline.sbatch <steps>   -> results/pipe_eval_<steps>/
#SBATCH --job-name=s9-pipeval
#SBATCH --partition=gamma --account=gamma --qos=gamma-huge-long --time=04:00:00 --requeue
#SBATCH --gres=gpu:rtxa6000:1 --cpus-per-task=4 --mem=32G
#SBATCH --array=0-3
#SBATCH --output=/fs/gamma-projects/FFD3D/dggt_scene_20261127/stage9/logs/%x-%A_%a.log
set -euo pipefail
steps=$1
source /fs/gamma-projects/FFD3D/dggt_scene_20261127/scripts/env.sh
export OMP_NUM_THREADS=4 PYTHONWARNINGS=ignore::FutureWarning
S=$B/stage9; cd $S/scripts
VAL=$(python -c "from s9 import scene_names; print(' '.join(scene_names('val')))" | tail -1)
python -u eval_pipeline.py --out $S/results/pipe_eval_$steps --geo $S/results/pipe_geo/model_$steps.pt --feat $S/results/pipe_feat/model_$steps.pt \
    --scenes $VAL --all-chunks --shard $SLURM_ARRAY_TASK_ID 4
