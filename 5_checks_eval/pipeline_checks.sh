#!/bin/bash
# functional checks of Stage 9 inside the one-GPU allocation $1 (steps run one after another; a failure stops)
J=$1; S9=/fs/gamma-projects/FFD3D/dggt_scene_20261127/stage9; C=$S9/cache; N=$C/norm_dev.pt
VAL="nus_0315 nus_0525"; TRAIN="nus_0062 nus_0420 nus_0120 nus_0804"
cd $S9/scripts
run(){ srun --jobid $J --overlap --gres=gpu:1 $S9/scripts/run.sh "$@" || exit 1; }
run dit python checks.py dit
run teacher_global python build.py teacher $VAL $TRAIN
run teacher_chunk python build.py teacher --per-chunk $VAL
run norm_dev python build.py norm --out $N $TRAIN
run retrieval python checks.py retrieval $VAL $TRAIN --norm $N
run teacher_check python teacher_check.py $VAL --norm $N
run coverage python checks.py coverage $VAL
run bench python checks.py bench nus_0420 --norm $N
echo "pipeline done"
