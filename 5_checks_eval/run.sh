#!/bin/bash
# usage (inside the allocation): run.sh NAME command...   -> logs/NAME.log
source /fs/gamma-projects/FFD3D/dggt_scene_20261127/scripts/env.sh
export OMP_NUM_THREADS=4
cd /fs/gamma-projects/FFD3D/dggt_scene_20261127/stage9/scripts
name=$1; shift
"$@" 2>&1 | grep -v -E "Warning|warnings.warn|^  *self\.|weights_only" > ../logs/$name.log
rc=${PIPESTATUS[0]}
echo "$name rc=$rc"
exit $rc
