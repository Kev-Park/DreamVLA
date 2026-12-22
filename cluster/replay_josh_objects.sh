#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/kevin/wt/demo-reconstruction/cluster"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PATH="$HOME/kevin/envs/kimodo/bin:$PATH"
for clip in clip03 clip05 clip04 clip06 clip01 clip02; do
  python -u review_world_motion.py "$1" "$clip" object_depth "$2"
done
python -u audit_world_interaction.py "$1"
echo REPLAY_COMPLETE
