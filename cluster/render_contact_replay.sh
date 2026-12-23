#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/kevin/wt/demo-reconstruction/cluster"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=1
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa CUDA_VISIBLE_DEVICES=-1
out="${1:?new review folder}"
original="${2:?existing motion folder}"
shift 2
[[ "$out" =~ ^[[:alnum:]_-]+$ && "$original" =~ ^[[:alnum:]_-]+$ ]]
for n in "$@"; do
  [[ "$n" =~ ^[1-6]$ ]]
  "$HOME/kevin/envs/kimodo/bin/python" -u review_world_motion.py "$out" "clip0$n" depth_replay "$original"
done
echo DEPTH_REPLAY_COMPLETE "$out" "$@"
