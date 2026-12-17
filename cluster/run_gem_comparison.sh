#!/usr/bin/env bash
set -euo pipefail
root="$HOME/kevin"
repo="$root/wt/demo-reconstruction"
export PATH="$root/envs/motion_gem/bin:$PATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false YOLO_CONFIG_DIR="$root/cache/motion_ultralytics"
gpu=$(python "$repo/cluster/gpu_slots.py" reserve --owner $$ --count 1 --mb 28000 --gpu 0)
test -n "$gpu" || exit 4
trap 'status=$?; python "$repo/cluster/gpu_slots.py" release --owner $$ --gpu "$gpu"; echo "GEM_FULL_EXIT=$status"' EXIT
export CUDA_VISIBLE_DEVICES="$gpu"
echo "GEM_FULL_GPU=$gpu OWNER=$$"
python -u "$repo/cluster/run_gem_comparison.py"
