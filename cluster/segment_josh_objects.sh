#!/usr/bin/env bash
set -euo pipefail
root="$HOME/kevin"
repo="$root/wt/demo-reconstruction"
export PATH="$root/envs/motion_josh/bin:$PATH"
export XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYOPENGL_PLATFORM=egl HF_HUB_DISABLE_XET=1 HF_HUB_OFFLINE=1
cd "$root/motion_extractors/JOSH"
gpu=$(python "$repo/cluster/gpu_slots.py" reserve --owner $$ --count 1 --mb 41000 --gpu "$2")
test -n "$gpu" || { echo NO_GPU_RESERVATION; exit 4; }
trap 'status=$?; python "$repo/cluster/gpu_slots.py" release --owner $$ --gpu "$gpu"; echo "SEGMENT_EXIT=$status"' EXIT
export CUDA_VISIBLE_DEVICES="$gpu"
echo "SAM_GPU=$gpu OWNER=$$"
python -u "$repo/cluster/segment_josh_objects.py" "$1"
