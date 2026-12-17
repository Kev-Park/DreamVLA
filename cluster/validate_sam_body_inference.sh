#!/usr/bin/env bash
set -euo pipefail
root="$HOME/kevin"
repo="$root/wt/demo-reconstruction"
export PATH="$root/envs/motion_sam3d_body/bin:$PATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYOPENGL_PLATFORM=egl HF_HUB_DISABLE_XET=1
export TORCH_HOME="$root/cache/motion_torch" XDG_CACHE_HOME="$root/cache/motion_xdg"
test -s "$root/eval_videos/motion_extraction_20261217/setup/sam3d_assets.json"
gpu=$(python "$repo/cluster/gpu_slots.py" reserve --owner $$ --count 1 --mb 26000 --gpu 0)
test -n "$gpu" || exit 4
trap 'status=$?; python "$repo/cluster/gpu_slots.py" release --owner $$ --gpu "$gpu"; echo "SAM3D_VALIDATION_EXIT=$status"' EXIT
export CUDA_VISIBLE_DEVICES="$gpu" EGL_DEVICE_ID="$gpu"
echo "SAM3D_VALIDATION_GPU=$gpu OWNER=$$"
cd "$root/motion_extractors/sam-3d-body"
python -u "$repo/cluster/validate_sam_body_inference.py"
