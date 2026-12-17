#!/usr/bin/env bash
set -euo pipefail
repo="$HOME/kevin/wt/demo-reconstruction"
export XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
gpu=$(python3 "$repo/cluster/gpu_slots.py" reserve --owner $$ --count 1 --mb 4000 --gpu 0)
test "$gpu" = 0
trap 'python3 "$repo/cluster/gpu_slots.py" release --owner $$ --gpu 0' EXIT
export CUDA_VISIBLE_DEVICES=0 MUJOCO_EGL_DEVICE_ID=0 EGL_DEVICE_ID=0 MUJOCO_GL=egl
for clip in clip01 clip02 clip03 clip04 clip05 clip06; do
 test -f "$HOME/kevin/eval_videos/motion_extraction_20261217/holosoma_gem/motions/$clip.npz"
 "$HOME/.holosoma_deps/miniconda3/envs/hsretargeting/bin/python" -u "$repo/cluster/render_holosoma_comparison.py" "$clip"
done
