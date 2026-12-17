#!/usr/bin/env bash
set -euo pipefail
method=$1
shard=${2:-a}
repo="$HOME/kevin/wt/demo-reconstruction"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false PYOPENGL_PLATFORM=egl HF_HUB_DISABLE_XET=1
if [ "$method" = sam3d ]; then
 env="$HOME/kevin/envs/motion_sam3d_body"; requested_gpu=2; mb=26000; script=extract_sam_body_full.py
 if [ "$shard" = b ]; then requested_gpu=4; fi
 export TORCH_HOME="$HOME/kevin/cache/motion_torch" XDG_CACHE_HOME="$HOME/kevin/cache/motion_xdg"
elif [ "$method" = josh ]; then
 env="$HOME/kevin/envs/motion_josh"; requested_gpu=1; mb=33000; script=extract_josh_full.py
 if [ "$shard" = b ]; then requested_gpu=3; fi
 if [ "$shard" = c ]; then requested_gpu=2; fi
else exit 2; fi
export PATH="$env/bin:$PATH"
mkdir -p "$HOME/kevin/eval_videos/motion_extraction_20261217/${method}_full"
exec 9>"$HOME/kevin/eval_videos/motion_extraction_20261217/${method}_full/run_${shard}.lock"
flock -n 9 || exit 3
gpu=$(python "$repo/cluster/gpu_slots.py" reserve --owner $$ --count 1 --mb "$mb" --gpu "$requested_gpu")
test -n "$gpu" || exit 4
trap 'status=$?; python "$repo/cluster/gpu_slots.py" release --owner $$ --gpu "$gpu"; echo "EXTRACTOR_EXIT=$status"' EXIT
export CUDA_VISIBLE_DEVICES="$gpu" EGL_DEVICE_ID="$gpu" MUJOCO_EGL_DEVICE_ID="$gpu"
echo "EXTRACTOR=$method OWNER=$$ GPU=$gpu"
if [ "$shard" = a ]; then python -u "$repo/cluster/$script" 1 2 3
elif [ "$shard" = b ] && [ "$method" = josh ]; then python -u "$repo/cluster/$script" 4 5
elif [ "$shard" = b ]; then python -u "$repo/cluster/$script" 4 5 6
elif [ "$shard" = c ] && [ "$method" = josh ]; then python -u "$repo/cluster/$script" 6
else exit 2; fi
