#!/usr/bin/env bash
set -euo pipefail
root="$HOME/kevin"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES='' XLA_PYTHON_CLIENT_PREALLOCATE=false
unset HS_SPHEREHAND
study="$root/eval_videos/motion_extraction_20261217/holosoma_gem"
mkdir -p "$study/logs" "$study/motions"
cd "$root/holosoma/src/holosoma_retargeting/holosoma_retargeting"
for clip in clip01 clip02 clip03 clip04 clip05 clip06; do
 test ! -e "$study/motions/$clip.npz" || continue
 "$HOME/.holosoma_deps/miniconda3/envs/hsretargeting/bin/python" -u examples/robot_retarget.py --task-type robot_only --data-format smplx --task-name "$clip" --data-path "$study/inputs" --save-dir "$study/motions" > "$study/logs/$clip.log" 2>&1
 echo "HOLOSOMA_FINISHED $clip"
done
