#!/usr/bin/env bash
# A short source-video smoke test; not a blind-comparison result.
set -euo pipefail
root="$HOME/kevin"
repo="$root/wt/demo-reconstruction"
out="$root/eval_videos/motion_extraction_20261217/gem_smoke"
mkdir -p "$out"
exec 9>"$out/run.lock"
flock -n 9 || exit 3
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYOPENGL_PLATFORM=egl
export YOLO_CONFIG_DIR="$root/cache/motion_ultralytics"
export PATH="$root/envs/motion_gem/bin:$PATH"
test -s "$root/eval_videos/motion_extraction_20261217/setup/gem_assets.json"
gpu=$(python "$repo/cluster/gpu_slots.py" reserve --owner $$ --count 1 --mb 28000)
test -n "$gpu" || { echo 'NO_GPU_RESERVATION'; exit 4; }
trap 'status=$?; python "$repo/cluster/gpu_slots.py" release --owner $$ --gpu "$gpu"; echo "GEM_VALIDATION_EXIT=$status"' EXIT
export CUDA_VISIBLE_DEVICES="$gpu"
echo "GEM_VALIDATION_GPU=$gpu OWNER=$$"
if [ ! -e "$out/clip01_first60.mp4" ]; then
  ffmpeg -nostdin -v error -n -threads 1 -i "$root/incoming/demo_vid/clip01.mov" -frames:v 60 -an -c:v libx264 -threads 1 -crf 12 "$out/clip01_first60.mp4"
fi
cd "$root/motion_extractors/GEM"
python -u scripts/demo/demo_smpl_hpe.py --video "$out/clip01_first60.mp4" --ckpt_path "$root/models/motion_gem/gem_smpl.ckpt" --output_root "$out/results" --static_cam --no_render
