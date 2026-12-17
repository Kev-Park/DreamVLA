#!/usr/bin/env bash
# Published JOSH stages, original defaults, short clip; no visualization server.
set -euo pipefail
root="$HOME/kevin"
repo="$root/wt/demo-reconstruction"
out="$root/eval_videos/motion_extraction_20261217/josh_smoke"
mkdir -p "$out/rgb"
exec 9>"$out/run.lock"
flock -n 9 || exit 3
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYOPENGL_PLATFORM=egl HF_HUB_DISABLE_XET=1
export PATH="$root/envs/motion_josh/bin:$PATH"
test -s "$root/eval_videos/motion_extraction_20261217/setup/josh_assets.json"
gpu=$(python "$repo/cluster/gpu_slots.py" reserve --owner $$ --count 1 --mb 33000 --gpu 1)
test -n "$gpu" || { echo NO_GPU_RESERVATION; exit 4; }
trap 'status=$?; python "$repo/cluster/gpu_slots.py" release --owner $$ --gpu "$gpu"; echo "JOSH_VALIDATION_EXIT=$status"' EXIT
export CUDA_VISIBLE_DEVICES="$gpu"
echo "JOSH_VALIDATION_GPU=$gpu OWNER=$$"
if [ ! -e "$out/rgb/000059.jpg" ]; then
 ffmpeg -nostdin -v error -n -threads 1 -i "$root/incoming/demo_vid/clip01.mov" -frames:v 60 -start_number 0 -q:v 2 -threads 1 "$out/rgb/%06d.jpg"
fi
cd "$root/motion_extractors/JOSH"
if [ ! -s "$out/mask/000059.png" ]; then
 python -u -m preprocess.run_sam3 --input_folder "$out"
fi
if [ ! -s "$out/tram/hps_track_0.npy" ]; then
 python -u -m preprocess.run_tram --input_folder "$out"
fi
if [ ! -s "$out/deco/hps_track_0.npy" ]; then
 python -u -m preprocess.run_deco --input_folder "$out"
fi
python - "$out" <<'PY'
import sys,json,numpy as np
from pathlib import Path
p=Path(sys.argv[1])
assert len(list((p/'mask').glob('*.png')))==60
assert len(list((p/'mask').glob('*.json')))==60
tracks=list((p/'tram').glob('*.npy'))
assert tracks
for f in tracks:
 d=np.load(f,allow_pickle=True).item()
 for k in ['pred_rotmat','pred_shape','pred_trans']: assert np.isfinite(d[k]).all(),k
 assert min(d['frame'])>=0 and max(d['frame'])<60
 c=np.load(p/'deco'/f.name)
 assert c.shape==(len(d['frame']),6890) and np.isfinite(c).all()
print('JOSH_PREPROCESSING_VALIDATED')
PY
python -u josh/inference.py --input_folder "$out"
