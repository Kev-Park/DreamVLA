#!/usr/bin/env bash
set -euo pipefail
root="$HOME/kevin"
src="$root/motion_extractors/JOSH"
export PATH="$root/envs/motion_josh/bin:$PATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
export UV_CACHE_DIR="$root/cache/motion_uv" HF_HUB_DISABLE_XET=1
# SAM3 still imports pkg_resources, removed in setuptools 81.
uv pip install --python "$root/envs/motion_josh/bin/python" 'setuptools<81' gdown
git -C "$src/third_party/tram" pull --ff-only https://github.com/Kev-Park/tram.git main
cd "$src"
mkdir -p data/smpl data/checkpoints
for file in third_party/tram/data/smpl/*; do
  dest="data/smpl/$(basename "$file")"
  test -e "$dest" || ln -s "../../$file" "$dest"
done
test -e data/smpl/SMPL_NEUTRAL.pkl || ln -s "$root/GVHMR/inputs/checkpoints/body_models/smpl/SMPL_NEUTRAL.pkl" data/smpl/SMPL_NEUTRAL.pkl
python -m preprocess.run_tram --help
python -m preprocess.run_sam3 --help
if [ ! -s data/checkpoints/vimo_checkpoint.pth.tar ]; then
  gdown 1fdeUxn_hK4ERGFwuksFpV_-_PHZJuoiW -O data/checkpoints/vimo_checkpoint.pth.tar
fi
if [ ! -s data/checkpoints/deco_best.pth ]; then
  curl --fail --location --max-time 900 'https://keeper.mpdl.mpg.de/f/6f2e2258558f46ceb269/?dl=1' -o data/checkpoints/deco_best.pth.partial
  mv data/checkpoints/deco_best.pth.partial data/checkpoints/deco_best.pth
fi
sha256sum data/checkpoints/vimo_checkpoint.pth.tar data/checkpoints/deco_best.pth > "$root/eval_videos/motion_extraction_20261217/setup/josh_assets.sha256"
echo JOSH_ASSETS_READY
