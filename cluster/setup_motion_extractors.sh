#!/usr/bin/env bash
# Approved isolated environments, 2026-12-17. Run in owned tmux, CPU bounded.
set -euo pipefail
method=${1:?gem, sam3d_body or josh}
root="$HOME/kevin"
export CONDA_PKGS_DIRS="$root/cache/motion_conda_$method"
export PIP_CACHE_DIR="$root/cache/motion_pip"
export UV_CACHE_DIR="$root/cache/motion_uv"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MAX_JOBS=2
export CUDA_VISIBLE_DEVICES="" XLA_PYTHON_CLIENT_PREALLOCATE=false
case "$method" in
  gem) py=3.10; repo=GEM; url=https://github.com/NVlabs/GENMO.git; revision=16bebf402d8893184249ee206d957b8248cd8310 ;;
  sam3d_body) py=3.11; repo=sam-3d-body; url=https://github.com/facebookresearch/sam-3d-body.git; revision=b5c765a0d89d789985e186d396315e7590887b94 ;;
  josh) py=3.10; repo=JOSH; url=https://github.com/genforce/JOSH.git; revision=5ef27ad177d068619efa9b13d1eacf9f5b14284b ;;
  *) echo 'Method source must be pinned before setup'; exit 2 ;;
esac
envdir="$root/envs/motion_$method"
src="$root/motion_extractors/$repo"
receipts="$root/eval_videos/motion_extraction_20261217/setup"
mkdir -p "$receipts" "$root/motion_extractors"
exec 9>"$receipts/$method.lock"
flock -n 9 || { echo 'Setup already active'; exit 3; }
trap 'echo "SETUP_EXIT method=$method status=$? time=$(date -Is)"' EXIT
if [ ! -e "$envdir/bin/python" ]; then
  "$HOME/miniconda3/bin/conda" create -y -p "$envdir" --override-channels -c conda-forge "python=$py" pip
fi
export PATH="$envdir/bin:$PATH"
if [ ! -d "$src/.git" ]; then
  git clone --filter=blob:none --depth 1 --no-checkout "$url" "$src"
  if [ "$method" = josh ]; then
    git -C "$src" sparse-checkout set --no-cone '/josh/' '/preprocess/' '/third_party/' '/*.md' '/*.txt' '/*.toml' '/*.sh' '/.gitmodules'
  fi
  git -C "$src" checkout
fi
test "$(git -C "$src" rev-parse HEAD)" = "$revision"
test -z "$(git -C "$src" status --porcelain --untracked-files=no)"
python -m pip install uv
if [ "$method" = josh ]; then
  uv pip install --python "$envdir/bin/python" 'torch==2.7.1' 'torchvision==0.22.1' --index-url https://download.pytorch.org/whl/cu128
else
  uv pip install --python "$envdir/bin/python" 'torch==2.6.0' 'torchvision==0.21.0' --index-url https://download.pytorch.org/whl/cu124
fi
if [ "$method" = gem ]; then
  uv pip install --python "$envdir/bin/python" -e "$src"
  python -c 'import gem, torch; print("GEM_IMPORT_OK", torch.__version__)'
elif [ "$method" = sam3d_body ]; then
  uv pip install --python "$envdir/bin/python" pytorch-lightning pyrender opencv-python yacs scikit-image einops timm dill pandas rich hydra-core hydra-submitit-launcher hydra-colorlog pyrootutils webdataset chump networkx==3.2.1 roma joblib seaborn wandb appdirs appnope ffmpeg cython jsonlines pytest xtcocotools loguru optree fvcore black pycocotools tensorboard huggingface_hub setuptools wheel
  uv pip install --python "$envdir/bin/python" 'git+https://github.com/facebookresearch/detectron2.git@a1ce2f9' --no-build-isolation --no-deps
  cd "$src"
  python -c 'import sam_3d_body, torch; print("SAM3D_BODY_IMPORT_OK", torch.__version__)'
else
  git -C "$src" -c url.https://github.com/.insteadOf=git@github.com: submodule update --init --recursive --depth 1
  uv pip install --python "$envdir/bin/python" -r "$src/requirements.txt" setuptools wheel
  uv pip install --python "$envdir/bin/python" --no-build-isolation git+https://github.com/mattloper/chumpy
  uv pip install --python "$envdir/bin/python" -e "$src"
  python -c 'import josh, torch; print("JOSH_BASE_IMPORT_OK", torch.__version__)'
fi
python -m pip freeze > "$receipts/$method.freeze.txt"
printf '{"method":"%s","source_commit":"%s","environment":"%s","status":"imports_passed","inference_tested":false}\n' "$method" "$revision" "$envdir" > "$receipts/$method.json"
