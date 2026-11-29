#!/usr/bin/env bash
# Dedicated, user-approved video reconstruction environment. No existing env edits.
set -euo pipefail
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 MAX_JOBS=2
export PIP_CACHE_DIR="$HOME/kevin/cache/pip"
ROOT="$HOME/kevin"
ENV="$ROOT/envs/demo_gvhmr"
REPO="$ROOT/GVHMR"
mkdir -p "$ROOT/eval_videos/demo_reconstruction" "$ROOT/cache/pip"
if [ ! -d "$REPO/.git" ]; then
  git clone https://github.com/zju3dv/GVHMR.git "$REPO"
fi
test "$(git -C "$REPO" rev-parse HEAD)" = ee960bb6e2ea2d381aa97f08e9b71ef320b624b1
if [ ! -x "$ENV/bin/python" ]; then
  "$HOME/miniconda3/bin/conda" create -y -p "$ENV" python=3.10 pip
fi
cd "$REPO"
# Chumpy's published setup.py imports pip; build it in this dedicated environment
# with explicit build dependencies rather than modifying its source.
"$ENV/bin/python" -m pip install 'setuptools==70.3.0' wheel 'numpy==1.23.5' scipy cython
"$ENV/bin/python" -m pip install --no-build-isolation chumpy
"$ENV/bin/python" -m pip install -r requirements.txt
"$ENV/bin/python" -m pip install -e .
"$ENV/bin/python" -m pip install 'mujoco==3.3.7' 'numpy==1.23.5'
"$ENV/bin/python" -m pip freeze > "$ROOT/eval_videos/demo_reconstruction/environment.txt"
touch "$ROOT/eval_videos/demo_reconstruction/setup.complete"
