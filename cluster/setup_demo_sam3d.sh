#!/usr/bin/env bash
# Approved isolated runtime; follow pinned upstream installation, no source edits.
set -euo pipefail
# nvidia-pyindex's upstream installer attempts to rewrite account-wide pip
# configuration. Keep the HOME pathname but give the build private home/etc views.
# Only kevin persists writes; account/system configuration is never writable.
if [[ ${SAM3D_INSTALL_SANDBOX:-0} != 1 ]]; then
    owned_root="$(realpath "$HOME/kevin")"
    mkdir -p "$owned_root/cache/sam3d_tmp" "$owned_root/cache/sam3d_xdg"
    system_files=()
    for entry in passwd group nsswitch.conf hosts resolv.conf ld.so.cache localtime; do
        if [[ -e /etc/$entry ]]; then system_files+=(--ro-bind "/etc/$entry" "/etc/$entry"); fi
    done
    for entry in ssl pki; do
        if [[ -d /etc/$entry ]]; then system_files+=(--ro-bind "/etc/$entry" "/etc/$entry"); fi
    done
    exec bwrap --ro-bind / / --dev /dev --tmpfs /etc "${system_files[@]}" \
        --tmpfs "$HOME" --ro-bind "$HOME/miniconda3" "$HOME/miniconda3" \
        --bind "$owned_root" "$owned_root" \
        --bind "$owned_root/cache/sam3d_tmp" /tmp \
        --setenv SAM3D_INSTALL_SANDBOX 1 \
        --setenv XDG_CONFIG_HOME "$owned_root/envs/sam3d_objects/.config" \
        --setenv XDG_CACHE_HOME "$owned_root/cache/sam3d_xdg" \
        -- bash "$0"
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MAX_JOBS=1
export CMAKE_BUILD_PARALLEL_LEVEL=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
export CUDA_VISIBLE_DEVICES= TORCH_CUDA_ARCH_LIST=8.9 FORCE_CUDA=1
export CONDA_PKGS_DIRS="$HOME/kevin/cache/sam3d_conda"
export PIP_CACHE_DIR="$HOME/kevin/cache/sam3d_pip"
repo="$HOME/kevin/sam-3d-objects"
prefix="$HOME/kevin/envs/sam3d_objects"
revision=f91db411c50efee93d8db7aeb323885650f6f722
conda="$HOME/miniconda3/bin/conda"
if [[ ! -d "$repo" ]]; then
    git clone https://github.com/facebookresearch/sam-3d-objects.git "$repo"
    git -C "$repo" checkout --detach "$revision"
fi
test "$(git -C "$repo" rev-parse HEAD)" = "$revision"
test -z "$(git -C "$repo" status --porcelain)"
if [[ ! -x "$prefix/bin/python" ]]; then
    "$conda" env create --prefix "$prefix" --file "$repo/environments/default.yml" --yes
fi
# Conda's compiler activation scripts intentionally inspect unset tool variables.
set +u
eval "$("$conda" shell.bash hook)"
conda activate "$prefix"
set -u
setup_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$repo"
# The legacy pypi.ngc.nvidia.com hostname no longer resolves. NVIDIA's current
# index retains package selection; all upstream version pins remain unchanged.
export PIP_EXTRA_INDEX_URL="https://pypi.nvidia.com https://download.pytorch.org/whl/cu121"
PIP_EXTRA_INDEX_URL= python -m pip install --index-url https://pypi.org/simple uv==0.13.13
export UV_CACHE_DIR="$HOME/kevin/cache/sam3d_uv"
export UV_INDEX_URL=https://pypi.org/simple UV_EXTRA_INDEX_URL="$PIP_EXTRA_INDEX_URL"
# Match upstream pip's candidate selection across the same public indexes.
export UV_INDEX_STRATEGY=unsafe-best-match
export UV_CONCURRENT_DOWNLOADS=2 UV_CONCURRENT_BUILDS=1 UV_CONCURRENT_INSTALLS=1
export RAYON_NUM_THREADS=1
export PIP_FIND_LINKS="https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.5.1_cu121.html"
export UV_FIND_LINKS="$PIP_FIND_LINKS"
# Resolve all upstream extras together, avoiding orphan UI dependencies from
# a newer temporary Gradio install followed by the pinned inference downgrade.
uv --config-file "$setup_dir/sam3d_uv.toml" pip install --python "$prefix/bin/python" -e '.[dev,p3d,inference]'
./patching/hydra
# Keep the strict metadata audit visible. Current pinned upstream wheels have
# malformed internal tags; functional verification is a separate explicit step.
python -m pip check
LIDRA_SKIP_INIT=true WARP_CACHE_PATH="$HOME/kevin/cache/demo_warp" python -c 'import torch, pytorch3d, kaolin, sam3d_objects; print("SAM3D_IMPORTS_OK", torch.__version__, torch.version.cuda)'
python -m pip freeze > "$prefix/sam3d_pip_freeze.txt"
printf 'SAM3D_SETUP_COMPLETE\n'
