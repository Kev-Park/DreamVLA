#!/usr/bin/env bash
# Run inside the approved Kimodo environment on the host containing the paired evidence.
# A study is append-only. Each worker runs a disjoint clip list in a fresh folder.
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=-1
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LP_NUM_THREADS=1
cd "$HOME/kevin/wt/demo-reconstruction/cluster"
study="${1:?supply an output name}"
[[ "$study" =~ ^[[:alnum:]_-]+$ ]]
shift
if (( $# == 0 )); then set -- 1 2 3 4 5 6; fi
py="$HOME/kevin/envs/kimodo/bin/python"
for n in "$@"; do
  [[ "$n" =~ ^[1-6]$ ]]
  clip="clip0$n"
  "$py" -u review_world_motion.py "$study" "$clip" "${REPAIR_MODE:-contact_ik}" "${SEED_STUDY:-}"
  "$py" -u audit_world_interaction.py "$study" "$clip"
done
echo REVIEW_COMPLETE "$study" "$@"
