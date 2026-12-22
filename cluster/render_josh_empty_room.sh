#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$HOME/kevin/wt/demo-reconstruction/cluster"
for i in 3 5 1 4 6 2; do
  path="$HOME/kevin/eval_videos/$1/cache/clip0$i"
  if [ ! -s "$path/cameras.json" ]; then
    "$HOME/kevin/envs/sam3d_objects/bin/python" -u render_josh_empty_room.py "$1" "$i"
  fi
done
echo ROOM_PASS_COMPLETE
