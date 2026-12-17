#!/bin/bash
# Colour the evaluated model of every method on the Sesoko subsets s01-s05 by observing session (vis/color_pointcloud_sessions.py),
# for the qualitative point cloud figure. COLMAP, Ours, MapAnything: the top-level text model of colmap_00000 (model 0);
# ICP, BUFFER-X, Sim(3), Sim(3) + BA: <Ours run>/posthoc/<method>, with the Ours run's rgb_exp.csv.
# Output: $OUT/<sequence>/<method>/points.ply (and model/ for the COLMAP GUI).
# usage (repo root): bash vis/color_subsets_all_methods.sh [sskall-s01 ...]   (default: all five subsets)

set -uo pipefail                                   # no -e: a missing model is skipped, the loop carries on

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)    # repository root
cd "$ROOT"
# results folder: the fork's path_constants.py (via paths.py), the same one the Python scripts use
E=$(pixi run -e lightglue python -c "from paths import VSLAMLAB_EVALUATION as E; print(E)" 2>/dev/null || true)
[ -d "$E" ] || { echo "evaluation folder not found: '$E' (check VSLAMLAB_EVALUATION in baselines/VSLAM_LAB/path_constants.py)"; exit 1; }
OUT=$E/colored
SUBSETS=${@:-sskall-s01 sskall-s02 sskall-s03 sskall-s04 sskall-s05}


colour() {   # $1 model folder, $2 rgb csv, $3 output folder
  if [ ! -f $1/points3D.txt ]; then
    echo "skip (no model): $1"
    return
  fi
  pixi run -e lightglue python vis/color_pointcloud_sessions.py --model $1 --rgb_csv $2 --out $3 || echo "FAILED: $1"
}

for S in $SUBSETS; do
  O=$E/exp_sesoko-subsets_ours/SESOKO/$S
  C=$E/exp_sesoko-subsets_colmap/SESOKO/$S
  M=$E/exp_sesoko-subsets_mapanything/SESOKO/$S
  colour $O/colmap_00000 $O/rgb_exp.csv $OUT/$S/ours
  colour $C/colmap_00000 $C/rgb_exp.csv $OUT/$S/colmap
  colour $M/colmap_00000 $M/rgb_exp.csv $OUT/$S/mapanything
  for P in icp buffer sim3 sim3_ba; do
    colour $O/posthoc/$P $O/rgb_exp.csv $OUT/$S/$P
  done
done
