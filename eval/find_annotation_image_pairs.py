### Reads a distance matrix and a csv file of image paths (the same csv file used to compute D.npy)
### and selects a few image pairs from each sequence pair that are far apart in the matrix (to avoid 
### redundancy) and below a distance threshold. Writes out evaluation_points_*.csv files for each 
### sequence pair, which can be used to select points for reprojection evaluation (eval/select_eval_points.py).
### The matrix is the sequence's VPR matrix (the fork's `pixi run vpr <dataset> <sequence>`), its rows in the order of
### the csv; the threshold applies to the matrix values as stored.
### usage (repo root): pixi run -e lightglue python eval/find_annotation_image_pairs.py <DATASET> <sequence>
###     [--vpr <D.npy>] [--rgb_csv <csv>] [--out <dir>] [--threshold 0.45] [--n_per_pair 4] [--overwrite]
###   defaults: <VSLAMLAB_BENCHMARK>/<DATASET>/<sequence>/vpr-lab/D.npy and rgb.csv -> reprojection/<DATASET>/<sequence>/


import sys
import argparse

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repository root
from paths import ROOT, VSLAMLAB_BENCHMARK  # noqa: E402

parser = argparse.ArgumentParser(description="Choose cross-session image pairs to annotate from a VPR matrix.")
parser.add_argument("dataset", help="e.g. SESOKO, EIFFEL-TOWER")
parser.add_argument("sequence", help="combined sequence, e.g. sskall-s05, effall-full")
parser.add_argument("--vpr", type=Path, default=None, help="VPR distance matrix (default: <sequence>/vpr-lab/D.npy)")
parser.add_argument("--rgb_csv", type=Path, default=None, help="csv whose rows are the matrix rows (default: <sequence>/rgb.csv)")
parser.add_argument("--out", type=Path, default=None, help="output folder (default: reprojection/<DATASET>/<sequence>)")
parser.add_argument("--threshold", type=float, default=0.45, help="keep pairs with a distance below this")
parser.add_argument("--n_per_pair", type=int, default=4, help="image pairs per pair of sessions")
parser.add_argument("--overwrite", action="store_true", help="replace existing evaluation_points_*.csv (and their clicks)")
args = parser.parse_args()

sequence_dir = Path(VSLAMLAB_BENCHMARK) / args.dataset / args.sequence
vpr_path = args.vpr or sequence_dir / "vpr-lab" / "D.npy"
rgb_csv = args.rgb_csv or sequence_dir / "rgb.csv"
matrix = np.load(vpr_path)
df = pd.read_csv(rgb_csv)
if matrix.shape[0] != len(df):
    sys.exit(f"{vpr_path} has {matrix.shape[0]} rows but {rgb_csv} has {len(df)}: give the csv the matrix was computed on")

DIST_THRESHOLD = args.threshold
N_PER_PAIR = args.n_per_pair
OUT_DIR = args.out or ROOT / "reprojection" / args.dataset / args.sequence  # where the evaluation_points_*.csv files go
OUT_DIR.mkdir(parents=True, exist_ok=True)

yellow_text = "\033[93m"
reset_text = "\033[0m"
print(f"{yellow_text}DISTANCE MATRIX PATH: {vpr_path}{reset_text}")
print(f"{yellow_text}RGB.CSV PATH: {rgb_csv}{reset_text}")
print(f"{yellow_text}OUTPUT DIRECTORY: {OUT_DIR}{reset_text}")

# map sequence name -> year, e.g. 'eff16' -> '2016'
def seq_to_year(seq_name):
    return "20" + "".join(filter(str.isdigit, seq_name))

seq_names = df["sequence_name"].unique().tolist()
seq_sizes = [(df["sequence_name"] == s).sum() for s in seq_names]
offsets = dict(zip(seq_names, np.concatenate(([0], np.cumsum(seq_sizes)[:-1]))))
sizes = dict(zip(seq_names, seq_sizes))


def select_spread_matches(matrix, seq_a, seq_b, n=4, threshold=0.45):
    a0, b0 = offsets[seq_a], offsets[seq_b]
    block = matrix[a0:a0 + sizes[seq_a], b0:b0 + sizes[seq_b]]

    cand_i, cand_j = np.where(block < threshold)
    if len(cand_i) == 0:
        print(f"⚠️  No matches under {threshold} for {seq_a}-{seq_b} (lowest distance {block.min():.3f}; raise --threshold)")
        return []
    cand = np.stack([cand_i, cand_j], axis=1).astype(np.float64)
    dists = block[cand_i, cand_j]

    scale = np.array([sizes[seq_a], sizes[seq_b]], dtype=np.float64)
    cand_n = cand / scale

    selected = [int(np.argmin(dists))]
    while len(selected) < min(n, len(cand)):
        sel_pts = cand_n[selected]
        d_to_sel = np.linalg.norm(cand_n[:, None] - sel_pts[None], axis=-1).min(axis=1)
        d_to_sel[selected] = -1
        selected.append(int(np.argmax(d_to_sel)))

    out = []
    for s in selected:
        i, j = int(cand[s, 0]), int(cand[s, 1])
        out.append({
            "seq_a": seq_a, "seq_b": seq_b,
            "i": i, "j": j, "gi": a0 + i, "gj": b0 + j,
            "img0": Path(df.iloc[a0 + i]["path_rgb_0"]).name,   # bare filename
            "img1": Path(df.iloc[b0 + j]["path_rgb_0"]).name,
            "dist": float(block[i, j]),
        })
    return out


pairs = [(seq_names[0], seq_names[1]),
         (seq_names[0], seq_names[2]),
         (seq_names[1], seq_names[2])]

all_matches = []
for sa, sb in pairs:
    year_a, year_b = seq_to_year(sa), seq_to_year(sb)
    out_csv = OUT_DIR / f"evaluation_points_{year_a}-{year_b}.csv"
    if out_csv.exists() and not args.overwrite:
        print(f"[SKIP] {out_csv} exists (it may hold clicks); --overwrite replaces it")
        continue
    matches = select_spread_matches(matrix, sa, sb, n=N_PER_PAIR, threshold=DIST_THRESHOLD)
    all_matches += matches

    # write evaluation_points_yearA-yearB.csv
    eval_df = pd.DataFrame({
        "img0": [m["img0"] for m in matches],
        "img1": [m["img1"] for m in matches],
        "uv_clicked": [""] * len(matches),
        "uv_groundtruth": [""] * len(matches),
    })
    eval_df.to_csv(out_csv, index=False)
    print(f"[💾] {out_csv}  ({len(matches)} pairs)")

for m in all_matches:
    print(f"{m['seq_a']}[{m['i']}] <-> {m['seq_b']}[{m['j']}]  d={m['dist']:.3f}   {m['img0']} <-> {m['img1']}")

# ---- plot matrix with selections ----
fig, ax = plt.subplots(figsize=(10, 10))
im = ax.imshow(matrix, cmap="viridis")
plt.colorbar(im, ax=ax, fraction=0.046, label="VPR distance")

bounds = np.cumsum(seq_sizes)
for b in bounds[:-1]:
    ax.axhline(b, color="white", lw=0.8, alpha=0.7)
    ax.axvline(b, color="white", lw=0.8, alpha=0.7)
centers = np.concatenate(([0], bounds[:-1])) + np.array(seq_sizes) / 2
ax.set_xticks(centers); ax.set_xticklabels(seq_names)
ax.set_yticks(centers); ax.set_yticklabels(seq_names)

colors = {pairs[0]: "red", pairs[1]: "orange", pairs[2]: "magenta"}
for m in all_matches:
    c = colors[(m["seq_a"], m["seq_b"])]
    ax.plot(m["gj"], m["gi"], "o", ms=10, mfc="none", mec=c, mew=2)
    ax.plot(m["gi"], m["gj"], "o", ms=10, mfc="none", mec=c, mew=2)

handles = [plt.Line2D([], [], marker="o", mfc="none", mec=c, ls="",
                      label=f"{seq_to_year(sa)}-{seq_to_year(sb)}")
           for (sa, sb), c in colors.items()]
ax.legend(handles=handles, loc="upper right")
ax.set_title(f"VPR matrix — selected matches (d < {DIST_THRESHOLD})")
plt.tight_layout()
plt.show()