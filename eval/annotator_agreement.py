"""Inter-annotator consistency: the same query points (uv_clicked) re-clicked in the other image by several annotators 
(eval/reclick_eval_points.py; returned csvs copied to reprojection/<DATASET>/<sequence>/annotator_<ID>/).

  1. agreement   per pair of annotators: distance between their clicks of the same point (annotation pixels), median
                 and 90th percentile per year pair and overall; the noise floor of the manual ground truth
  2. RPE         every given model scored on each annotator's clicks (median RPE, n), and whether the ranking of the
                 models is the same for every annotator

The original annotation (the sequence folder itself) is annotator "A". Points an annotator marked as not identifiable
(NaN) are left out of that annotator's agreement and scores.

usage (repo root): pixi run -e lightglue python eval/annotator_agreement.py --sequence_dir reprojection/SESOKO/sskall-s05 [--annotators B C]
           [--models "Ours=<colmap text model>" "COLMAP=<...>" ...] [--out <csv>]
"""
import sys
import json
import argparse
import itertools

import numpy as np
import pandas as pd

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repository root
from eval.evaluate_rpe import read_model, score_clicks  # noqa: E402


def clicks(folder: Path) -> dict[tuple[str, str, str, int], np.ndarray]:
    """(csv name, img0, img1, point index) -> clicked database point, for every annotated point of a folder."""
    out = {}
    for csv in sorted(folder.glob("evaluation_points_*.csv")):
        for row in pd.read_csv(csv).itertuples():
            if not isinstance(row.uv_groundtruth, str):
                continue
            for k, point in enumerate(json.loads(row.uv_groundtruth)):
                out[(csv.name, row.img0, row.img1, k)] = np.array(point, dtype=float)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sequence_dir", type=Path, required=True, help="reprojection/<DATASET>/<sequence>")
    parser.add_argument("--annotators", nargs="*", default=None,
                        help="annotator IDs (annotator_<ID>/ subfolders; default: all present)")
    parser.add_argument("--models", nargs="*", default=[], help="label=<COLMAP text model folder> to score")
    parser.add_argument("--out", type=Path, default=None, help="optional csv of the per-annotator scores")
    args = parser.parse_args()

    ids = args.annotators or sorted(p.name.removeprefix("annotator_") for p in args.sequence_dir.glob("annotator_*"))
    folders = {"A": args.sequence_dir, **{i: args.sequence_dir / f"annotator_{i}" for i in ids}}
    points = {a: clicks(f) for a, f in folders.items()}
    for a, p in points.items():
        identified = sum(np.all(np.isfinite(v)) for v in p.values())
        print(f"annotator {a}: {identified} of {len(p)} points identified")

    print("\nagreement (distance between two annotators' clicks of the same point, annotation pixels)")
    for a, b in itertools.combinations(points, 2):
        shared = [k for k in points[a] if k in points[b] and np.all(np.isfinite(points[a][k])) and np.all(np.isfinite(points[b][k]))]
        d = np.array([np.linalg.norm(points[a][k] - points[b][k]) for k in shared])
        if d.size == 0:
            continue
        per_file = "  ".join(f"{name.removeprefix('evaluation_points_').removesuffix('.csv')} "
                             f"{np.median([x for k, x in zip(shared, d) if k[0] == name]):.2f}"
                             for name in sorted({k[0] for k in shared}))
        print(f"  {a}-{b}: n {d.size}  median {np.median(d):.2f} px  90% {np.percentile(d, 90):.2f} px  "
              f"within 1/2/3 px {np.mean(d < 1) * 100:.0f}/{np.mean(d < 2) * 100:.0f}/{np.mean(d < 3) * 100:.0f}%   ({per_file})")

    if not args.models:
        return
    print("\nmedian RPE (px) and n per annotator")
    rows = []
    models = {label: read_model(path) for label, path in (m.split("=", 1) for m in args.models)}
    for a, folder in folders.items():
        csvs = [str(c) for c in sorted(folder.glob("evaluation_points_*.csv"))]
        for label, model in models.items():
            errors, _, total, _ = score_clicks(model, csvs)
            rows.append({"annotator": a, "model": label, "rpe_median_px": float(np.median(errors)) if errors.size else None,
                         "n": int(errors.size), "total": total})
    table = pd.DataFrame(rows)
    for a, group in table.groupby("annotator", sort=False):
        ranking = " < ".join(group.dropna(subset=["rpe_median_px"]).sort_values("rpe_median_px")["model"])
        cells = "  ".join(f"{r.model} {r.rpe_median_px:.2f} (n {r.n}/{r.total})" if r.rpe_median_px is not None
                          else f"{r.model} - (n 0/{r.total})" for r in group.itertuples())
        print(f"  {a}: {cells}\n     ranking: {ranking}")
    if args.out:
        table.to_csv(args.out, index=False)
        print(f"written {args.out}")


if __name__ == "__main__":
    main()
