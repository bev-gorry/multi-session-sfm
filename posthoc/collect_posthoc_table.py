"""Post-hoc runs: every row of each posthoc*/summary.yaml (written by posthoc_same_evidence.py and
posthoc_registration.py), one line per post-hoc folder, plus the COLMAP column (SIFT only) from the sequence's
ablation_metrics_<sequence>.csv (collect_ablation_metrics.py).

Folders: posthoc (the reported one) and posthoc_r0, posthoc_r1, ... (repeats, to pick the median by sim3_ba).
Cells are "median RPE (n)"; "-" = not run. Also writes the table as CSV.

--points adds a second table with each method's 3D points: all, shared by >= 2 sessions and seen in all 3 (with
shares). Rigid post-hoc alignments (Sim(3), ICP, BUFFER-X) only move independently built sessions, so they share no
points by construction; Sim(3) + BA re-triangulates the cross-session matches and Ours builds them jointly.

Also used to pick which repeat is reported: the median by sim3_ba.

usage (repo root): pixi run -e lightglue python posthoc/collect_posthoc_table.py <run folder> [<run folder> ...]
                       [--points] [--out table2.csv]
  <run folder> = <VSLAM-LAB-Evaluation>/<exp>/<DATASET>/<sequence> of an Ours run
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repository root
from eval.collect_ablation_metrics import image_sessions, multi_session_points  # noqa: E402

COLUMNS = {"colmap": "COLMAP", "icp": "ICP", "buffer": "BUFFER-X", "sim3": "Sim(3)", "sim3_ba": "Sim(3) + BA",
           "ours": "Ours", "icp_sim3init": "(ICP from Sim(3))"}


def colmap_row(run: Path):
    """COLMAP (SIFT only) of this sequence from the ablation CSV next to the experiments, or None."""
    sequence = run.name
    csv = run.parents[2] / f"ablation_metrics_{sequence}.csv"
    if not csv.exists():
        return None
    table = pd.read_csv(csv)
    rows = table[table["exp"].str.endswith(("sift_only", "_colmap"))]
    return rows.iloc[0] if len(rows) else None


def model_folder(run: Path, folder: Path, key: str) -> Path:
    """The text model behind a Table II cell (Ours: the joint run; the rest: that post-hoc row)."""
    return run / "colmap_00000" if key == "ours" else folder / key


def points_cell(total, two, three) -> str:
    if not total:
        return "-"
    return f"{total / 1000:.1f}k / {two / 1000:.1f}k ({100 * two / total:.1f}%) / {three / 1000:.1f}k ({100 * three / total:.1f}%)"


def cell(rpe, n, clicks):
    return "-" if rpe is None or pd.isna(rpe) else f"{rpe:.2f} ({int(n)}/{int(clicks)})"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--points", action="store_true", help="also count each method's 3D points (reads the models)")
    parser.add_argument("--out", type=Path, default=None, help="CSV path (default: none)")
    args = parser.parse_args()

    lines, point_lines = [], []
    for run in args.runs:
        colmap = colmap_row(run)
        for folder in sorted(run.glob("posthoc*")):
            summary_path = folder / "summary.yaml"
            if not folder.is_dir() or not summary_path.exists():
                continue
            rows = yaml.safe_load(summary_path.read_text())["rows"]
            line = {"sequence": run.name, "folder": folder.name}
            for key, name in COLUMNS.items():
                if key == "colmap":
                    line[name] = "-" if colmap is None else cell(colmap["rpe_median_px"], colmap["n_scored"],
                                                                 colmap["n_clicks"])
                else:
                    r = rows.get(key) or {}
                    line[name] = cell(r.get("rpe_median_px"), r.get("n_scored"), r.get("n_clicks"))
            lines.append(line)
            if args.points:
                pline = {"sequence": run.name, "folder": folder.name}
                for key, name in COLUMNS.items():
                    if key == "colmap":
                        pline[name] = "-" if colmap is None or "points_3d" not in colmap else points_cell(
                            colmap["points_3d"], colmap["points_2plus_sessions"], colmap["points_3_sessions"])
                        continue
                    model = model_folder(run, folder, key)
                    if not (model / "points3D.txt").exists():
                        pline[name] = "-"
                        continue
                    pline[name] = points_cell(*multi_session_points(model, image_sessions(model, run / "rgb_exp.csv")))
                point_lines.append(pline)

    table = pd.DataFrame(lines)
    pd.set_option("display.width", 220)
    print(table.to_string(index=False) if len(table) else "no posthoc*/summary.yaml found")
    if point_lines:
        print("\n3D points per method: all / shared by >= 2 sessions / in all 3 sessions")
        print(pd.DataFrame(point_lines).to_string(index=False))
    if args.out:
        table.to_csv(args.out, index=False)
        print(f"-> {args.out}")
        if point_lines:
            points_out = args.out.with_name(args.out.stem + "_points.csv")
            pd.DataFrame(point_lines).to_csv(points_out, index=False)
            print(f"-> {points_out}")


if __name__ == "__main__":
    main()
