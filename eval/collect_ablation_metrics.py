"""Every candidate metric of the ablation runs in one CSV, one row per run, for the metric-selection pilot and for filling the tables.

Per run (<VSLAM-LAB-Evaluation>/<exp>/<DATASET>/<sequence>/):
  00000_run_report.yaml         configuration, registration, pairs, runtime, peak memory
  colmap_00000/hybrid_matcher_stats.json   learned matches written (hybrid runs only)
  colmap_00000/*.txt            the evaluated model: reprojection error of the annotated clicks (evaluate_rpe.score_clicks,
                                annotation x rescaled to the image width) with the feature-agnostic neighbourhood lookup
                                (rpe_*, n_scored; --radius px) and, for comparison, the old keypoint lookup (rpe_keypoint_*,
                                n_keypoint; nearest keypoint within 1 px), and the 3D points in total, seen in >= 2
                                sessions and in all 3, with shares of the total (sessions from the sequence's rgb.csv)

Runs are found by experiment name prefix (every <evaluation>/<prefix>*/<DATASET>/<sequence> with a run report); one
call writes the whole csv, so list every experiment the sequence's rows need. Rows are named by experiment folder.

usage (repo root): pixi run -e lightglue python eval/collect_ablation_metrics.py <prefix> [<prefix> ...] \
    [--dataset SESOKO] [--sequence sskall-s05] [--evaluation <dir>] [--out metrics.csv]
  e.g. the ablation sequence: exp_sesoko-subsets_ours exp_sesoko-subsets_colmap exp_ablation-features_ exp_ablation-vpr_
       a subset (s01-s04): exp_sesoko-subsets_ours exp_sesoko-subsets_colmap --sequence sskall-s01
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repository root
from paths import ROOT, VSLAMLAB_BENCHMARK, VSLAMLAB_EVALUATION  # noqa: E402

from eval.evaluate_rpe import read_model, score_clicks  # noqa: E402


def image_sessions(model: Path, rgb_csv: Path) -> dict[int, str]:
    """COLMAP image id -> session name (rgb.csv's sequence_name of the image file)."""
    session_of = {Path(p).name: s for p, s in pd.read_csv(rgb_csv)[["path_rgb_0", "sequence_name"]].values}
    lines = [line for line in open(model / "images.txt") if not line.startswith("#")]
    return {int(t[0]): session_of[os.path.basename(t[9])] for t in (lines[i].split() for i in range(0, len(lines), 2)) if t}


def multi_session_points(model: Path, sessions: dict[int, str]) -> tuple[int, int, int]:
    """(all 3D points, points seen in >= 2 sessions, in >= 3 sessions). A point's track lists the images that observe it
    as (IMAGE_ID, POINT2D_IDX) pairs; it is seen in as many sessions as its images come from."""
    spans = []
    for line in open(model / "points3D.txt"):
        if line.startswith("#") or not line.strip():
            continue
        image_ids = line.split()[8::2]
        spans.append(len({sessions[int(i)] for i in image_ids}))
    spans = np.array(spans)
    return len(spans), int((spans >= 2).sum()), int((spans >= 3).sum())


def collect(exp_folder: Path, rgb_csv: Path, csvs: list[Path], radius: float) -> dict:
    report = yaml.safe_load((exp_folder / "00000_run_report.yaml").read_text())
    config, results, runtime = report["configuration"], report["results"], report["runtime_s"]
    hybrid = config.get("hybrid_features", {})
    # named by folder, not report["experiment"]["name"]: copied runs (the filtered *_ours-filtered copies) keep the original's name
    row = {"exp": exp_folder.parent.parent.name,
           "features": hybrid.get("extractor", "-"), "matcher": hybrid.get("matcher", "-"),
           "vpr_threshold": config.get("vpr", {}).get("threshold"), "seed": config["mapper"]["random_seed"]}

    per_session = list(report["input"]["images_per_session"].values())
    cross_session_pairs = sum(a * b for i, a in enumerate(per_session) for b in per_session[i + 1:])
    pairs = results["pairs"]
    row.update(candidate_pairs=pairs.get("hybrid_candidate_pairs"), cross_session_pairs_total=cross_session_pairs,
               hybrid_pairs_kept=pairs.get("hybrid_pairs_kept"),
               verified_cross_session_pairs=pairs["verified_cross_session_pairs"],
               verified_cross_session_inlier_matches=pairs["verified_cross_session_inlier_matches"])
    if row["candidate_pairs"] is not None:
        row["candidate_pct"] = round(100 * row["candidate_pairs"] / cross_session_pairs, 2)
    stats = exp_folder / "colmap_00000" / "hybrid_matcher_stats.json"
    if stats.exists():
        row["hybrid_matches_written"] = json.loads(stats.read_text()).get("hybrid_matches_written")

    steps = runtime.get("key_steps", {})
    hybrid_steps = steps.get("hybrid_matcher", {})
    row.update(time_colmap_s=runtime["total_colmap_pipeline"], time_hybrid_s=hybrid_steps.get("total"),
               time_hybrid_extraction_s=hybrid_steps.get("feature_extraction"),
               time_hybrid_matching_s=hybrid_steps.get("matching"),
               time_vpr_s=runtime.get("vpr_matrix_computed_before_run"),
               time_total_with_vpr_s=runtime.get("total_including_vpr"),
               peak_ram_gb=report["peak_memory_gb"]["overall"]["ram"],
               peak_gpu_gb=report["peak_memory_gb"]["overall"]["gpu"])

    registration = results["registration"]
    if not isinstance(registration, dict):  # the run failed before a model was exported
        return {**row, "status": str(registration)}
    row.update(status="ok", registered=registration["registered_images"], input_images=registration["input_images"],
               coverage_pct=registration["coverage_percent"], sub_models=registration["sub_models"])

    # counted on the evaluated model (the largest sub-model), so the shares below are of the same total
    model = exp_folder / "colmap_00000"
    if not (model / "points3D.txt").exists():  # e.g. a re-map that failed after moving the old model aside
        return {**row, "status": "no model"}
    total, two, three = multi_session_points(model, image_sessions(model, rgb_csv))
    row.update(points_3d=total, points_2plus_sessions=two, points_3_sessions=three,
               points_2plus_pct=round(100 * two / total, 2) if total else None,
               points_3_pct=round(100 * three / total, 2) if total else None)
    loaded = read_model(str(model))
    csvs = [str(c) for c in csvs]
    errors, _, clicks, _ = score_clicks(loaded, csvs, "neighbourhood", radius)
    keypoint_errors, _, _, _ = score_clicks(loaded, csvs, "nearest", 1.0)
    row.update(rpe_median_px=median(errors), rpe_mean_px=round(float(errors.mean()), 3) if errors.size else None,
               n_scored=int(errors.size), n_clicks=clicks,
               rpe_keypoint_median_px=median(keypoint_errors), n_keypoint=int(keypoint_errors.size))
    return row


def median(errors):
    return round(float(np.median(errors)), 3) if errors.size else None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("prefixes", nargs="+", help="experiment name prefixes, e.g. exp_sesoko-subsets_ours exp_ablation-vpr_")
    parser.add_argument("--dataset", default="SESOKO")
    parser.add_argument("--sequence", default="sskall-s05")
    parser.add_argument("--radius", type=float, default=None,
                        help="px, neighbourhood radius for the clicks (default: evaluate_rpe.RADIUS_FRACTION of the image width)")
    parser.add_argument("--evaluation", type=Path, default=Path(VSLAMLAB_EVALUATION), help="folder holding the runs "
                        "(default: VSLAMLAB_EVALUATION of the fork's path_constants.py)")
    parser.add_argument("--out", default=None, help="CSV path (default: <evaluation>/ablation_metrics_<sequence>.csv)")
    args = parser.parse_args()

    csvs = sorted((ROOT / "reprojection" / args.dataset / args.sequence).glob("evaluation_points_*.csv"))
    if not csvs:
        print(f"WARNING: no annotations in reprojection/{args.dataset}/{args.sequence}: reprojection error not computed")
    rgb_csv = VSLAMLAB_BENCHMARK / args.dataset / args.sequence / "rgb.csv"
    # a set: overlapping prefixes (exp_sesoko-full_ours also matches exp_sesoko-full_ours-filtered) give one row per run
    exp_folders = sorted({p / args.dataset / args.sequence for prefix in args.prefixes
                          for p in args.evaluation.glob(f"{prefix}*")})
    rows = []
    for exp_folder in tqdm(exp_folders, desc="runs"):
        if not (exp_folder / "00000_run_report.yaml").exists():
            tqdm.write(f"skipped (no run report): {exp_folder}")
            continue
        rows.append(collect(exp_folder, rgb_csv, csvs, args.radius))

    table = pd.DataFrame(rows)
    out = Path(args.out) if args.out else args.evaluation / f"ablation_metrics_{args.sequence}.csv"
    table.to_csv(out, index=False)
    shown = [c for c in ("exp", "status", "rpe_median_px", "n_scored", "rpe_keypoint_median_px", "n_keypoint",
                         "points_3d", "points_2plus_sessions", "points_3_sessions", "coverage_pct", "time_colmap_s")
             if c in table]
    pd.set_option("display.width", 200)
    print(table[shown].to_string(index=False))
    print(f"\n{len(table)} runs, {len(table.columns)} columns -> {out}")


if __name__ == "__main__":
    main()
