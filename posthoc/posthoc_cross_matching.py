"""Cross-session matching for the post-hoc baselines, done exactly as in an Ours run: colmap_matcher.run_hybrid (the
VPR pair selection on the same D.npy, the learned features and matcher on the selected pairs, then
`colmap geometric_verifier`) on a database merged from independent per-session runs. The options are read from the
Ours run's report, so the evidence is the same; only the database it is computed on differs.

Runs in the VSLAM-LAB fork's colmap environment (called by posthoc_same_evidence.py):
  pixi run --manifest-path baselines/VSLAM_LAB/pixi.toml -e colmap python posthoc/posthoc_cross_matching.py --database <merged.db>
      --sequence_path <benchmark>/<DATASET>/<sequence> --rgb_csv <ours run>/rgb_exp.csv --run_report <ours report>
"""
import argparse
import sys
from pathlib import Path

import yaml

PORT = Path(__file__).resolve().parents[1] / "baselines" / "VSLAM_LAB"  # same as paths.PORT
sys.path.insert(0, str(PORT / "Baselines" / "colmap"))
from colmap_matcher import run_hybrid  # noqa: E402
from colmap_utilities import detect_gpus, load_settings, rgb_path_from_csv  # noqa: E402

SETTINGS_YAML = PORT / "Baselines" / "colmap" / "vslamlab_colmap_settings.yaml"


def sequence_file(path: str, sequence_path: Path) -> str:   
    """Make a file path from the run report usable on this machine. Relative paths are returned unchanged (run_hybrid
    looks them up in the sequence folder). An absolute path that doesn't exist here, e.g. from a run made on another
    machine, is cut down to the part after the sequence folder, so that /home/.../SESOKO/sskall-full/vpr-lab/D.npy 
    becomes vpr-lab/D.npy and is found in this machine's sequence folder."""
    p = Path(path)
    if not path or not p.is_absolute() or p.exists():
        return path
    if sequence_path.name not in p.parts:
        raise SystemExit(f"{path} does not exist and is not inside a folder named {sequence_path.name}")
    i = len(p.parts) - 1 - p.parts[::-1].index(sequence_path.name)
    relative = str(Path(*p.parts[i + 1:]))
    print(f"    {path} not found here: using {sequence_path / relative}")
    return relative


def hybrid_options(report: dict, sequence_path: Path) -> dict:
    """run_hybrid's options from an Ours run report (the same keys vslamlab_colmap.py passes). The VPR matrix and
    its row csv may be absolute or relative to the sequence folder (sequence_file)."""
    config = report["configuration"]
    features, vpr = config["hybrid_features"], config.get("vpr")
    profile = config["geometric_verification"]["method"].split("profile: ")[-1].rstrip(")")
    return {"hybrid_features": features["extractor"], "hybrid_matching": features["matcher"],
            "pair_selection": "vpr" if vpr else "cross_session",
            # the csv the matrix rows follow: rgb.csv, or the one the report names (imported earlier runs)
            "vpr_matrix": sequence_file(vpr["matrix"], sequence_path) if vpr else "",
            "vpr_rgb_csv": sequence_file((vpr or {}).get("rgb_csv", "rgb.csv"), sequence_path),
            "vpr_threshold": vpr["threshold"] if vpr else 0.5,
            "lg_min_matches": features["keep_pair_if_hybrid_matches_more_than"],
            "min_matches": features["drop_pair_if_total_matches_below"],
            "verification": profile, "random_seed": config["mapper"]["random_seed"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--database", type=Path, required=True, help="merged database (SIFT features + raw matches)")
    parser.add_argument("--sequence_path", type=Path, required=True, help="the joint sequence's benchmark folder")
    parser.add_argument("--rgb_csv", type=Path, required=True, help="the Ours run's rgb_exp.csv")
    parser.add_argument("--run_report", type=Path, required=True, help="the Ours run's 00000_run_report.yaml")
    parser.add_argument("--camera_name", default="rgb_0")
    args = parser.parse_args()

    hybrid = hybrid_options(yaml.safe_load(args.run_report.read_text()), args.sequence_path)
    _, num_threads = detect_gpus(1)
    # The frame folder the Ours run used (rgb_0, or refrax_0 for refraction-corrected frames), as vslamlab_colmap.py
    rgb_path = rgb_path_from_csv(args.sequence_path, args.rgb_csv, args.camera_name)
    run_hybrid(args.database, args.sequence_path, rgb_path, args.rgb_csv,
               args.camera_name, num_threads, hybrid, load_settings(SETTINGS_YAML))


if __name__ == "__main__":
    main()
