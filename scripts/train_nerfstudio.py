#!/usr/bin/env python3
"""Run Nerfstudio training (splatfacto by default) on a run's COLMAP model and its sequence's images.

usage (repo root): pixi run train-splatfacto "--run <run folder> [--dry-run] [nerfstudio options]"
               or: pixi run python -m scripts.train_nerfstudio --run <run folder> [...]
  <run folder> = <VSLAMLAB_EVALUATION>/<exp>/<DATASET>/<sequence>; data = <VSLAMLAB_BENCHMARK>/<DATASET>/<sequence>
  (images in rgb_0/), model = the run's colmap_00000. Needs the nerfstudio submodule (baselines/nerfstudio) set up.
"""

from __future__ import annotations

import argparse
import shlex
import subprocess
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repository root
from experiment import resolve_repo_path  # noqa: E402
from paths import ROOT as REPO_ROOT, run_images, run_model  # noqa: E402

NERFSTUDIO_MANIFEST = REPO_ROOT / "baselines" / "nerfstudio" / "pixi.toml"


def parse_args() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(description="Train a Nerfstudio model on a multi-session SFM output.")
    parser.add_argument("--run", type=Path, default=None, help="run folder <VSLAMLAB_EVALUATION>/<exp>/<DATASET>/<sequence>")
    parser.add_argument("--data", type=Path, default=None, help="Nerfstudio data directory. Defaults to the run's benchmark sequence.")
    parser.add_argument("--images-path", type=Path, default=Path("rgb_0"), help="Image directory relative to --data.")
    parser.add_argument("--colmap-path", type=Path, default=None, help="COLMAP model directory. Defaults to the run's colmap_00000.")
    parser.add_argument("--dataparser", default="colmap")
    parser.add_argument("--method", default="splatfacto")
    parser.add_argument("--vis", default="viewer")
    parser.add_argument("--dry-run", action="store_true", help="Print the command without running it.")
    return parser.parse_known_args()


def main() -> None:
    args, extra_args = parse_args()
    if args.run is None and (args.data is None or args.colmap_path is None):
        raise SystemExit("give --run <run folder>, or both --data and --colmap-path")
    run = resolve_repo_path(args.run) if args.run is not None else None
    data_dir = args.data if args.data is not None else run_images(run).parent
    colmap_dir = args.colmap_path if args.colmap_path is not None else run_model(run)

    nerfstudio_args = [
        "--vis",
        args.vis,
        *extra_args,
        args.dataparser,
        "--data",
        str(data_dir),
        "--images-path",
        str(args.images_path),
        "--colmap-path",
        str(colmap_dir),
    ]
    if args.method == "splatfacto":
        command = [
            "pixi",
            "run",
            "--manifest-path",
            str(NERFSTUDIO_MANIFEST),
            "train-splatfacto-colmap",
            shlex.join(nerfstudio_args),
        ]
    else:
        command = [
            "pixi",
            "run",
            "--manifest-path",
            str(NERFSTUDIO_MANIFEST),
            "ns-train",
            args.method,
            *nerfstudio_args,
        ]

    if args.dry_run:
        print(" ".join(command))
        return

    subprocess.run(command, cwd=REPO_ROOT / "baselines" / "nerfstudio", check=True)


if __name__ == "__main__":
    main()
