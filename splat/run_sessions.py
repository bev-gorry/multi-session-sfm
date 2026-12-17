"""Train, mesh and score one Fast-PGSR model per session and init (datasets from split_sessions.py), then render every
session model from every session's cameras (render_cross.py). Each stage is skipped when its output exists, so a
stopped run can be resumed by calling it again.

Fast-PGSR runs in its own pixi env (config fastgs_root), from its repo root because train.py copies its source files
by relative path. Per dataset, --position_lr_init/final, --multi_view_max_dis, --max_depth and --voxel_size come from
scene.yaml's suggestions unless the config's overrides set them.

usage (repo root): pixi run -e lightglue python -m splat.run_sessions --config splat/configs/<exp>.yaml
                   [--sequence sskall-s05] [--stages train mesh metrics cross] [--inits pruned] [--sessions ssk16]
"""
import argparse
import subprocess
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repository root
from splat.common import load_config, output_folder  # noqa: E402

STAGES = ("train", "mesh", "metrics", "cross")
RENDER_CROSS = Path(__file__).resolve().parent / "render_cross.py"


def fastgs(cfg: dict, script, *args) -> None:
    """Run a Python script in Fast-PGSR's pixi env from its repo root."""
    cmd = ["pixi", "run", "--manifest-path", str(cfg["fastgs_root"] / "pixi.toml"), "python", str(script),
           *map(str, args)]
    print("\n$ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=cfg["fastgs_root"])


def setting(cfg: dict, stats: dict, key: str):
    """Config override if given, else the dataset's suggestion."""
    return cfg["overrides"].get(key, stats["suggested"][key])


def trained(model: Path) -> bool:
    return any((model / "point_cloud").glob("iteration_*/point_cloud.ply"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sequence", help="override the config's sequence")
    parser.add_argument("--stages", nargs="+", choices=STAGES, default=list(STAGES))
    parser.add_argument("--inits", nargs="+", help="subset of the config's inits")
    parser.add_argument("--sessions", nargs="+", help="subset of the sessions (default: all)")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.sequence:
        cfg["sequence"] = args.sequence
    out = output_folder(cfg)
    summary = yaml.safe_load((out / "split_summary.yaml").read_text())
    sessions = args.sessions or sorted(summary["sessions"])
    inits = args.inits or cfg["inits"]

    for init in inits:
        for s in sessions:
            data, model = out / init / s, out / "models" / init / s
            stats = yaml.safe_load((data / "scene.yaml").read_text())

            if "train" in args.stages and not trained(model):
                fastgs(cfg, "train.py", "-s", data, "-m", model, *cfg["train_args"],
                       "--position_lr_init", setting(cfg, stats, "position_lr_init"),
                       "--position_lr_final", setting(cfg, stats, "position_lr_final"),
                       "--multi_view_max_dis", setting(cfg, stats, "multi_view_max_dis"))

            if "mesh" in args.stages and not (model / "mesh" / "tsdf_fusion_post.ply").exists():
                fastgs(cfg, "render.py", "-m", model, *cfg["render_args"],
                       "--max_depth", setting(cfg, stats, "max_depth"),
                       "--voxel_size", setting(cfg, stats, "voxel_size"))

            # metrics.py scores test/ renders, which render.py writes only when trained with --eval
            if "metrics" in args.stages and (model / "test").exists() and not (model / "results.json").exists():
                fastgs(cfg, "metrics.py", "-m", model)

        if "cross" in args.stages:
            fastgs(cfg, RENDER_CROSS, "--fastgs_root", cfg["fastgs_root"], "--data", out / init,
                   "--models", out / "models" / init, "--output", out / "cross" / init, "--sessions", *sessions)


if __name__ == "__main__":
    main()
