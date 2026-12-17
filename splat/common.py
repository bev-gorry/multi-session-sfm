"""Shared helpers for the per-session splatting scripts: config loading and folder resolution.

Folder layout of one experiment (OUT = <VSLAMLAB_EVALUATION>/<output_experiment>/<DATASET>/<sequence>):
  OUT/images/<session>/            undistorted PNGs, shared by every init
  OUT/<init>/<session>/            Fast-PGSR dataset: images -> ../../images/<session>, sparse/0, scene.yaml
  OUT/retri/work/                  decoupled database and COLMAP triangulation folders
  OUT/models/<init>/<session>/     trained Fast-PGSR model
  OUT/cross/<init>/                cross-session renders, metrics and splats
"""
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repository root
from experiments import DATASET, ours  # noqa: E402
from paths import VSLAMLAB_EVALUATION  # noqa: E402

INITS = ("pruned", "retri")


def load_config(path: Path) -> dict:
    """The experiment config, with fastgs_root expanded and inits checked."""
    cfg = yaml.safe_load(Path(path).read_text())
    cfg["fastgs_root"] = Path(cfg["fastgs_root"]).expanduser().resolve()
    unknown = set(cfg["inits"]) - set(INITS)
    if unknown:
        raise ValueError(f"unknown inits {unknown}, expected a subset of {INITS}")
    cfg.setdefault("train_args", [])
    cfg.setdefault("render_args", [])
    cfg.setdefault("overrides", {})
    return cfg


def source_run(cfg: dict) -> Path:
    """The joint reconstruction the sessions are split from: the Ours run of the sequence."""
    seq = cfg["sequence"]
    return Path(VSLAMLAB_EVALUATION) / ours(seq) / DATASET[seq] / seq


def output_folder(cfg: dict) -> Path:
    seq = cfg["sequence"]
    return Path(VSLAMLAB_EVALUATION) / cfg["output_experiment"] / DATASET[seq] / seq
