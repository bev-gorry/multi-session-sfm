"""Repository paths shared by every script.

ROOT  this repository
PORT  the VSLAM-LAB fork that runs the reconstructions (baselines/VSLAM_LAB, branch `main`)
VSLAMLAB_BENCHMARK / VSLAMLAB_EVALUATION  the dataset and results folders, read from the fork's path_constants.py so
both repositories always agree (set them there with `pixi run set-benchmark-path` / `set-evaluation-path` in the fork)

Scripts in eval/ and posthoc/ put ROOT on sys.path and then `from paths import ...`.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PORT = ROOT / "baselines" / "VSLAM_LAB"

# appended, not prepended: the fork's own utilities.py must not shadow this repository's utilities.py
if str(PORT) not in sys.path:
    sys.path.append(str(PORT))
try:
    from path_constants import VSLAMLAB_BENCHMARK, VSLAMLAB_EVALUATION  # noqa: E402,F401
except ImportError as exc:
    raise ImportError(f"no path_constants.py in {PORT}: fetch the VSLAM-LAB fork submodule first "
                      "(git submodule update --init --recursive), see README.md, Setup") from exc


def run_model(run: Path) -> Path:
    """The evaluated COLMAP model of a run folder (<VSLAMLAB_EVALUATION>/<exp>/<DATASET>/<sequence>): the model written
    in colmap_00000/ itself (the fork's runs), else sub-model colmap_00000/0 (earlier runs)."""
    model = Path(run) / "colmap_00000"
    for ext in (".txt", ".bin"):
        if (model / f"cameras{ext}").exists():
            return model
    return model / "0"


def run_images(run: Path) -> Path:
    """The image folder of a run folder's sequence: <VSLAMLAB_BENCHMARK>/<DATASET>/<sequence>/rgb_0."""
    run = Path(run)
    return Path(VSLAMLAB_BENCHMARK) / run.parent.name / run.name / "rgb_0"
