"""Render every session's Fast-PGSR model from every session's cameras. The models were trained on the joint poses, so
they share one world frame and no transform is applied.

For each target view (by default each session's held-out test views) and each session model:
  photometric  PSNR / SSIM against the target view's undistorted image. The diagonal (model session = camera session)
               is the usual test score; off-diagonal values mix real change with appearance change (water, light).
  geometric    for each pair of models, rendered depths compared where both are opaque: median relative difference
               and the fraction within 5%. Independent of appearance, so this is the alignment check (stable seafloor
               should agree; real structural change will not).

Outputs in --output: photometric.csv, geometric.csv, summary.yaml, grids/<camera session>_<view>.png (row 1: target
image and each model's render; row 2: each model's depth on a shared colour scale), and splats/<session>.ply plus
unified.ply (all Gaussians with a float `session` index) for vis/rerun_viewer.py --splat-dir or any splat viewer.

Runs in Fast-PGSR's pixi env (Python 3.8), so it only takes resolved paths; run_sessions.py calls it.
usage: pixi run --manifest-path <fastgs_root>/pixi.toml python <repo>/splat/render_cross.py --fastgs_root <root>
       --data <OUT>/<init> --models <OUT>/models/<init> --output <OUT>/cross/<init> --sessions ssk16 ssk17 ssk18
"""
from __future__ import annotations

import argparse
import csv
import shutil
import sys
from argparse import Namespace
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from plyfile import PlyData, PlyElement

OPAQUE = 0.5       # accumulated opacity above which a pixel counts as covered by a model
WITHIN = 0.05      # relative depth tolerance reported as "within"


def latest_ply(model: Path) -> Path:
    iterations = sorted(model.glob("point_cloud/iteration_*"), key=lambda p: int(p.name.split("_")[1]))
    if not iterations:
        raise FileNotFoundError(f"no trained point cloud in {model}")
    return iterations[-1] / "point_cloud.ply"


def load_cameras(data: Path, model_args: Namespace, views: str):
    """Cameras of one session dataset, built exactly as Fast-PGSR builds them for training. views: 'test' (every 8th
    image by name, the --eval hold-out) or 'all'."""
    from scene.dataset_readers import sceneLoadTypeCallbacks
    from utils.camera_utils import cameraList_from_camInfos
    info = sceneLoadTypeCallbacks["Colmap"](str(data), "images", True)
    infos = info.test_cameras if views == "test" else sorted(info.train_cameras + info.test_cameras,
                                                             key=lambda c: c.image_name)
    return cameraList_from_camInfos(infos, 1.0, model_args)


def render_view(view, gaussians, pipe, args):
    """(rgb (3,H,W), depth (H,W), alpha (H,W)) of one model at one view. Alpha is a second pass with white colour on a
    black background, because the plane renderer doesn't return it."""
    from gaussian_renderer import render
    black = torch.zeros(3, device="cuda")
    out = render(view, gaussians, pipe, black, args, return_depth_normal=False)
    ones = torch.ones_like(gaussians.get_xyz)
    alpha = render(view, gaussians, pipe, black, args, override_color=ones, return_plane=False)["render"][0]
    return out["render"].clamp(0, 1), out["plane_depth"].squeeze(), alpha


def depth_agreement(da, db, aa, ab) -> tuple[float, float, float]:
    """(fraction of pixels both models cover, median relative depth difference, fraction within WITHIN)."""
    valid = (aa > OPAQUE) & (ab > OPAQUE) & (da > 0) & (db > 0)
    if valid.sum() == 0:
        return 0.0, float("nan"), float("nan")
    rel = (da[valid] - db[valid]).abs() / (0.5 * (da[valid] + db[valid]))
    return float(valid.float().mean()), float(rel.median()), float((rel < WITHIN).float().mean())


def to_bgr(img: torch.Tensor) -> np.ndarray:
    return (img.permute(1, 2, 0).cpu().numpy()[:, :, ::-1] * 255).astype(np.uint8)


def depth_colour(depth: torch.Tensor, alpha: torch.Tensor, lo: float, hi: float) -> np.ndarray:
    d = ((depth.cpu().numpy() - lo) / max(hi - lo, 1e-9)).clip(0, 1)
    img = cv2.applyColorMap((d * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    img[alpha.cpu().numpy() <= OPAQUE] = 0                   # uncovered pixels black
    return img


def label(img: np.ndarray, text: str) -> np.ndarray:
    img = img.copy()
    cv2.putText(img, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def write_unified(plys: dict, path: Path) -> None:
    """All sessions' Gaussians in one PLY with an extra float `session` (index in sorted session order)."""
    arrays = []
    for k, (_, ply) in enumerate(sorted(plys.items())):
        v = PlyData.read(str(ply))["vertex"].data
        extended = np.empty(len(v), dtype=v.dtype.descr + [("session", "f4")])
        for name in v.dtype.names:
            extended[name] = v[name]
        extended["session"] = k
        arrays.append(extended)
    PlyData([PlyElement.describe(np.concatenate(arrays), "vertex")]).write(str(path))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fastgs_root", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True, help="<OUT>/<init>: one dataset folder per session")
    parser.add_argument("--models", type=Path, required=True, help="<OUT>/models/<init>: one model per session")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sessions", nargs="+", required=True)
    parser.add_argument("--views", choices=["test", "all"], default="test")
    parser.add_argument("--no_grids", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(args.fastgs_root))
    from scene.gaussian_model import GaussianModel
    from utils.image_utils import psnr
    from utils.loss_utils import ssim

    sessions = sorted(args.sessions)
    # Camera loading options from a trained model's saved args; images are read on demand to save GPU memory
    model_args = eval(( args.models / sessions[0] / "cfg_args").read_text(), {"Namespace": Namespace})
    model_args.preload_img = False
    pipe = Namespace(convert_SHs_python=False, compute_cov3D_python=False, debug=False)
    render_args = Namespace(mult=0.5)                         # Fast-PGSR's default tile multiplier

    plys, gaussians = {}, {}
    for s in sessions:
        plys[s] = latest_ply(args.models / s)
        gaussians[s] = GaussianModel(model_args.sh_degree)
        gaussians[s].load_ply(str(plys[s]))
        print(f"{s}: {gaussians[s].get_xyz.shape[0]} Gaussians from {plys[s]}")

    args.output.mkdir(parents=True, exist_ok=True)
    grids = args.output / "grids"
    if not args.no_grids:
        grids.mkdir(exist_ok=True)
    photo_rows, geo_rows = [], []
    with torch.no_grad():
        for cam_s in sessions:
            for view in load_cameras(args.data / cam_s, model_args, args.views):
                gt = view.get_image()[0].clamp(0, 1)
                out = {m: render_view(view, gaussians[m], pipe, render_args) for m in sessions}
                for m, (rgb, _, alpha) in out.items():
                    photo_rows.append({"camera_session": cam_s, "view": view.image_name, "model_session": m,
                                       "psnr": float(psnr(rgb[None], gt[None]).mean()),
                                       "ssim": float(ssim(rgb[None], gt[None])),
                                       "coverage": float((alpha > OPAQUE).float().mean())})
                for a, b in combinations(sessions, 2):
                    both, median, within = depth_agreement(out[a][1], out[b][1], out[a][2], out[b][2])
                    geo_rows.append({"camera_session": cam_s, "view": view.image_name, "model_a": a, "model_b": b,
                                     "both_covered": both, "median_rel_depth_diff": median, "within_5pct": within})
                if not args.no_grids:
                    # shared depth scale: 2nd-98th percentile of the covered depths of all models at this view
                    covered = torch.cat([d[al > OPAQUE] for _, d, al in out.values()])
                    lo, hi = (np.percentile(covered.cpu().numpy(), [2, 98]) if len(covered) else (0.0, 1.0))
                    top = [label(to_bgr(gt), f"{cam_s} image")] + [label(to_bgr(out[m][0]), f"{m} model")
                                                                 for m in sessions]
                    bottom = [np.zeros_like(top[0])] + [label(depth_colour(out[m][1], out[m][2], lo, hi), f"{m} depth")
                                                        for m in sessions]
                    cv2.imwrite(str(grids / f"{cam_s}_{view.image_name}.png"),
                                np.vstack([np.hstack(top), np.hstack(bottom)]))

    for name, rows in (("photometric.csv", photo_rows), ("geometric.csv", geo_rows)):
        if not rows:                                          # e.g. a single session has no model pairs
            continue
        with open(args.output / name, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    # Summary: mean PSNR per (model, camera) session and median depth agreement per model pair over all views
    summary = {"views": args.views, "psnr": {}, "depth": {}}
    for m in sessions:
        summary["psnr"][m] = {c: round(float(np.mean([r["psnr"] for r in photo_rows if r["model_session"] == m
                                                       and r["camera_session"] == c])), 2) for c in sessions}
    for a, b in combinations(sessions, 2):
        rows = [r for r in geo_rows if r["model_a"] == a and r["model_b"] == b and r["both_covered"] > 0]
        summary["depth"][f"{a}-{b}"] = {
            "views": len(rows),
            "both_covered": round(float(np.mean([r["both_covered"] for r in rows])), 3) if rows else 0.0,
            "median_rel_depth_diff": round(float(np.median([r["median_rel_depth_diff"] for r in rows])), 4)
            if rows else None,
            "within_5pct": round(float(np.median([r["within_5pct"] for r in rows])), 3) if rows else None}
    (args.output / "summary.yaml").write_text(yaml.safe_dump(summary, sort_keys=False))
    print(yaml.safe_dump(summary, sort_keys=False))

    splats = args.output / "splats"
    splats.mkdir(exist_ok=True)
    for s, ply in plys.items():
        shutil.copy2(ply, splats / f"{s}.ply")
    write_unified(plys, args.output / "unified.ply")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
