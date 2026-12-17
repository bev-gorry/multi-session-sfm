"""Split a joint multi-session COLMAP run into one Fast-PGSR dataset per session, keeping the joint poses so that every
session's model is trained in the same world frame.

Two initialisations per session (config `inits`):
  pruned  joint 3D points whose track keeps >= MIN_TRACK observations from the session (track trimmed to the session)
  retri   points re-triangulated from the session's own matches only: the joint database is copied, every
          cross-session verified pair is deleted, and COLMAP point_triangulator runs with the joint poses held fixed

Images are undistorted once per session (OPENCV -> PINHOLE with a centred principal point, which Fast-PGSR assumes).
Each dataset also gets a scene.yaml with the scene-unit numbers Fast-PGSR's settings depend on.

usage (repo root): pixi run -e lightglue python -m splat.split_sessions --config splat/configs/<exp>.yaml
                   [--sequence sskall-s05] [--overwrite]
"""
import argparse
import os
import shutil
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repository root
from eval.collect_ablation_metrics import image_sessions  # noqa: E402
from paths import run_images, run_model  # noqa: E402
from posthoc.posthoc_same_evidence import PAIR_ID_FACTOR, Model, colmap  # noqa: E402
from splat.common import load_config, output_folder, source_run  # noqa: E402
from third_party.read_write_model import Camera, qvec2rotmat, read_model, write_model  # noqa: E402

MIN_TRACK = 2          # a point needs two views of the session to be triangulable by that session alone
LLFFHOLD = 8           # Fast-PGSR --eval holds out every 8th image (sorted by name)
MULTI_VIEW_NUM = 8     # Fast-PGSR default number of multi-view neighbours
DEFAULT_POS_LR = (1.6e-4, 1.6e-6)
DEFAULT_MAX_DIS = 1.5  # Fast-PGSR default --multi_view_max_dis (scene units)
MAX_ANGLE = 30         # Fast-PGSR default --multi_view_max_angle (degrees)
VOXELS_PER_DEPTH = 250 # TSDF voxel = median depth / this
POSE_TOL = 1e-6        # retri must not move cameras (scene units)


# ---------------------------------------------------------------------------------------------------------------------
# Undistortion (same maths as FastGS scripts/preprocess/convert_colmap_rig.py)
def undistorter(cam):
    """(PINHOLE camera, K, dist, new K, remap maps) for an OPENCV camera. COLMAP puts pixel centres at +0.5 and OpenCV
    at 0, hence the shifts. alpha=0 crops to valid pixels (no black borders for the model to fit) and the principal
    point is centred because Fast-PGSR ignores cx, cy."""
    if cam.model != "OPENCV":
        raise ValueError(f"camera {cam.id}: model {cam.model} not handled (expected OPENCV)")
    fx, fy, cx, cy, k1, k2, p1, p2 = cam.params
    K = np.array([[fx, 0, cx - 0.5], [0, fy, cy - 0.5], [0, 0, 1]])
    dist = np.array([k1, k2, p1, p2])
    size = (cam.width, cam.height)
    new_K, _ = cv2.getOptimalNewCameraMatrix(K, dist, size, alpha=0, newImgSize=size, centerPrincipalPoint=True)
    maps = cv2.initUndistortRectifyMap(K, dist, None, new_K, size, cv2.CV_32FC1)
    params = np.array([new_K[0, 0], new_K[1, 1], new_K[0, 2] + 0.5, new_K[1, 2] + 0.5])
    pinhole = Camera(id=cam.id, model="PINHOLE", width=cam.width, height=cam.height, params=params)
    return {"pinhole": pinhole, "K": K, "dist": dist, "new_K": new_K, "maps": maps}


def png_name(name: str) -> str:
    return Path(name).stem + ".png"


def undistort_images(images: dict, undist: dict, src_dir: Path, dst_dir: Path) -> None:
    """Undistorted lossless copies of the images in dst_dir, skipped when they already exist."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    for im in images.values():
        dst = dst_dir / png_name(im.name)
        if dst.exists():
            continue
        img = cv2.imread(str(src_dir / im.name), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise FileNotFoundError(src_dir / im.name)
        cv2.imwrite(str(dst), cv2.remap(img, *undist[im.camera_id]["maps"], interpolation=cv2.INTER_LINEAR))


def undistort_model(images: dict, undist: dict) -> dict:
    """Images renamed to their PNG copies with keypoints moved into the undistorted camera (poses unchanged)."""
    out = {}
    for k, im in images.items():
        u = undist[im.camera_id]
        xys = im.xys
        if len(xys):
            xys = cv2.undistortPoints(xys.reshape(-1, 1, 2) - 0.5, u["K"], u["dist"], P=u["new_K"]).reshape(-1, 2) + 0.5
        out[k] = im._replace(name=png_name(im.name), xys=xys)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Initialisations
def prune_to_session(images: dict, points3D: dict, ids: list[int]) -> tuple[dict, dict]:
    """The session's images and the joint points it sees >= MIN_TRACK times, tracks trimmed to the session.
    Observations of dropped points are set to -1 so the model stays valid."""
    ids_arr = np.array(sorted(ids))
    kept = {}
    for pid, p in points3D.items():
        mask = np.isin(p.image_ids, ids_arr)
        if mask.sum() >= MIN_TRACK:
            kept[pid] = p._replace(image_ids=p.image_ids[mask], point2D_idxs=p.point2D_idxs[mask])
    kept_arr = np.array(sorted(kept))
    sub = {}
    for i in ids:
        pids = images[i].point3D_ids
        sub[i] = images[i]._replace(point3D_ids=np.where(np.isin(pids, kept_arr), pids, -1))
    return sub, kept


def decouple_database(src: Path, dst: Path, session_of_name: dict[str, str]) -> dict:
    """Copy of the joint database without any cross-session verified pair, so triangulation only sees same-session
    matches. Returns the number of removed pairs per session pair."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.unlink(missing_ok=True)
    # SQLite's backup API also copies anything still in the write-ahead log; the source is opened read-only
    with closing(sqlite3.connect(f"file:{src}?mode=ro", uri=True)) as source, closing(sqlite3.connect(dst)) as target:
        source.backup(target)
    removed, drop = {}, []
    with closing(sqlite3.connect(dst)) as conn:
        names = {i: os.path.basename(n) for i, n in conn.execute("SELECT image_id, name FROM images")}
        for (pair_id,) in conn.execute("SELECT pair_id FROM two_view_geometries").fetchall():
            id2 = pair_id % PAIR_ID_FACTOR
            s1, s2 = session_of_name[names[(pair_id - id2) // PAIR_ID_FACTOR]], session_of_name[names[id2]]
            if s1 != s2:
                key = "-".join(sorted((s1, s2)))
                removed[key] = removed.get(key, 0) + 1
                drop.append((pair_id,))
        conn.executemany("DELETE FROM two_view_geometries WHERE pair_id = ?", drop)
        conn.commit()
    return removed


def triangulate_session(joint: Model, ids: list[int], database: Path, image_dir: Path, work: Path):
    """(cameras, images, points3D) of the session re-triangulated from the decoupled database with the joint poses
    fixed. The input model is the session's images with every point removed."""
    model = joint.subset(ids)
    model.point_ids, model.xyz, model.point_rest = np.zeros(0, np.int64), np.zeros((0, 3)), []
    for img in model.images.values():            # 2D points line: X Y POINT3D_ID triples
        t = img["pts"].split()
        t[2::3] = ["-1"] * (len(t) // 3)
        img["pts"] = " ".join(t)
    shutil.rmtree(work, ignore_errors=True)
    inp, tri = work / "input", work / "triangulated"
    model.write(inp)
    tri.mkdir(parents=True)                      # COLMAP needs an existing output folder
    colmap("point_triangulator", "--database_path", database, "--image_path", image_dir, "--input_path", inp,
           "--output_path", tri, "--clear_points", 1, "--refine_intrinsics", 0)
    colmap("model_converter", "--input_path", tri, "--output_path", tri, "--output_type", "TXT")
    return read_model(tri, ".txt")


def max_centre_shift(a: dict, b: dict) -> float:
    """Largest camera-centre difference between two image dicts with the same ids."""
    def centre(im):
        return -qvec2rotmat(im.qvec).T @ im.tvec
    return max(float(np.linalg.norm(centre(a[i]) - centre(b[i]))) for i in a)


# ---------------------------------------------------------------------------------------------------------------------
# Scene numbers Fast-PGSR's settings depend on (all in scene units)
def scene_stats(cameras: dict, images: dict, points3D: dict) -> dict:
    """Depths, cameras_extent (as Fast-PGSR computes it on the --eval train split), suggested settings and a
    reprojection check of the undistorted model."""
    ims = sorted(images.values(), key=lambda im: im.name)
    train = [im for k, im in enumerate(ims) if k % LLFFHOLD != 0]
    centres = np.array([-qvec2rotmat(im.qvec).T @ im.tvec for im in train])
    extent = 1.1 * np.linalg.norm(centres - centres.mean(0), axis=1).max()

    # Fast-PGSR's multi-view neighbours: other train views within max_dis and 30 deg of viewing direction.
    # A view without any falls back to a jittered virtual camera, so report how many lack one at the default.
    dist = np.linalg.norm(centres[:, None] - centres[None], axis=-1)
    rays = np.array([qvec2rotmat(im.qvec).T @ [0, 0, 1] for im in train])
    angle = np.degrees(np.arccos(np.clip(rays @ rays.T, -1, 1)))
    neighbours = ((dist > 0.01) & (dist < DEFAULT_MAX_DIS) & (angle < MAX_ANGLE)).sum(1)

    image_depths, all_depths, errors = [], [], []
    for im in ims:
        R, t = qvec2rotmat(im.qvec), im.tvec
        obs = np.flatnonzero(im.point3D_ids >= 0)
        if not len(obs):
            continue
        X = np.array([points3D[pid].xyz for pid in im.point3D_ids[obs]]) @ R.T + t
        fx, fy, cx, cy = cameras[im.camera_id].params
        uv = np.column_stack([fx * X[:, 0] / X[:, 2] + cx, fy * X[:, 1] / X[:, 2] + cy])
        errors.extend(np.linalg.norm(uv - im.xys[obs], axis=1))
        image_depths.append(np.median(X[:, 2]))
        all_depths.extend(X[:, 2])

    depth = float(np.median(image_depths))
    p99 = float(np.percentile(all_depths, 99))
    ratio = depth / extent                       # position lr is scaled by extent; rescale it to the depth
    track = [len(p.image_ids) for p in points3D.values()]
    return {
        "num_images": len(ims),
        "num_test_images": len(ims) - len(train),
        "num_points": len(points3D),
        "mean_track_length": float(np.mean(track)) if track else 0.0,
        "reprojection_median_px": float(np.median(errors)),     # undistorted; ~ model_error if undistortion is right
        "model_error_median_px": float(np.median([p.error for p in points3D.values()])),
        "median_depth": depth,
        "p99_depth": p99,
        "cameras_extent": float(extent),
        "views_without_neighbours": int((neighbours == 0).sum()),       # at the default max_dis, train views only
        "median_neighbours": float(np.median(np.minimum(neighbours, MULTI_VIEW_NUM))),
        "suggested": {
            "position_lr_init": float(DEFAULT_POS_LR[0] * ratio),
            "position_lr_final": float(DEFAULT_POS_LR[1] * ratio),
            "max_depth": float(np.ceil(1.1 * p99 * 2) / 2),     # 10% margin, rounded up to 0.5
            # TSDF voxel relative to depth, as on the earlier coral runs (0.004 at depth ~0.9); the default 0.002 is
            # absolute and would be needlessly fine (and memory-hungry) for deeper scenes
            "voxel_size": float(round(depth / VOXELS_PER_DEPTH, 4)),
            "multi_view_max_dis": DEFAULT_MAX_DIS,     # raise via overrides if many views lack neighbours
        },
    }


def write_dataset(folder: Path, session: str, cameras: dict, images: dict, points3D: dict) -> dict:
    """Fast-PGSR dataset folder: images symlink, sparse/0 (binary) and scene.yaml. Returns the scene stats."""
    sparse = folder / "sparse" / "0"
    sparse.mkdir(parents=True)
    (folder / "images").symlink_to(Path("..") / ".." / "images" / session)
    write_model(cameras, images, points3D, sparse, ext=".bin")
    stats = scene_stats(cameras, images, points3D)
    (folder / "scene.yaml").write_text(yaml.safe_dump(stats, sort_keys=False))
    return stats


def report(init: str, session: str, stats: dict) -> None:
    print(f"{init} {session}: {stats['num_points']} points (track {stats['mean_track_length']:.1f}), reprojection "
          f"{stats['reprojection_median_px']:.3f} px (model {stats['model_error_median_px']:.3f}), "
          f"{stats['views_without_neighbours']} views without multi-view neighbours")


# ---------------------------------------------------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sequence", help="override the config's sequence")
    parser.add_argument("--overwrite", action="store_true", help="replace existing <init> folders")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.sequence:
        cfg["sequence"] = args.sequence
    run, out = source_run(cfg), output_folder(cfg)
    joint_dir, image_dir = run_model(run), run_images(run)
    print(f"source run {run}\noutput     {out}")

    for init in cfg["inits"]:
        if (out / init).exists():
            if not args.overwrite:
                raise SystemExit(f"{out / init} exists: pass --overwrite to replace it")
            shutil.rmtree(out / init)

    # Joint model and sessions
    cameras, images, points3D = read_model(joint_dir, ".txt")
    session_of = image_sessions(joint_dir, run / "rgb_exp.csv")
    assert set(session_of) == set(images), "every registered image needs a session in rgb_exp.csv"
    stems = [Path(im.name).stem for im in images.values()]
    assert len(set(stems)) == len(stems), "image names must be unique across sessions"
    missing = [im.name for im in images.values() if not (image_dir / im.name).exists()]
    assert not missing, f"{len(missing)} images missing under {image_dir} (drive mounted?), e.g. {missing[:3]}"
    sessions = sorted(set(session_of.values()))
    ids_of = {s: sorted(i for i in images if session_of[i] == s) for s in sessions}
    print("images per session: " + ", ".join(f"{s} {len(ids_of[s])}" for s in sessions))

    undist = {cid: undistorter(cam) for cid, cam in cameras.items()}
    for s in sessions:
        undistort_images({i: images[i] for i in ids_of[s]}, undist, image_dir, out / "images" / s)

    def session_cameras(imgs):
        return {cid: undist[cid]["pinhole"] for cid in {im.camera_id for im in imgs.values()}}

    # merged with an earlier summary, so inits can be split in separate calls
    summary_path = out / "split_summary.yaml"
    summary = yaml.safe_load(summary_path.read_text()) if summary_path.exists() else {}
    summary.update({"source_run": str(run), "sessions": {s: len(ids_of[s]) for s in sessions}})

    if "pruned" in cfg["inits"]:
        summary["pruned"] = {}
        for s in sessions:
            sub_images, sub_points = prune_to_session(images, points3D, ids_of[s])
            sub_images = undistort_model(sub_images, undist)
            stats = write_dataset(out / "pruned" / s, s, session_cameras(sub_images), sub_images, sub_points)
            summary["pruned"][s] = stats
            report("pruned", s, stats)

    if "retri" in cfg["inits"]:
        work = out / "retri" / "work"
        session_of_name = {images[i].name: session_of[i] for i in images}
        database = work / "database.db"
        summary["retri"] = {"cross_session_pairs_removed": decouple_database(
            joint_dir / "colmap_database.db", database, session_of_name)}
        joint = Model.read(joint_dir)
        for s in sessions:
            _, tri_images, tri_points = triangulate_session(joint, ids_of[s], database, image_dir, work / s)
            assert set(tri_images) == set(ids_of[s]), f"retri {s}: image set changed"
            shift = max_centre_shift(tri_images, {i: images[i] for i in ids_of[s]})
            assert shift < POSE_TOL, f"retri {s}: triangulation moved a camera by {shift:.2e}"
            tri_images = undistort_model(tri_images, undist)
            stats = write_dataset(out / "retri" / s, s, session_cameras(tri_images), tri_images, tri_points)
            summary["retri"][s] = stats
            report("retri", s, stats)

    summary_path.write_text(yaml.safe_dump(summary, sort_keys=False))
    print(f"wrote {summary_path}")


if __name__ == "__main__":
    main()
