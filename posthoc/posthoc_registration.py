"""Scale-corrected point-cloud baselines: COLMAP + ICP and COLMAP + BUFFER-X on the same independent
per-session reconstructions as the same-evidence baseline (posthoc/session_*/ written by posthoc_same_evidence.py),
so all post-hoc baselines differ only in how the sessions are aligned.

Independent monocular reconstructions have arbitrary scale. Each session is first brought to metric scale with its own
vehicle navigation: a similarity fit of its camera centres to groundtruth.csv, keeping only the scale (navigation is
metrically accurate within a dive but drifts in absolute position between dives, so rotation and translation are
left to the registration). The middle session (sorted by name) is the target.

  export   metric per-session clouds for BUFFER-X                      -> posthoc/metric/<session>.ply
  icp      FPFH + RANSAC global registration (5 cm voxel on the metric clouds), then
           point-to-point ICP with scale (Sim(3)) on the full clouds    -> posthoc/icp/
  buffer   apply BUFFER-X's rigid transforms posthoc/buffer/T_<session>.npy (source session -> target)
                                                                        -> posthoc/buffer/
Each alignment is merged into one model and scored like Ours (evaluate_rpe.score_clicks); results are added to
posthoc/summary.yaml under rows.icp / rows.buffer.

Timing: every step writes its stage times (s) to posthoc/summary.yaml under registration_runtime_s.<export|icp|buffer>,
scoring excluded: metric_scaling (read the session models, fit each to navigation), export_clouds, per source session
fpfh / ransac / icp (icp) or buffer_x (BUFFER-X's own data + model time, given with --buffer_s), and apply_and_write
(transform the sessions, merge, write the model). The per-session COLMAP runs are already in per_session_colmap_s.

usage (repo root): pixi run -e lightglue python posthoc/posthoc_registration.py <run folder> {export,icp,buffer}
                       [--buffer_s ssk16=6.5 ssk18=6.4]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import open3d as o3d
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repository root
from posthoc.posthoc_same_evidence import ROOT, Model, best_submodel, evaluate, umeyama  # noqa: E402

VOXEL_SIZE = 0.05  # m; applied to the metric clouds


def session_names(run: Path) -> list[str]:
    return sorted(p.name.removeprefix("session_") for p in (run / "posthoc").glob("session_*") if p.is_dir())


def metric_scale(model: Model, run: Path) -> tuple[float, float]:
    """(scale to metres, median camera-centre residual in m) from the session's camera centres and navigation."""
    rgb = pd.read_csv(run / "rgb_exp.csv")
    ts_of = {Path(p).name: ts for ts, p in rgb[["ts_rgb_0 (ns)", "path_rgb_0"]].values}
    nav = pd.read_csv(run / "groundtruth.csv").sort_values("ts (ns)")
    image_ids = list(model.images)
    query = pd.DataFrame({"ts": [ts_of[model.images[i]["name"]] for i in image_ids]}).sort_values("ts")
    joined = pd.merge_asof(query, nav, left_on="ts", right_on="ts (ns)", direction="nearest")
    nav_xyz = {ts: xyz for ts, xyz in zip(joined["ts"], joined[["tx (m)", "ty (m)", "tz (m)"]].to_numpy())}
    centres, metric = [], []
    for i in image_ids:
        R, t = model.pose(i)
        centres.append(-R.T @ t)
        metric.append(nav_xyz[ts_of[model.images[i]["name"]]])
    centres, metric = np.array(centres), np.array(metric)
    s, R, t = umeyama(centres, metric)
    return float(s), float(np.median(np.linalg.norm(s * centres @ R.T + t - metric, axis=1)))


def metric_sessions(run: Path):
    """{session: model in metres}, {session: scale info}."""
    sessions, info = {}, {}
    for name in session_names(run):
        model = Model.read(best_submodel(run / "posthoc" / f"session_{name}"))
        s, residual = metric_scale(model, run)
        sessions[name] = model.transformed(s, np.eye(3), np.zeros(3))
        info[name] = {"scale_to_metres": s, "navigation_residual_m": residual}
    return sessions, info


def point_cloud(model: Model):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(model.xyz)
    return pcd


def fpfh(pcd):
    """Downsampling, normals and FPFH."""
    down = pcd.voxel_down_sample(VOXEL_SIZE)
    down.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=VOXEL_SIZE * 2, max_nn=30))
    feature = o3d.pipelines.registration.compute_fpfh_feature(
        down, o3d.geometry.KDTreeSearchParamHybrid(radius=VOXEL_SIZE * 5, max_nn=100))
    return down, feature


def register_icp(source: Model, target: Model, init=None):
    """FPFH + RANSAC (rigid on metric clouds), then point-to-point ICP with scale.
    With `init` (4x4), RANSAC is skipped and ICP starts from it."""
    reg = o3d.pipelines.registration
    src, tgt = point_cloud(source), point_cloud(target)
    info, seconds = {}, {}
    if init is None:
        start = time.perf_counter()
        (src_down, src_f), (tgt_down, tgt_f) = fpfh(src), fpfh(tgt)
        seconds["fpfh"] = time.perf_counter() - start
        distance = VOXEL_SIZE * 5
        start = time.perf_counter()
        ransac = reg.registration_ransac_based_on_feature_matching(
            src_down, tgt_down, src_f, tgt_f, True, distance, reg.TransformationEstimationPointToPoint(False), 3,
            [reg.CorrespondenceCheckerBasedOnEdgeLength(0.9), reg.CorrespondenceCheckerBasedOnDistance(distance)],
            reg.RANSACConvergenceCriteria(10000000, 0.999))
        seconds["ransac"] = time.perf_counter() - start
        init = ransac.transformation
        info = {"ransac_fitness": ransac.fitness, "ransac_inlier_rmse_m": ransac.inlier_rmse}
    # ICP refinement on the full clouds; the threshold follows Open3D's registration tutorial (0.4 x voxel)
    start = time.perf_counter()
    icp = reg.registration_icp(src, tgt, VOXEL_SIZE * 0.4, init,
                               reg.TransformationEstimationPointToPoint(True), reg.ICPConvergenceCriteria(max_iteration=100))
    seconds["icp"] = time.perf_counter() - start
    info.update(icp_fitness=icp.fitness, icp_inlier_rmse_m=icp.inlier_rmse)
    return icp.transformation, info, seconds


def sim3_init(run: Path, source: Model, target: Model) -> np.ndarray:
    """Check only: the same-evidence Sim(3) alignment (posthoc/sim3) as a 4x4 map from the source's metric frame to
    the target's, from each session's camera centres in its metric model and in the Sim(3)-aligned model."""
    aligned = Model.read(run / "posthoc" / "sim3", poses_only=True)

    def to_aligned(model):  # metric frame -> Sim(3)-aligned frame, fitted on the session's camera centres
        ids = list(model.images)
        return umeyama(np.array([centre(model, i) for i in ids]), np.array([centre(aligned, i) for i in ids]))

    def matrix(s, R, t):
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = s * R, t
        return T
    return np.linalg.inv(matrix(*to_aligned(target))) @ matrix(*to_aligned(source))


def centre(model: Model, image_id) -> np.ndarray:
    R, t = model.pose(image_id)
    return -R.T @ t


def split_sim3(T):
    """4x4 similarity -> (s, R, t)."""
    A = T[:3, :3]
    s = np.cbrt(np.linalg.det(A))
    return s, A / s, T[:3, 3]


def save_runtime(run: Path, step: str, seconds: dict):
    """Stage times (s) of one step -> posthoc/summary.yaml registration_runtime_s.<step>, with their total."""
    summary_path = run / "posthoc" / "summary.yaml"
    summary = yaml.safe_load(summary_path.read_text()) if summary_path.exists() else {"rows": {}}
    timing = {k: round(v, 2) for k, v in seconds.items()}
    timing["total"] = round(sum(seconds.values()), 2)
    summary.setdefault("registration_runtime_s", {})[step] = timing
    summary_path.write_text(yaml.safe_dump(summary, sort_keys=False))
    print(yaml.safe_dump({"registration_runtime_s": {step: timing}}, sort_keys=False))


def write_row(run: Path, row: str, aligned: dict[str, Model], extra: dict, seconds: dict):
    """Merge and write the aligned sessions (timed as apply_and_write: the merge and write are part of the method),
    then score them (not timed) and save the row, its registration details and its stage times."""
    out = run / "posthoc" / row
    start = time.perf_counter()
    Model.merged(list(aligned.values())).write(out)
    seconds["apply_and_write"] += time.perf_counter() - start
    csvs = sorted((ROOT / "reprojection" / run.parent.name / run.name).glob("evaluation_points_*.csv"))
    summary_path = run / "posthoc" / "summary.yaml"
    summary = yaml.safe_load(summary_path.read_text()) if summary_path.exists() else {"rows": {}}
    summary["rows"][row] = evaluate(out, csvs)
    summary.setdefault("registration", {})[row] = extra
    summary_path.write_text(yaml.safe_dump(summary, sort_keys=False))
    print(yaml.safe_dump({row: summary["rows"][row], "registration": extra}, sort_keys=False))
    save_runtime(run, row, seconds)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path, help="run folder that already has posthoc/session_*/ (posthoc_same_evidence.py)")
    parser.add_argument("step", choices=["export", "icp", "buffer"])
    parser.add_argument("--init", choices=["fpfh", "sim3"], default="fpfh",
                        help="icp only: sim3 starts ICP from the same-evidence Sim(3) alignment instead of FPFH + RANSAC, "
                             "to check the transform handling (row icp_sim3init)")
    parser.add_argument("--buffer_s", nargs="*", default=[], metavar="SESSION=SECONDS",
                        help="buffer only: BUFFER-X's time per source session (data + model time from its log), "
                             "e.g. ssk16=6.48 ssk18=6.36, added to the stage times")
    args = parser.parse_args()
    run = args.run.resolve()
    o3d.utility.random.seed(0)

    start = time.perf_counter()
    sessions, scale_info = metric_sessions(run)
    seconds = {"metric_scaling": time.perf_counter() - start}
    names = list(sessions)
    target = names[len(names) // 2]

    if args.step == "export":
        out = run / "posthoc" / "metric"
        out.mkdir(parents=True, exist_ok=True)
        start = time.perf_counter()
        for name, model in sessions.items():
            o3d.io.write_point_cloud(str(out / f"{name}.ply"), point_cloud(model))
        seconds["export_clouds"] = time.perf_counter() - start
        print(f"metric clouds in {out}; target {target}; BUFFER-X transforms go to posthoc/buffer/T_<session>.npy")
        print(yaml.safe_dump(scale_info, sort_keys=False))
        save_runtime(run, "export", seconds)
        return

    buffer_s = {k: float(v) for k, v in (x.split("=", 1) for x in args.buffer_s)}
    aligned, extra = {target: sessions[target]}, {"target": target, "metric_scale": scale_info}
    seconds["apply_and_write"] = 0.0
    for name in names:
        if name == target:
            continue
        if args.step == "icp":
            init = sim3_init(run, sessions[name], sessions[target]) if args.init == "sim3" else None
            T, extra[name], stages = register_icp(sessions[name], sessions[target], init)
            seconds.update({f"{stage}_{name}": v for stage, v in stages.items()})
        else:
            T = np.load(run / "posthoc" / "buffer" / f"T_{name}.npy")
            if name in buffer_s:
                seconds[f"buffer_x_{name}"] = buffer_s[name]
            else:
                print(f"no --buffer_s for {name}: BUFFER-X's own time is left out of the stage times")
        start = time.perf_counter()
        s, R, t = split_sim3(T)
        extra.setdefault(name, {})["scale_correction"] = float(s)
        aligned[name] = sessions[name].transformed(s, R, t)
        seconds["apply_and_write"] += time.perf_counter() - start
    write_row(run, "icp_sim3init" if args.step == "icp" and args.init == "sim3" else args.step, aligned, extra, seconds)


if __name__ == "__main__":
    main()
