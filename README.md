<p align="center">

  <h1 align="center"> Long-Term Multi-Session 3D Reconstruction Under Substantial Appearance Change </h1>
  <p align="center">
    <a href="https://github.com/bev-gorry"><strong>Beverley Gorry</strong></a>
    ·
    <a href="https://scholar.google.com/citations?hl=en&user=eq46ylAAAAAJ"><strong>Tobias Fischer</strong></a>
    ·
    <a href="https://scholar.google.com/citations?user=TDSmCKgAAAAJ&hl=en"><strong>Michael Milford</strong></a>
    .
    <a href="https://scholar.google.com/citations?user=SDtnGogAAAAJ&hl=en"><strong>Alejandro Fontan</strong></a>
  </p>

##

  <p align="center">
    <a href="assets/Gorry-B_LongTermMultiSession3D_2026.pdf" align="center">Paper</a> 
    | <a href="https://arxiv.org/abs/2602.20584" align="center">arXiv</a>
    | <a href="https://bev-gorry.github.io/mss.github.io/" align="center"> Project Page</a>
  </p>

This repository contains the code for the paper "Long-Term Multi-Session 3D Reconstruction Under Substantial
Appearance Change": everything needed to run the experiments on the Sesoko Island and Eiffel Tower datasets and to
score them against the annotated cross-session points.

## How It Works

Surveys of the same place taken years apart (Sesoko Island coral reef, 2016–2018; Eiffel Tower hydrothermal vent,
2016–2020) are reconstructed **jointly**, in one standard COLMAP reconstruction:

1. **SIFT** features are matched exhaustively across all image pairs, as in plain COLMAP.
2. **Visual place recognition** (MegaLoc) gives a distance between every pair of images. Cross-session pairs whose
   normalised distance is at or below a threshold (`vpr_threshold`) are selected as candidates.
3. **SuperPoint + LightGlue** matches are computed for the selected cross-session pairs only and added to the COLMAP
   database next to the SIFT matches. COLMAP's geometric verification and incremental mapper then build one model in
   which the sessions share 3D points.

The baselines are COLMAP (SIFT only), MapAnything, and post-hoc alignment of independent per-session reconstructions:
Sim(3) and Sim(3) + bundle adjustment (with Ours' own cross-session matches), COLMAP + ICP and COLMAP + BUFFER-X.

**Accuracy** is the reprojection error of manually annotated cross-session points (`reprojection/`): each point clicked
in an image of one session is taken through the model's 3D point into its image of the other session, and compared
with where the annotator clicked it. Registration, the 3D points shared by two or three sessions, runtime and peak
memory are reported next to it.

## Repository Layout

The code lives in two repositories: this one (method-independent evaluation, post-hoc baselines, figures) and a fork of
[VSLAM-LAB](https://github.com/VSLAM-LAB/VSLAM-LAB) that runs every reconstruction. The fork is cloned into
`baselines/VSLAM_LAB/` (see Setup).

| Path | What it holds |
|---|---|
| `experiments.py` | The experiment names (see Experiment Names); use it instead of hardcoding names |
| `eval/` | Scoring: `evaluate_rpe.py` (the accuracy metric), `collect_ablation_metrics.py` (one csv row per run); annotation tools; `check_reference_poses.py` |
| `posthoc/` | The post-hoc baselines: `posthoc_same_evidence.py` (Sim(3), Sim(3) + BA), `posthoc_registration.py` (COLMAP + ICP, COLMAP + BUFFER-X), `collect_posthoc_table.py` (all post-hoc results of a run) |
| `vis/` | Point clouds coloured by session, the Rerun viewer, Gaussian-splat export |
| `splat/` | Per-session Gaussian splatting on a joint run (Fast-PGSR, one model per session in the joint frame) |
| `scripts/` | Nerfstudio training and small utilities (`view_distance_matrix.py`, `sequence_stats.py`) |
| `reprojection/<DATASET>/<sequence>/` | The annotations: `evaluation_points_<years>.csv`, one file per pair of sessions |
| `paths.py`, `constants.py`, `utilities.py`, `third_party/` | Shared paths, plot colours, helpers, COLMAP's model reader |
| **Fork:** `configs/exp_*.yaml` | The experiments (what to run, with which parameters) |
| **Fork:** `configs/config_*.yaml` | The sequence lists the experiments run on (each experiment's `Config:`) |
| **Fork:** `scripts/` | Dataset preparation: `set_sesoko_cameras.sh`, `write_frame_lists.py`, `effall-full_paper_frames.csv` |
| **Fork:** `Baselines/colmap/` | The hybrid matcher, `filter_cross_session_pairs.py`, `remap_colmap.py` and the run report (installed by `install-baseline colmap`) |

Every result is a **run folder** `<VSLAMLAB_EVALUATION>/<experiment>/<DATASET>/<sequence>/`. Scripts in this
repository are run from its root and take a run folder as their argument.

## Setup

We use the package manager [**pixi**](https://pixi.sh/latest/). If it is not installed yet:

```bash
curl -fsSL https://pixi.sh/install.sh | bash
```

Restart your terminal (or source your shell) afterwards. Then:

1. **This repository** and its submodules: LightGlue (installed in editable mode in the `lightglue` environment),
   Nerfstudio and the VSLAM-LAB fork (`baselines/VSLAM_LAB`, checked out at the commit used for the paper):

   ```bash
   git clone https://github.com/bev-gorry/multi-session-sfm.git && cd multi-session-sfm
   git submodule update --init --recursive   # baselines/LightGlue, baselines/nerfstudio, baselines/VSLAM_LAB
   pixi run -e lightglue install
   ```

2. **The VSLAM-LAB fork's environments** and its COLMAP baseline (the hybrid SIFT + learned matcher; branch `hybrid`
   of COLMAP-VSLAM-LAB, cloned into `Baselines/colmap` by `install-baseline`):

   ```bash
   cd baselines/VSLAM_LAB
   pixi install -e vslamlab && pixi install -e colmap && pixi install -e vpr
   pixi run install-baseline colmap
   ```

3. **Data folders.** Both repositories read them from the fork's `path_constants.py`:

   ```bash
   pixi run set-benchmark-path <folder for the datasets>      # -> <folder>/VSLAM-LAB-Benchmark
   pixi run set-evaluation-path <folder for the results>      # -> <folder>/VSLAM-LAB-Evaluation
   cd ../..
   ```

4. **Access tokens** (keep them out of any commit):
   - `HUGGINGFACE_TOKEN` in `baselines/VSLAM_LAB/path_constants.py`, for the VPR model.
   - `api_token` in `baselines/VSLAM_LAB/Datasets/dataset_files/dataset_sesoko.yaml`: a
     [SQUIDLE+](https://squidle.org) API token, needed to download Sesoko. The Eiffel Tower data comes from
     [SEANOE](https://www.seanoe.org/data/00810/92226/) and needs no token.

5. **Check** that this repository finds the results folder:
   `pixi run -e lightglue python -c "from paths import VSLAMLAB_EVALUATION; print(VSLAMLAB_EVALUATION)"`

| Environment | Repository | Used for |
|---|---|---|
| `lightglue` | this one | scoring, post-hoc baselines, figures, annotation |
| `annotate` | this one | the torch-free re-click tool (`pixi run -e annotate reclick`), also on macOS |
| `rerun-viewer` | this one | the Rerun viewer only |
| `vslamlab`, `colmap`, `vpr` | the fork | reconstructions, cross-session matching, VPR |

## Datasets

The datasets are VSLAM-LAB datasets in the fork. Each survey is a sequence (`ssk16`, `ssk17`, `ssk18`; `eff16`,
`eff18`, `eff20`). The experiments use per-survey sequences for a subset or the full survey (`ssk16-s01`,
`eff18-full`) and **combined sequences** holding all surveys of one area (`sskall-s01` … `sskall-s05`,
`sskall-full`, `effall-full`).

```bash
cd baselines/VSLAM_LAB
pixi run download-dataset sesoko
pixi run download-dataset eiffel-tower
```

Then prepare them, still in the fork:

1. **Sesoko cameras.** The downloaded Sesoko sequences have no camera model. This writes the fixed per-survey cameras
   (OPENCV, f 565; 2016/2017 k1 -0.1325, 2018 k1 -0.026) into the `calibration.yaml` of every Sesoko sequence the
   experiments use (each survey's `-s01` … `-s05` and `-full`, and the combined `sskall-*`, which get the 2016/2017
   camera). Run it before any Sesoko experiment: the joint runs refuse an unknown camera, and the per-survey runs
   would refine it.

   ```bash
   bash scripts/set_sesoko_cameras.sh
   ```

2. **Frame lists of the full datasets.** The full-dataset experiments use every second frame within each survey
   (`rgb_csv: rgb_step2.csv`). VSLAM-LAB's own `rgb_step` would count across the combined list and shift a survey's
   frames by one after a survey with an odd number of frames:

   ```bash
   B=$(pixi run -e vslamlab python -c "from path_constants import VSLAMLAB_BENCHMARK as B; print(B)" 2>/dev/null)
   pixi run -e vslamlab python scripts/write_frame_lists.py $B/SESOKO/sskall-full \
       $B/SESOKO/ssk16-full $B/SESOKO/ssk17-full $B/SESOKO/ssk18-full
   pixi run -e vslamlab python scripts/write_frame_lists.py $B/EIFFEL-TOWER/effall-full \
       $B/EIFFEL-TOWER/eff16-full $B/EIFFEL-TOWER/eff18-full $B/EIFFEL-TOWER/eff20-full \
       --frames scripts/effall-full_paper_frames.csv
   ```

3. **VPR distance matrices** (MegaLoc) of every combined sequence, written to
   `<VSLAMLAB_BENCHMARK>/<DATASET>/<sequence>/vpr-lab/D.npy`, where the experiments read them (`vpr_matrix`):

   ```bash
   pixi run vpr sesoko sskall-s01 sskall-s02 sskall-s03 sskall-s04 sskall-s05 sskall-full
   pixi run vpr eiffel-tower effall-full
   cd ../..
   ```

## Experiment Names

Experiments are named `exp_<scope>_<method>` (see [`experiments.py`](experiments.py)) and defined in the fork's
`configs/exp_*.yaml`; each experiment's `Config:` names the sequence list (`configs/config_*.yaml`) it runs on.

| Experiment | Sequences | What it is | Experiment file |
|---|---|---|---|
| `exp_sesoko-subsets_ours` | `sskall-s01` … `s05` | Ours | `exp_sesoko_subsets.yaml` |
| `exp_sesoko-subsets_colmap` | `sskall-s01` … `s05` | COLMAP: exhaustive SIFT, nothing learned | `exp_sesoko_subsets.yaml` |
| `exp_sesoko-subsets_sessions` | `ssk16-s01` … `ssk18-s05` | each survey alone, 3 repeats: the input of the post-hoc baselines | `exp_sesoko_subsets.yaml` |
| `exp_ablation-features_<features>-<matcher>` | `sskall-s05` | Ours with other cross-session features and matcher | `exp_ablation_features.yaml` |
| `exp_ablation-vpr_040` … `_100`, `exp_ablation-vpr_all-pairs` | `sskall-s05` | Ours with another VPR threshold (0.40 … 1.00), or learned matching on every pair | `exp_ablation_vpr.yaml` |
| `exp_sesoko-full_ours`, `exp_eiffel-full_ours` | `sskall-full`, `effall-full` | Ours | `exp_sesoko_full.yaml`, `exp_eiffel_full.yaml` |
| `exp_sesoko-full_ours-filtered`, `exp_eiffel-full_ours-filtered` | `sskall-full`, `effall-full` | Ours without cross-session pairs below 100 verified inliers, mapped again | made from Ours (Full Datasets) |
| `exp_sesoko-full_colmap`, `exp_eiffel-full_colmap` | `sskall-full`, `effall-full` | COLMAP | `exp_sesoko_full.yaml`, `exp_eiffel_full.yaml` |
| `exp_sesoko-full_sessions`, `exp_eiffel-full_sessions` | `ssk16-full` …, `eff16-full` … | each survey alone | `exp_sesoko_full.yaml`, `exp_eiffel_full.yaml` |

The ablations change one parameter of Ours on `sskall-s05`. In the features ablation, SuperPoint + LightGlue is Ours
itself and SIFT only is COLMAP. In the VPR ablation, 0.55 is Ours itself. Both are read from `exp_sesoko-subsets_*`.
The post-hoc baselines are written into the Ours run they are computed on (`<Ours run>/posthoc/`).
`experiments.LEGACY` records original names from old runs.

## Reproducing the Results

Throughout, `E` is the results folder and `R` an Ours run folder:

```bash
E=$(pixi run -e lightglue python -c "from paths import VSLAMLAB_EVALUATION as E; print(E)" 2>/dev/null)
```

### 1. Sesoko Subsets and Ablations

The reconstructions, from the fork (each command runs every experiment of its file; `--overwrite` replaces earlier
runs of those experiments):

```bash
cd baselines/VSLAM_LAB
pixi run vslamlab configs/exp_sesoko_subsets.yaml --overwrite      # Ours, COLMAP, per-survey runs on s01-s05
pixi run vslamlab configs/exp_ablation_features.yaml --overwrite   # 6 feature x matcher runs on s05
pixi run vslamlab configs/exp_ablation_vpr.yaml --overwrite        # 8 VPR thresholds and all pairs on s05
cd ../..
```

Each run writes its model (`colmap_00000/`) and a run report (`00000_run_report.yaml`: settings, pairs, registration,
per-stage runtime, peak memory, hardware) into its run folder.

### 2. Post-hoc Baselines on the Subsets

**Sim(3) and Sim(3) + BA** align the independent per-survey runs using Ours' own cross-session matches. They are
computed on each of the three per-survey repeats, and the repeat with the median Sim(3) + BA error is reported:

```bash
for k in 1 2 3 4 5; do
  R=$E/exp_sesoko-subsets_ours/SESOKO/sskall-s0$k
  for r in 0 1 2; do
    pixi run -e lightglue python posthoc/posthoc_same_evidence.py $R --survey exp_sesoko-subsets_sessions --repeat $r \
      && mv $R/posthoc $R/posthoc_r$r
  done
done
pixi run -e lightglue python posthoc/collect_posthoc_table.py $E/exp_sesoko-subsets_ours/SESOKO/sskall-s0{1..5}
```

For each subset, make the median repeat `M` the reported one, then run **COLMAP + ICP** on it and export the metric
per-survey clouds for BUFFER-X:

```bash
R=$E/exp_sesoko-subsets_ours/SESOKO/sskall-s01; M=2        # per subset
mv $R/posthoc_r$M $R/posthoc
pixi run -e lightglue python posthoc/posthoc_registration.py $R icp
pixi run -e lightglue python posthoc/posthoc_registration.py $R export
```

**COLMAP + BUFFER-X** runs in its own repository ([BUFFER-X](https://github.com/MIT-SPARK/BUFFER-X)) on the metric
clouds `$R/posthoc/metric/<survey>.ply`. The middle survey is the target (Sesoko: `ssk17`; Eiffel Tower: `eff18`) and
each other survey a source. Save each source's 4x4 transform (source to target) as `$R/posthoc/buffer/T_<source>.npy`,
check its direction (applying it should bring the source closer to the target than the identity or its inverse), note
BUFFER-X's data + model time for that pair from its log, then:

```bash
pixi run -e lightglue python posthoc/posthoc_registration.py $R buffer --buffer_s ssk16=<seconds> ssk18=<seconds>
```

Every post-hoc step scores its result immediately and adds it to `$R/posthoc/summary.yaml`, with its stage times.

<!-- ### 3. Full Datasets

The full datasets run exactly like the subsets, on a machine with enough GPU and system memory. Prepare the cameras 
and frame lists first (Datasets).

```bash
cd baselines/VSLAM_LAB
pixi run vslamlab configs/exp_sesoko_full.yaml --overwrite         # Ours, COLMAP, per-survey runs
pixi run vslamlab configs/exp_eiffel_full.yaml --overwrite
```

Ours is then **filtered**: its cross-session pairs with fewer than 100 verified inliers are removed and the model is
mapped again, into the `_ours-filtered` experiment (still in the fork):

```bash
for X in sesoko-full:SESOKO:sskall-full eiffel-full:EIFFEL-TOWER:effall-full; do
  IFS=: read SCOPE DATASET SEQ <<< "$X"
  pixi run -e colmap python Baselines/colmap/filter_cross_session_pairs.py \
      $E/exp_${SCOPE}_ours/$DATASET/$SEQ exp_${SCOPE}_ours-filtered --min_inliers 100
  pixi run -e colmap python Baselines/colmap/remap_colmap.py $E/exp_${SCOPE}_ours-filtered/$DATASET/$SEQ --remap
done
cd ../..
```

The post-hoc baselines use the same evidence as the filtered run (`--min_cross_inliers 100`) and repeat 0:

```bash
R=$E/exp_sesoko-full_ours-filtered/SESOKO/sskall-full
pixi run -e lightglue python posthoc/posthoc_same_evidence.py $R --survey exp_sesoko-full_sessions --repeat 0 --min_cross_inliers 100
pixi run -e lightglue python posthoc/posthoc_registration.py $R icp
pixi run -e lightglue python posthoc/posthoc_registration.py $R export      # then BUFFER-X as for the subsets
```

and the same for the Eiffel Tower (`exp_eiffel-full_ours-filtered/EIFFEL-TOWER/effall-full`,
`--survey exp_eiffel-full_sessions`). -->

### 3. Scoring

Ours, COLMAP and the ablations are scored into one csv per sequence, `$E/ablation_metrics_<sequence>.csv`, one row per
run (runs found by experiment-name prefix):

```bash
for k in 1 2 3 4; do
  pixi run -e lightglue python eval/collect_ablation_metrics.py exp_sesoko-subsets_ours exp_sesoko-subsets_colmap --sequence sskall-s0$k
done
pixi run -e lightglue python eval/collect_ablation_metrics.py exp_sesoko-subsets_ours exp_sesoko-subsets_colmap \
    exp_ablation-features_ exp_ablation-vpr_ --sequence sskall-s05
pixi run -e lightglue python eval/collect_ablation_metrics.py exp_sesoko-full_ours exp_sesoko-full_colmap --sequence sskall-full
pixi run -e lightglue python eval/collect_ablation_metrics.py exp_eiffel-full_ours exp_eiffel-full_colmap \
    --dataset EIFFEL-TOWER --sequence effall-full
```

| Result | Where |
|---|---|
| Reprojection error (median, mean) and annotated points scored | csv: `rpe_median_px`, `rpe_mean_px`, `n_scored` / `n_clicks` |
| Registration | csv: `registered` / `input_images`, `coverage_pct`, `sub_models` |
| 3D points shared by two or three surveys | csv: `points_3d`, `points_2plus_sessions`, `points_3_sessions` (and `_pct`) |
| Cross-session pairs (VPR candidates, matched, verified) | csv: `candidate_pairs`, `hybrid_pairs_kept`, `verified_cross_session_pairs` |
| Runtime and memory | csv: `time_total_with_vpr_s` (including the VPR matrix), `time_colmap_s`, `peak_ram_gb`, `peak_gpu_gb`; per stage in the run report |
| Post-hoc baselines | `$R/posthoc/summary.yaml` (`rows`: error, points; `runtime_s`, `registration_runtime_s`: stage times); all of them side by side: `posthoc/collect_posthoc_table.py $R` |

`eval/evaluate_rpe.py` scores any model on the annotations directly:
`pixi run -e lightglue python eval/evaluate_rpe.py --model <run>/colmap_00000 --csv reprojection/SESOKO/sskall-s01/*.csv`.
It looks up each clicked point's 3D point in a neighbourhood rather than through the model's own keypoints, so models
built from different features are scored on the same points.

## Annotation

The ground truth is a set of points clicked in both images of cross-session pairs, stored in
`reprojection/<DATASET>/<sequence>/evaluation_points_<years>.csv` (`img0`, `img1`, `uv_clicked`, `uv_groundtruth`).
The annotations used in the paper are included; to make new ones:

1. Choose image pairs (low VPR distance, spread across the surveys):
   `pixi run -e lightglue python eval/find_annotation_image_pairs.py SESOKO sskall-s05`
2. Click the points: `pixi run -e lightglue python eval/select_eval_points.py <run> --year_pair 2016-2017`. Each click
   in the query image is transferred to the other image by a homography and a fundamental matrix, and corrected by
   hand.
3. A second annotator: `eval/precompute_click_init.py --csv_dir <annotations> --image_dirs <images> --out <kit>` builds
   a portable kit, `pixi run -e annotate reclick` re-clicks it, and
   `eval/annotator_agreement.py --sequence_dir <annotations>` compares the annotators (`reprojection/SESOKO/sskall-s05/annotator_B/`).

## Checks and Visualization

- `eval/check_reference_poses.py <run>` fits the model's camera centres to the reference poses (Sesoko: vehicle
  navigation; Eiffel Tower: the dataset's poses), overall, per survey and split into two groups. It detects a folded
  model or two copies of the scene, which the annotated error cannot.
- `scripts/view_distance_matrix.py <D.npy>` shows a VPR distance matrix.
- Point cloud coloured by observing survey (one colour per survey, grey where shared):
  `pixi run -e lightglue python vis/color_pointcloud_sessions.py --model <run>/colmap_00000 --rgb_csv <run>/rgb_exp.csv --out <folder>`
- Rerun viewer: `pixi run -e rerun-viewer rerun-viewer "--run <run>"`
- Gaussian splats per survey: `pixi run -e lightglue export-session-splats "--run <run>"`; Nerfstudio training:
  `pixi run train-splatfacto "--run <run> --dry-run"`

## Per-Session Gaussian Splatting

Work in progress (branch `3dgs`). One Fast-PGSR model is trained per survey on that survey's images only, with the
joint run's camera poses, so all models share the joint world frame and can be rendered together without any
alignment. Fast-PGSR is a separate checkout with its own pixi env; set its path as `fastgs_root` in the config.

```bash
CFG=splat/configs/exp_sesoko-subsets_ours-fastpgsr.yaml
pixi run -e lightglue split-sessions "--config $CFG"   # undistorted per-survey datasets, 2 initialisations
pixi run -e lightglue run-sessions "--config $CFG"     # train, mesh, test metrics, cross-survey renders
pixi run -e lightglue rerun-viewer "--run <run> --splat-dir <OUT>/cross/pruned/splats"
```

- Input: the Ours run of `sequence` (`experiments.ours`); output: `<VSLAMLAB_EVALUATION>/<output_experiment>/<DATASET>/<sequence>/`
  (layout in `splat/common.py`). Add `--sequence sskall-s05` to either command for another subset.
- Initialisations: `pruned` (joint 3D points the survey sees at least twice) and `retri` (re-triangulated from the
  survey's own matches only: cross-survey pairs removed from a copy of the database, joint poses fixed).
- Per-dataset Fast-PGSR settings in scene units (position learning rate scaled to depth, mesh depth and voxel) are
  suggested in `<OUT>/<init>/<survey>/scene.yaml`; the config's `overrides` replace them.
- `<OUT>/cross/<init>/summary.yaml`: PSNR of each model at each survey's test views, and depth agreement between
  models (the alignment check, independent of appearance).

## Included Repositories

The following forked repositories are used:

- [COLMAP](https://colmap.github.io/) (through the VSLAM-LAB COLMAP baseline)
- [LightGlue](https://github.com/cvg/LightGlue)
- [Nerfstudio](https://github.com/Tobias-Fischer/nerfstudio)
- [VPR-methods-evaluation](https://github.com/gmberton/VPR-methods-evaluation) (MegaLoc, through the VSLAM-LAB VPR capability)
- [VSLAM-LAB](https://github.com/VSLAM-LAB/VSLAM-LAB)

## Citation

Thanks for using our work. You can cite it as:

```bibtex
@misc{gorry2026multisession3dreconstructionappearancechange,
      title={Long-Term Multi-Session 3D Reconstruction Under Substantial Appearance Change},
      author={Beverley Gorry and Tobias Fischer and Michael Milford and Alejandro Fontan},
      year={2026},
      eprint={2602.20584},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2602.20584},
}
```

We also encourage citing [COLMAP](https://colmap.github.io/), [LightGlue](https://github.com/cvg/LightGlue), [VSLAM-LAB](https://github.com/VSLAM-LAB/VSLAM-LAB), and [VPR-methods-evaluation](https://github.com/gmberton/VPR-methods-evaluation).

## Acknowledgements

This research was partially supported by funding from ARC Laureate Fellowship FL210100156 to MM and ARC DECRA Fellowship DE240100149 to TF. The authors acknowledge continued support from the Queensland University of Technology (QUT) through the Centre for Robotics.

We would particularly like to acknowledge the authors of [COLMAP](https://colmap.github.io/), [LightGlue](https://github.com/cvg/LightGlue), [VSLAM-LAB](https://github.com/VSLAM-LAB/VSLAM-LAB), and [VPR-methods-evaluation](https://github.com/gmberton/VPR-methods-evaluation).
