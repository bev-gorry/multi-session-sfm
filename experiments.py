"""Experiment names: the one place that says which experiment holds which result.

A run folder is <VSLAMLAB_EVALUATION>/<experiment>/<DATASET>/<sequence>. Experiments are named exp_<scope>_<method>:

  scope    sesoko-subsets (sskall-s01..s05), sesoko-full (sskall-full), eiffel-full (effall-full)
  method   ours            Ours, joint reconstruction with VPR-selected learned cross-session matches
           ours-filtered   full datasets: Ours after dropping cross-session pairs with < 100 verified inliers and
                           mapping again (the reported Ours run, and the run its post-hoc baselines are computed on)
           colmap          COLMAP, exhaustive SIFT over all pairs, nothing learned
           sessions        each session reconstructed alone (the input of the post-hoc baselines)
           mapanything     MapAnything
           ours-fastpgsr   per-session Fast-PGSR models on the Ours run's poses (splat/, not a reconstruction)

Ablations on sskall-s05 (all else as Ours):
  exp_ablation-features_<features>-<matcher>   features x matcher; SuperPoint + LightGlue is Ours itself and
                                               SIFT only is COLMAP, so those two rows read exp_sesoko-subsets_*
  exp_ablation-vpr_<threshold>                 VPR threshold (040 = 0.40, ..., 100 = every cross-session pair); 0.55
                                               is Ours itself
  exp_ablation-vpr_all-pairs                   learned matching on every image pair, same-session included

The VSLAM-LAB experiment files that create these are baselines/VSLAM_LAB/configs/exp_*.yaml; the post-hoc baselines
(Sim(3), Sim(3) + BA, ICP, BUFFER-X) are written into the Ours run they are computed on (<run>/posthoc/).

LEGACY maps the new names to the experiment folders of the original runs, which used shorter codes;
legacy_names() lets the scoring tables (ablation_metrics_<sequence>.csv, rows named by experiment) be read under the
new names too.
"""

SUBSETS = [f"sskall-s0{k}" for k in range(1, 6)]
FULL = ["sskall-full", "effall-full"]
SCOPE = {**{s: "sesoko-subsets" for s in SUBSETS}, "sskall-full": "sesoko-full", "effall-full": "eiffel-full"}
DATASET = {**{s: "SESOKO" for s in SUBSETS}, "sskall-full": "SESOKO", "effall-full": "EIFFEL-TOWER"}

ABLATION_SEQUENCE = "sskall-s05"
# features x matcher (the experiment name's suffix); SuperPoint + LightGlue (Ours) and SIFT only (COLMAP) not repeated
FEATURES = ["superpoint-bruteforce", "aliked-lightglue", "aliked-bruteforce", "sift-lightglue", "sift-bruteforce",
            "orb-bruteforce"]
# VPR thresholds x 100; 055 (Ours' threshold) not repeated
VPR_THRESHOLDS = ["040", "045", "050", "060", "065", "070", "080", "100"]


def experiment(sequence: str, method: str) -> str:
    """exp_<scope>_<method> of a combined sequence, e.g. experiment("sskall-s01", "ours") = exp_sesoko-subsets_ours."""
    return f"exp_{SCOPE[sequence]}_{method}"


def ours(sequence: str) -> str:
    """The reported Ours experiment of a sequence: the filtered run on the full datasets."""
    return experiment(sequence, "ours-filtered" if sequence in FULL else "ours")


def ablation_features(name: str) -> str:
    return f"exp_ablation-features_{name}"


def ablation_vpr(threshold: str) -> str:
    return f"exp_ablation-vpr_{threshold}"


# ---------------------------------------------------------------------------------------------------------------------
# Legacy names: (new experiment, DATASET, original experiment, entries of <original>/<DATASET>/ to link, None = all)
LEGACY = [
    ("exp_sesoko-subsets_ours", "SESOKO", "exp_x1_ssk_subsets_ours", SUBSETS[:4]),
    ("exp_sesoko-subsets_ours", "SESOKO", "exp_a1_s05_superpoint_lightglue", ["sskall-s05"]),
    ("exp_sesoko-subsets_colmap", "SESOKO", "exp_x1_ssk_subsets_colmap", SUBSETS[:4]),
    ("exp_sesoko-subsets_colmap", "SESOKO", "exp_a1_s05_sift_only", ["sskall-s05"]),
    ("exp_sesoko-subsets_sessions", "SESOKO", "exp_x5x6_ssk_subsets_posthoc", None),
    ("exp_sesoko-subsets_mapanything", "SESOKO", "exp_mapanything", SUBSETS),
    ("exp_sesoko-full_ours", "SESOKO", "exp_ssk_full_joint", None),
    ("exp_sesoko-full_ours-filtered", "SESOKO", "exp_ssk_full_joint_cs100", None),
    ("exp_sesoko-full_colmap", "SESOKO", "exp_ssk_full_colmap", None),
    ("exp_sesoko-full_sessions", "SESOKO", "exp_x5x6_ssk_full_posthoc", None),
    ("exp_sesoko-full_mapanything", "SESOKO", "exp_mapanything", ["sskall-full"]),
    ("exp_eiffel-full_ours", "EIFFEL-TOWER", "exp_eff_full_ours", None),
    ("exp_eiffel-full_ours-filtered", "EIFFEL-TOWER", "exp_eff_full_ours_cs100", None),
    ("exp_eiffel-full_colmap", "EIFFEL-TOWER", "exp_eff_full_colmap", None),
    ("exp_eiffel-full_sessions", "EIFFEL-TOWER", "exp_x5x6_eff_full_posthoc", None),
    ("exp_eiffel-full_mapanything", "EIFFEL-TOWER", "exp_mapanything", ["effall-full"]),
    *[(ablation_features(f), "SESOKO", f"exp_a1_s05_{f.replace('-', '_')}", [ABLATION_SEQUENCE]) for f in FEATURES],
    # the original VPR ablation also ran 0.55 itself (another seed than the Ours run); legacy only, so the original
    # VPR and scalability results are reproduced exactly. New runs read Ours instead (vpr_ours_candidates).
    *[(ablation_vpr(t), "SESOKO", f"exp_a2_s05_vpr{t}", [ABLATION_SEQUENCE]) for t in VPR_THRESHOLDS + ["055"]],
    (ablation_vpr("all-pairs"), "SESOKO", "exp_a2_s05_allpairs", [ABLATION_SEQUENCE]),
]


def legacy_names(exp: str, sequence: str) -> list[str]:
    """The original experiment names that hold the new experiment's run of this sequence (usually one)."""
    return [old for new, _, old, entries in LEGACY if new == exp and (entries is None or sequence in entries)]


def vpr_ours_candidates() -> list[str]:
    """Experiments for the VPR threshold of Ours (0.55) on the ablation sequence, in order of preference: the original
    runs' own 0.55 run (exists only as a legacy link), else Ours."""
    return [ablation_vpr("055"), ours(ABLATION_SEQUENCE)]
