# Code, data, and protocol map

This guide links the current v41 manuscript to the released historical implementations and saved evidence. All results described below are existing artifacts; the release helpers perform no new evaluation.

## Core implementation

| Component | Entry point | Purpose |
| :--- | :--- | :--- |
| SHSE interface | [E041 `commitment.py`](../reproducibility/v30_snapshot/runs/e041_fixed_feedback_controls_20261123_v1/code/commitment.py) | `Commitment`, including `solve`, `capture`, and `restore`; short L2 solve, projection, target timing, and planner-state handling |
| Paired AntMaze evaluation | [E041 `worker.py`](../reproducibility/v30_snapshot/runs/e041_fixed_feedback_controls_20261123_v1/code/worker.py) | Uses the shared interface and records per-task outcomes |
| Cross-environment application | [E045 code](../reproducibility/v30_snapshot/runs/e045_shse_cross_environment_20261123_v1/code) | FourRoom and Push-T application of fixed interface choices |
| Fixed-target continuation control | [E059 `worker.py`](../reproducibility/runs/e059_fixed_goal_continuation_20261128_v1/code/worker.py) | `solve_tail` and stricter continuation comparisons |
| Backbone and native planner | [E041 H-JEPA snapshot](../reproducibility/v30_snapshot/runs/e041_fixed_feedback_controls_20261123_v1/code/repo) | Frozen backbone implementation used by historical runners |
| Method specification | [Paper method](../paper/sections/03_method.tex) | Objective, temporal units, dense projection, and target schedule |

The code remains in experiment snapshots to preserve source provenance. These directories are not a newly refactored Python package. See [installation and integration constraints](INSTALL.md).

## Experiment snapshots

Names and dates identify historical experiment directories, not new launches.

| ID | Scope | Source/configuration | Saved evidence in this release |
| :--- | :--- | :--- | :--- |
| E040 | Initial AntMaze subgoal-commitment comparison | [Snapshot](../reproducibility/v30_snapshot/runs/e040_subgoal_commitment_20261122_v1) | Reused outcomes are retained in the E041 CSV |
| E041 | Persistent/refreshed guidance and feedback controls | [Snapshot](../reproducibility/v30_snapshot/runs/e041_fixed_feedback_controls_20261123_v1) | [CSV](../paper/data/e041_results.csv) |
| E042 | AntMaze interface controls | [Snapshot](../reproducibility/v30_snapshot/runs/e042_antmaze_interface_controls_20261123_v1) | [CSV](../paper/data/e042_results.csv), [JSON](../paper/data/e042_results.json) |
| E043 | FourRoom/Push-T native baselines | [Snapshot](../reproducibility/v30_snapshot/runs/e043_fourroom_pusht_baselines_20261123_v1) | [CSV](../paper/data/e043_results.csv), [JSON](../paper/data/e043_results.json) |
| E044 | Separate native-protocol sensitivity check | [Snapshot](../reproducibility/runs/e044_native_fourroom_pusht_20261123_v1) | [Full CSV](../reproducibility/runs/e044_native_fourroom_pusht_20261123_v1/RESULTS.csv), [summary](../paper/data/e044_results.json) |
| E045 | Cross-environment SHSE transfer | [Snapshot](../reproducibility/v30_snapshot/runs/e045_shse_cross_environment_20261123_v1) | [CSV](../paper/data/e045_results.csv), [JSON](../paper/data/e045_results.json) |
| E046 | Local horizon/continuation mechanism panel | [Snapshot](../reproducibility/v30_snapshot/runs/e046_shse_horizon_mechanism_20261124_v1) | [CSV](../paper/data/e046_results.csv), [JSON](../paper/data/e046_results.json) |
| E049 | Always-on short-search control | [Snapshot](../reproducibility/v30_snapshot/runs/e049_shse_always_20261126_v1) | Source/configuration included; standalone `RESULTS.csv`/`RESULTS.json` not included |
| E059 | Fixed-goal continuation follow-up | [Snapshot](../reproducibility/runs/e059_fixed_goal_continuation_20261128_v1) | [CSV](../paper/data/e059_results.csv), [JSON](../paper/data/e059_results.json), [provenance](../paper/data/E059_PROVENANCE.json) |

Each snapshot retains the configuration/manifests present in the exported package. Historical v30 README and parameter files describe that snapshot's state; they are not replacements for the current manuscript.

## Reconstruct the homepage result table

```bash
python scripts/summarize_results.py
```

This standard-library helper reads:

- E041 rows `B`, `FIXED`, and `N1` for AntMaze;
- E043 `fourroom_l3` and `pusht_l3` rows for the native L3 baseline;
- E045 `FIXED` and `N1` rows for FourRoom and Push-T;
- [statistics95_v19.json](../paper/data/statistics95_v19.json) for saved paired 95% intervals.

It validates source hashes against [PROVENANCE.json](../paper/data/PROVENANCE.json) and [STATISTICS95_PROVENANCE.json](../paper/data/STATISTICS95_PROVENANCE.json). Each selected method/environment must have exactly checkpoints 42/43/44 × task IDs 0–49, without duplicates. Saved interval means must match the count-derived differences. No new bootstrap is performed.

## Protocol and statistical units

The paired local evaluation uses 50 official tasks with three frozen checkpoints per environment. `B` denotes locally reproduced native H-JEPA L3, `FIXED` denotes SHSE-P, and `N1` denotes SHSE-R. A checkpoint seed identifies a fixed pretrained model; it does not turn the panel into 150 independent task samples.

| Environment | Episode budget (physical steps) | Cluster unit for saved full-task intervals |
| :--- | ---: | :--- |
| Visual AntMaze medium-stitch | 350 | 50 tasks, retaining all three checkpoints per task |
| FourRoom | 210 | 50 tasks, retaining all three checkpoints per task |
| Push-T | 90 | 21 source episodes, retaining their overlapping task windows |

The paper reports unadjusted paired 95% cluster-bootstrap percentile intervals with 10,000 draws. FourRoom's unadjusted intervals exclude zero, but multiplicity-adjusted lower bounds reach zero. AntMaze's task panel was reused during development, so it is not independent held-out confirmation. Push-T establishes no net benefit. See the [experimental section](../paper/sections/04_experiments.tex) and [protocol appendix](../paper/sections/08_appendix.tex) for solver settings and qualifications.

E044 is a separate 450-outcome native-protocol sensitivity check and is not pooled into paired `B`. E046 contains local branch outcomes rather than independent full-task evaluations. E059 reuses E046 T/R branches where specified; reused branches must not be counted as newly collected independent evidence. Author-reported LeWM/HWM numbers provide unpaired context and are not the homepage's paired baseline.

## Included and external assets

**Included:** current PDF and LaTeX, saved figures/tables, result CSV/JSON files listed above, statistical snapshots, source/configuration manifests, task/asset hashes, and [selected case frames](../paper/data/case_frames.npz) / [case trajectories](../paper/data/case_trajectories.npz) used in visualizations.

**External or incomplete:** pretrained weights, full processed task-bank tensors, all raw trajectories/logs, all parent-run receipts, and the original installed environment. E049's standalone result tables are absent. Upstream weights/tasks are linked in [INSTALL.md](INSTALL.md#checkpoints-and-task-assets); asset names alone do not establish historical byte identity.

Figure and case provenance is retained under [paper/data](../paper/data). Original paper files and historical source/result bytes are preserved by this documentation update.

## Integrity and provenance

```bash
python verify_materials.py
python reproducibility/v30_snapshot/verify_package.py
```

The root [MANIFEST_SHA256.json](../MANIFEST_SHA256.json) identifies release files. [UPLOAD_PROVENANCE.json](../UPLOAD_PROVENANCE.json) documents the initial source export; subsequent documentation and helper additions are recorded by Git history and the updated release manifest. The original v30 manifest continues to cover its unchanged snapshot files.

Integrity checks verify bytes. They do not validate a fresh simulator run or substitute for reconstructing the evaluation protocol.
