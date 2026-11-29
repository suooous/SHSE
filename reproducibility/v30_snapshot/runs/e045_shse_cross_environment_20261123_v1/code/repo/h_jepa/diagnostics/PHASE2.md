# Stage-two controlled evaluation

Frozen output root: `/home/wgh/wgj/hjepa_data/subgoal_stage2_20261023`.
The protocol, 50 full simulator snapshots, task/GPU assignment, source/checkpoint
hashes, and supplementary repeat protocol are stored there. This is a new
controlled evaluation, not a direct rerun of the historical success rates.

`subgoal_phase2.py` reuses the stage-one logging/restoration helpers, loads the
requested checkpoint, and seeds global and per-level planner generators with
`checkpoint_seed + task`. Every episode restores the same task bank, verifies
full context/RNG equality and actual CUDA/EGL binding, and saves 350 steps plus
all planning snapshots. Offline measurement runs after each episode, with the
original selected prediction's MSE checked against the optimizer's final cost.

Two durable workers are launched by the output directory's `run_worker.sh 0`
and `run_worker.sh 3`. Each covers 25 tasks per checkpoint, followed by 5 repeat
tasks per checkpoint. Assignment is frozen in `jobs.json`; repeating the same
command resumes completed work. A per-GPU file lock prevents duplicate workers.
Do not rerun the bank generator in this frozen output directory. Tasks 0/5/9
reuse the complete stage-one contexts; the other 47 use newly frozen contexts.

Each completed task has a raw `_trace.pt`, episode `.json`, device
`_environment.json`, offline `_measure.json`/`.pt`, and `_validation.json`.
The last file marks an episode whose execution AND measurement both passed.
`STATUS.json` reports validated counts. Worker process identifiers and logs are
also saved. `supervise.py` refreshes the report after ten new completions and
performs the final report/audit only after all 150 baseline and 30 repeated
runs have validated. A failure is recorded as `needs_attention`, not completion.

To refresh an interim report, use:

```bash
/home/wgh/miniconda3/envs/hjepa/bin/python \
  /home/wgh/wgj/H-JEPA/h_jepa/diagnostics/subgoal_phase2_report.py
```

Add `--final` only after 150+30 validated runs. It checks all original source,
checkpoint, and input hashes, full starting context, 350-step completeness,
GPU assignment, and paired repeat initial context/RNG; it creates the case
figures and `FINAL_VALIDATION.json`/`REPEAT_VALIDATION.json`.

Main metrics include only ordinary generated goals with full horizons and no
termination/goal substitution. L2-to-L1 execution is aligned at 10 environment
steps; L3-to-L2 is prediction-only in the original receding-horizon trajectory.
Residual ratios quantify latent progress, not binary physical reachability.
Confidence intervals resample task IDs, retaining fixed checkpoints within
each task; repeats are not additional independent observations.
