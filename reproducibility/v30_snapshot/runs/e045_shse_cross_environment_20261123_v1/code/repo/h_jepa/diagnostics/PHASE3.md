# Stage-three fixed-goal branches

Output root: `/home/wgh/wgj/hjepa_data/subgoal_stage3_20261024`.
The full protocol, sample and hashes are frozen in `PROTOCOL.md`,
`selection.json`, and `protected_manifest.json`. The 120 states come from 89
episodes and 45 task IDs, with 40 states per checkpoint and at most two per
episode. Paired branches remain on the baseline state's physical GPU.

`subgoal_phase3_prepare.py` must not be rerun in the frozen directory.
`subgoal_phase3_engine.py` implements fixed 10/20-step goals and exact remaining
deadlines. B continues the live AdamW optimizer for the original solve's actual
iteration count; C adds an independent initialization with the same iteration
count. Both keep A as a candidate. L3 search interventions affect L2; downstream
L1 decomposition retains its original budget. D replans after half the deadline.

Each state has 32 branch `.pt`/`.json` pairs and two witness files, one per
interface. Witness files include three legal-action physical executions and the
fixed first endpoint target. `COMPLETE.json` appears only after all per-state
checks pass. Failed states keep their completed branch files for resumption.
The worker catches failures and records them in `worker_gpu{0,3}.json`.

`run_worker.sh GPU --pilot` runs that GPU's fixed pilot subset. `supervise.py`
waits for all ten states, runs the independent pilot audit, starts the remaining
workers, refreshes interim summaries and performs the final audit. Full workers
require `PILOT_VALIDATION.json`. Per-GPU file locks prevent concurrent workers.
Check existing processes and `STATUS.json` before launching a resumed worker.

CPU reporting uses the hjepa conda Python:

```bash
/home/wgh/miniconda3/envs/hjepa/bin/python h_jepa/diagnostics/subgoal_phase3_report.py
/home/wgh/miniconda3/envs/hjepa/bin/python h_jepa/diagnostics/subgoal_phase3_details.py
```

The first script accepts `--pilot` or `--final` for independent raw-output
audits; the second accepts `--final` after the final audit, generating figures
and examples. Interim reports are labeled incomplete. Reports exclude ordinary
pairs crossing task termination, including reachable targets whose evidence
crosses termination, and retain all-row sensitivity summaries.

Task bootstrap averages repeats within state, states within episode, and fixed
checkpoints within task ID. It does not treat 3840 branch executions as independent
observations. Sampling is for mechanism analysis, not population prevalence.
Both absolute MSE and normalized residuals are retained; there is no calibrated
binary physical attainability threshold. Legal witness macro-actions outside
the L2 solver's domain must not be labeled simple optimizer failures.
