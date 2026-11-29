# Paper figures — v21 visual restructure

The current paper uses six figures, all regenerated from saved evidence or method schematics. Original user-supplied files remain unchanged.

| Figure | Active file | Content |
| --- | --- | --- |
| 1 | `framework_v21.pdf` | Native two-step L2 versus explicit short/dense SHSE; frozen data flow |
| 2 | `projection_timing_v21.pdf` | Native/dense temporal projection and persistent/refreshed target times |
| 3 | `main_results_v21.pdf` | Success and checkpoint points in three environments; paired rescue/loss counts and existing 95% CIs |
| 4 | `ablation_results_v21.pdf` | Joint horizon/projection factor × target policy; paired interface/release contrasts |
| 5 | `execution_diagnostics_v21.pdf` | Original rescue paths/observations with audited intervention times; all 19 rescues and 12 losses in the saved tracking audit |
| 6 | `continuation95.pdf` | Existing continuation protocol and paired 95% forest plot, with unified estimate colors |

Each active PDF has editable SVG and PNG counterparts. Rebuild with:

```bash
make figures FIGURE_PYTHON=/home/wgh/miniforge3/envs/hwm/bin/python
```

`VISUAL_RESTRUCTURE_PROVENANCE.json` records source hashes and outputs for Figures 1–5; `CONTINUATION95_PROVENANCE.json` records Figure 6. Numeric plotting evidence is `notes/visual_restructure_v21_20261126/PLOT_EVIDENCE.json`. Confidence intervals are inherited from `data/statistics95_v19.json`; no new intervals or evaluation runs are generated.

Figure 5 uses the same checkpoint 42/task 8 rescue, native failure by step 350 versus SHSE success at 222. Diamonds mark step 10, and open orange circles mark subsequent selected SHSE calls from the audited `EVENTS.csv`. Six original 64×64 observations remain at native t=10/100/345 and SHSE t=10/100/160. The clear t=160 frame precedes success; it is not labeled as a terminal observation. The tracking panel includes every saved rescue/loss case, with error measured against the same stored target at the first intervention's original deadline. It conditions on discordant outcomes and is not a sample of all episodes.

`Figue1.png`, `Figue3_v1.png`, `execution_cases.*`, `continuation_effects.*`, and `shse_interface.*` are retained historical assets. The user request for the v21 restructure supersedes earlier instructions in this README to keep the old Figure 1 active. Its original bytes remain intact. Figure 6 retains the original protocol crop from `Figue3_v1.png`; no scientific values change.

`CASE_FRAME_SELECTION.json`, `MAZE_GEOMETRY.json`, `data/CASE_PROVENANCE.json` and `data/CASE_FRAMES_PROVENANCE.json` retain original paths, frame times, geometry and source hashes. No simulator rendering, model forward, rollout, or state reconstruction is performed.
