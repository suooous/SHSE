# Published protocol and interpretation

This release targets the v41 SHSE author manuscript, not the later ICME research manuscript. Native H-JEPA L3 is the locally reproduced paired baseline, not an unpaired author-reported number.

| Environment | Tasks | Checkpoints | Physical-step budget | L1/L2/L3 candidates |
| --- | ---: | --- | ---: | --- |
| Visual AntMaze medium-stitch | 50 | 42/43/44 | 350 | 100/100/400 |
| FourRoom | 50 | 42/43/44 | 210 | 50/200/200 |
| Push-T | 50 | 42/43/44 | 90 | 25/50/200 |

All solvers retain 90 optimization steps and the original per-level learning rates. Environment YAML files are bundled under `src/shse/resources/`; user-facing method/task selections live in `configs/`. Inspect those files for exact settings; the table is an orientation, not a replacement for the configuration.

A guidance window is 20 physical steps with a decision at its 10-step midpoint. One short L2 macro-action is executed by L1 as two cached five-step blocks. SHSE-P retains the earlier L3 target; SHSE-R uses the refreshed target. Eligibility, terminal handling, native fallback, dense cross-level endpoint projection, random streams, buffers and optimizer initialization follow the frozen reference. The public adapter exposes the three main methods; the old feedback and release ablations remain in the historical Git commit, not in the default runtime.

AntMaze uses the 50 archived initialized states, shared across checkpoints, to retain the original task initialization. These published states are part of the package and carry a source-hash map. FourRoom uses its task-provided environment seed; Push-T uses seed 42 + task index. The seed column overlay is constructed in memory without changing the downloaded original task file. Planner random seeds are checkpoint seed + task index.

Saved inference uses 10,000 paired cluster-bootstrap draws. Navigation clusters by task and keeps the three checkpoint outcomes together. Push-T tasks overlap within 21 source episodes, which form the independent clusters. The 150 checkpoint-task outcomes are not 150 independent tasks. Full-task intervals are distinct from local mechanism branch analyses. See the original manuscript and saved statistical artifacts for multiplicity and exploratory comparisons.

AntMaze's task panel was used during method development and its paired intervals include zero. FourRoom's unadjusted paired intervals exclude zero, but adjusted lower bounds reach zero. Push-T establishes no net benefit. Selected videos are qualitative and do not change these conclusions. The historical native-protocol sensitivity panel and local continuation branches are separate evidence and are not pooled into the main table.
