# Implementation and configuration snapshots

`v30_snapshot/` is the previously prepared author-held package, preserved byte
for byte. It contains the E040/E041/E042/E043/E045/E046/E049 implementations,
frozen configurations, saved statistics, optimizer/seed specifications, and
asset hashes. Its README and parameter descriptions are historical v30 records.
Its local integrity checker remains usable after this export.

`runs/` adds E044 native-protocol sensitivity and E059 fixed-target continuation
source/configuration snapshots. The current paper's E059 results and provenance
are also available under `../paper/data/`.

The original files retain historical absolute paths, parent-run imports and
references to external checkpoints/task banks. Before any fresh evaluation,
provide those assets, reconstruct dependencies, and adapt paths. We have not
validated these archives as a turnkey standalone evaluator. No checkpoint,
task-bank/trajectory tensor, environment installation, active job, or new
experimental result is included in this release.

Snapshot file hashes identify the actual source content; no upstream source
commit is inferred. Added upstream LICENSE copies sit outside the original
v30 manifest; the original manifest-covered files remain unchanged.
