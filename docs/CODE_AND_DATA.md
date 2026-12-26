# Code and data map

Start at [README](../README.md), [reproduction](REPRODUCING.md) and [protocol](PROTOCOL.md).

- Core method: `src/shse/planner.py` (`SHSEPlanner`), `guidance.py`, `state.py`.
- Backbone: `src/shse/backbones/hjepa.py`, one fixed source under `src/shse/_vendor`.
- Fresh evaluation: `src/shse/evaluation/runner.py`; no parent-run artifacts required.
- Assets: `src/shse/resources/assets.json`; initialized AntMaze state bank and source-hash map.
- Public main-table outcomes: `results/main.csv`; original CSV/JSON/statistics preserved under `paper/data`.
- Source/behavior mapping: [MIGRATION.md](MIGRATION.md) and [provenance](provenance/implementation.json).
- Video export: `src/shse/visualization/video.py`, `examples/trajectories`, [VIDEOS.md](VIDEOS.md).
- Manuscript: `paper/SHSE_v41.pdf`, LaTeX sections and saved tables/figures.
- Website: `website/`; [deployment](PUBLISHING.md).

Historical experiment-specific controls, managers and repeated backbone snapshots remain accessible through the fixed historical Git commit. They are not required by the public runner. Original provenance files may retain old absolute paths as historical evidence; these are not dereferenced by fresh evaluation.
