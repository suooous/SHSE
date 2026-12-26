# Contributing

Use Python 3.11. Install the package with the evaluation and development extras, then run `python -m pytest -q`. Planner changes must preserve the frozen reference tests or explain a deliberate new protocol/version. Keep the bundled H-JEPA source unchanged unless a separately documented compatibility update is necessary.

For a bug report, include the SHSE version/commit, environment and method, exact command, OS, GPU/driver, package versions, result receipt and traceback. For AntMaze, include the recorded graphics vendor/renderer. Do not attach credentials or large private checkpoints. A dry-run plan is often enough to diagnose path/configuration errors.

GPU integration checks should be bounded and use a new output directory. Do not add training or full-matrix evaluation to default tests/CI. Saved paper results and historical sources remain immutable evidence; new evaluations use separate output directories. Run `python scripts/refresh_manifest.py` after intentional tracked-file changes and `python verify_materials.py` before submitting.

The static site uses local HTML/CSS/JavaScript and media; no Node build is required. Preview with `make preview`. Check keyboard navigation, mobile width, video playback and `python scripts/check_site.py` for website changes.
