# Reproducing the v41 experiments

The public runner uses one frozen H-JEPA source and needs only the released asset manifest, model/normalizer files, official tasks and the bundled AntMaze initialized-state bank. It reads no parent experiment receipts. Install as described in [INSTALL.md](INSTALL.md).

## 1. Inspect the release

```bash
python verify_materials.py
shse results
python scripts/summarize_results.py
```

These reconstruct saved counts, identities and saved confidence intervals without evaluating a model.

## 2. Fetch assets and run a bounded smoke test

```bash
shse assets fetch --environment antmaze --checkpoint-seeds 42 --assets data
shse evaluate --environment antmaze --method shse_r --tasks 0 \
  --assets data --output outputs/antmaze-smoke --max-steps 12 --max-seconds 900
```

Smoke tests are explicit engineering runs and are excluded by `shse results --directory`. They do not establish full-episode performance.

## 3. Run full-task evaluations

The matrix is 3 environments × 3 methods × checkpoint seeds 42/43/44 × tasks 0–49 = 1,350 outcomes. Each per-task process path is sequential within its CLI command. Default budgets are 350 AntMaze, 210 FourRoom and 90 Push-T physical steps. Planning candidates and optimizer settings are preserved in the packaged environment YAMLs. `native` retains the historical diagnostic side computation with restored state and returns only native actions; wall time is therefore not a stripped baseline benchmark.

```bash
shse assets fetch --environment antmaze --checkpoint-seeds 42 43 44 --assets data
shse assets fetch --environment fourroom --checkpoint-seeds 42 43 44 --assets data
shse assets fetch --environment pusht --checkpoint-seeds 42 43 44 --assets data
python scripts/reproduce.py --assets data --output outputs/paper --dry-run
# Explicitly execute the printed finite matrix:
python scripts/reproduce.py --assets data --output outputs/paper --run
shse results --directory outputs/paper
```

The launcher stops at the first failed command, launches no training and performs no automatic retries. It does not download automatically. Existing task output directories are rejected. To use multiple GPUs, invoke disjoint environment/method/seed configurations yourself with `CUDA_VISIBLE_DEVICES`; the launcher does not create an unbounded queue.

## 4. Read outputs

Each task writes `config.json`, `progress.json`, `trajectory.pt`, `events.pt`, `result.json` and optionally `observations.npz` / `rollout.mp4`. The result receipt records checkpoint SHA256, method, task, physical steps, status, runtime and state-restoration checks. `completed` is a full-budget result; `smoke_completed`, `failed` and interrupted runs are excluded from summaries. Errors remain in the receipt and CLI exit status.

Check task/checkpoint identities before comparing counts. `shse results --directory` writes a descriptive CSV and excludes partial runs; it does not compute a new confidence interval. The exact archived intervals and their source maps remain in `paper/data` and are read by `scripts/summarize_results.py`.

## Validation scope

See [validation/README.md](../validation/README.md) for what was actually executed. The new package is tested against the frozen adapter and bounded historical prefixes. The original published outcome matrix is preserved; engineering acceptance is not a fresh full-matrix confirmation. A different GPU, simulator build or renderer may lead to long-horizon numerical drift even when short-prefix checks pass.
