# Migration from the historical evidence bundle

The public runtime is now `src/shse`; configs use `antmaze`, `fourroom`, `pusht` and `native`, `shse_p`, `shse_r`. It does not import historical worker/manager code or read experiment-number directories.

| Public name | Historical identifier | Meaning |
| --- | --- | --- |
| `native` | `B` | Locally paired native H-JEPA L3 |
| `shse_p` | `FIXED` | Persistent upper guidance, short L2 solve |
| `shse_r` | `N1` | Refreshed upper guidance, short L2 solve |

The original publication bundle is retained in Git commit `e920ad4d5a8f751cf232b7942efb0256f29f8568` and tag `archive/v41-evidence`. Repeated backbone trees and experiment orchestration snapshots are removed from the new default source layout. The v41 paper and original result data retain their bytes; semantic `results/main.csv` is derived from the original CSVs with a recorded hash mapping.

`tests/fixtures/reference_commitment.py` preserves the original algorithm source as a test oracle, with its SHA256 in `docs/provenance/implementation.json`. Tests compare actions, native state digests, side-call counts and action selection over multiple windows, terminal/short-budget/success conditions. They also verify state restoration on side-solver failure. The reference is never used by the installed runtime.

The production class removes unused feedback/release branches and their diagnostics while retaining the main-method operation order. It keeps the native-first path and diagnostic side computation, dense projection, cached-action interface, state restoration and original eligibility. A public `close()` method restores wrapped functions. The single vendored backbone preserves the runtime source bytes, with a hash manifest and upstream license. New evaluation orchestration replaces historical path-based receipts with portable assets and new per-task receipts.

The task bank and demonstration trajectories were exported read-only from existing records. No source `runs/` files were changed. The new software's engineering smoke tests and re-rendered videos are documented separately from the saved paper outcomes.
