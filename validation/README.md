# Release validation

The authoritative machine-readable results are in this directory. This is engineering acceptance for the standalone v41 implementation, not a new full scientific evaluation.

- Unit/reference tests compare the public planner against the frozen source for all three main methods, multiple windows, terminal and success conditions, short budgets, and state restoration after exceptions.
- Bounded GPU smoke tests load real checkpoint42 models and execute the first 12 physical steps of task0 in each environment. They cover a midpoint short L2 solve. Status is `smoke_completed`; these runs are not included in paper outcomes.
- Historical prefix comparisons check actual saved actions/states where run; scope is recorded in the acceptance report.
- Browser checks cover four viewport widths, four published paper figures, figure enlargement and zoom, keyboard tab controls, mobile navigation, both video comparisons and clipboard copying. See `scripts/check_site_browser.py` for a repeatable check.
- README checks cover English/Chinese images, local links, anchor navigation, collapsed evaluation setup and desktop/mobile layout in a local Markdown preview. This is an approximation of GitHub rendering, not a live GitHub screenshot.
- Installed-wheel checks run from an unrelated directory and validate packaged resources and imports.
- Release integrity checks preserve original paper/result hashes and verify all manifest-covered bytes.

Existing data were reused for video rendering. No new training or full 1,350-outcome rerun was launched. The engineering output directories remain outside the public source tree. GitHub authentication and deployment are reported independently in `ACCEPTANCE_zh.md`.
