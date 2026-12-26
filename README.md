<div align="center">

# SHSE

### Short-Horizon Planning with Long-Horizon Guidance in Hierarchical World Models

Guojie Wang · Haitao Wang · Guowei Zou · Hejun Wu<br>
Sun Yat-sen University

[**Project page**](https://suooous.github.io/SHSE/) · [**Paper**](paper/SHSE_v41.pdf) · [**Videos**](website/videos) · [**中文**](README_zh.md)

**One short intermediate planning step, guided by a frozen long-horizon world model.**

</div>

![SHSE framework](website/assets/framework.svg)

SHSE optimizes a single L2 latent macro-action while retaining L3 endpoint guidance through dense cross-level projection. The world model and L1 executor remain frozen; no additional training is required. **SHSE-P** retains the upper target; **SHSE-R** refreshes it at the midpoint.

This release implements the **v41 author manuscript**. Later local research manuscripts are separate work. The original source/configuration snapshots remain available at [the historical commit](https://github.com/suooous/SHSE/tree/e920ad4d5a8f751cf232b7942efb0256f29f8568); the runtime uses a standalone package and one frozen H-JEPA backbone. [Implementation provenance](docs/provenance/implementation.json).

## Installation

Python **3.11** is required. Reading saved results needs only the standard library:

```bash
git clone https://github.com/suooous/SHSE.git
cd SHSE
python -m pip install -e .
shse results
```

For model evaluation on Linux/CUDA, install the matching PyTorch wheels and evaluation dependencies:

```bash
python -m pip install torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 \
  --index-url https://download.pytorch.org/whl/cu118
python -m pip install -e '.[eval,video]'
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
```

The dependency declarations reconstruct the reference stack; they are not an exact historical environment lock. See [installation](docs/INSTALL.md) for graphics libraries, runtime requirements and troubleshooting.

## Run a working example

Fetch the seed-42 checkpoint, its normalizer and the official task file. Downloads are SHA256-checked and reused when already valid:

```bash
shse assets fetch --environment fourroom --assets ./data
shse evaluate --environment fourroom --method shse_p \
  --checkpoint-seed 42 --tasks 0 --assets ./data \
  --output ./outputs/fourroom-smoke --max-steps 12 --record-video
```

The smoke run reaches the midpoint short L2 solve. It writes configuration, progress, trajectory, planner events, an observation video and a result receipt. Its status is `smoke_completed`; it is excluded from full-task statistics. The default per-task wall-clock limit is one hour and can be changed with `--max-seconds`. Existing task output directories are never overwritten. A file named `STOP` in the output root requests a stop before the next action.

Replace `fourroom` with `antmaze` or `pusht` after fetching that environment's assets. Public method names are `native`, `shse_p`, `shse_r`. Evaluation requires a CUDA GPU; AntMaze also requires NVIDIA EGL (the runner checks the renderer). To inspect a configuration without downloading or running anything:

```bash
shse evaluate --config configs/antmaze/shse_r.json \
  --tasks 0 --output ./outputs/preview --dry-run
```

## Reproduce the full-task experiments

```bash
shse assets fetch --environment antmaze --checkpoint-seeds 42 43 44 --assets ./data
shse evaluate --config configs/antmaze/shse_p.json \
  --checkpoint-seed 42 --assets ./data --output ./outputs/antmaze-shse-p-s42
shse results --directory ./outputs
```

Omitting `--max-steps` uses the original full episode budget. The configuration above selects tasks 0–49. Run the three methods and three checkpoint seeds in each environment. [Reproduction guide](docs/REPRODUCING.md) describes the exact matrix and provides a bounded launcher. `python scripts/reproduce.py --assets ./data --output ./outputs --dry-run` prints all 27 commands. Full paper reruns are expensive and are not triggered by installation or CI.

## Results

Success rate (%), 150 checkpoint–task outcomes per cell:

| Method | Visual AntMaze | FourRoom | Push-T |
| :--- | ---: | ---: | ---: |
| Native H-JEPA L3 | 74.00 | 91.33 | 10.67 |
| SHSE-P | **78.67** | 95.33 | **11.33** |
| SHSE-R | 78.00 | **96.67** | 10.00 |

The checkpoints are 42/43/44 on the same 50 tasks. Physical-step budgets are 350/210/90. Navigation intervals cluster by 50 tasks; overlapping Push-T windows cluster by 21 source episodes. AntMaze intervals include zero and the task panel was reused during development. FourRoom's unadjusted intervals exclude zero, while multiplicity-adjusted lower bounds reach zero. Push-T establishes no net benefit. See [protocol](docs/PROTOCOL.md) and [saved results](results/main.csv).

```bash
shse results                         # Read existing released results
python scripts/summarize_results.py  # Verify original CSV identities and saved intervals
python verify_materials.py           # Verify release bytes
```

## Simulation videos

[Native vs. SHSE-P: rescue](website/videos/antmaze-rescue.mp4) · [Counterexample](website/videos/antmaze-loss.mp4)

The videos restore recorded MuJoCo integration states and render them at higher resolution, with equal physical-step playback. They do not run a policy or step the simulator. The first case succeeds at step 222 under SHSE-P; the second retains a case where native succeeds and SHSE-P fails. These are post-hoc qualitative examples. See [video provenance and regeneration](docs/VIDEOS.md).

```bash
shse video --trajectory examples/trajectories/antmaze_comparison.npz \
  --case rescue --output ./outputs/antmaze-rescue.mp4
```

## Repository guide

```text
src/shse/              Core planner, guidance, state isolation and public CLI
  backbones/           Adapter for one frozen H-JEPA backbone
  evaluation/          Independent task loading, evaluation and receipts
  visualization/       Observation encoding and saved-state video rendering
  resources/           Packaged protocol configs, asset manifest, saved results
  _vendor/             One attributed H-JEPA source version for checkpoint compatibility
configs/               Named environment/method configurations
examples/trajectories/ Portable saved-state video examples and rendering scene
results/               Released per-task outcomes
website/               Static project page and videos; GitHub Pages workflow included
docs/                  Installation, protocol, reproduction and provenance
tests/                 Historical behavior comparison and release checks
paper/                 v41 manuscript, saved figures/tables and original evidence
```

The reference adapter in `tests/fixtures/` is a frozen test oracle, never used by the runtime. No evaluation reads an `Exxx` directory. See [migration and historical compatibility](docs/MIGRATION.md).

## Development

```bash
python -m pip install -e '.[dev]'
# Planner tests also need torch and numpy (included in the eval extra).
python -m pytest -q
python -m http.server 8000 --directory website
```

[Validation evidence](validation/README.md) distinguishes unit tests, bounded GPU smoke tests, historical trace comparisons and full task reproduction. No full 1,350-outcome rerun is claimed by the engineering checks.

## Citation and license

```bibtex
@misc{wang2026shse,
  title = {SHSE: Short-Horizon Planning with Long-Horizon Guidance in Hierarchical World Models},
  author = {Wang, Guojie and Wang, Haitao and Zou, Guowei and Wu, Hejun},
  year = {2026},
  howpublished = {Author manuscript},
  url = {https://github.com/suooous/SHSE}
}
```

SHSE software is MIT-licensed; see [LICENSE](LICENSE) for scope. The [H-JEPA license](third_party/H-JEPA-LICENSE) and original template notices are preserved. Manuscript and third-party figure rights are separate. We thank the [H-JEPA authors](https://github.com/kevinghst/H-JEPA) for their models, code and evaluation tasks.

Questions: [open an issue](https://github.com/suooous/SHSE/issues) or contact Hejun Wu at [wuhejun@mail.sysu.edu.cn](mailto:wuhejun@mail.sysu.edu.cn).
