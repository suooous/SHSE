<div align="center">

# SHSE

### Short-Horizon Planning with Long-Horizon Guidance<br>in Hierarchical World Models

[Guojie Wang](https://scholar.google.com/citations?user=X5e0UiQAAAAJ) · Haitao Wang · Guowei Zou · Hejun Wu<br>
Sun Yat-sen University

[![arXiv](https://img.shields.io/badge/arXiv-2612.47561-b31b1b.svg)](https://arxiv.org/abs/2612.47561)

[**Paper**](https://arxiv.org/pdf/2612.47561) · [**Project page**](https://suooous.github.io/SHSE/) · [**Videos**](#simulation-videos) · [**中文**](README_zh.md)
</div>

<p align="center">
  <a href="paper/SHSE_v41.pdf"><img src="assets/framework.jpg" width="100%" alt="The paper's SHSE framework: a one-step L2 solve scores its endpoint against an L3 latent goal through dense projection, with a frozen L1 executor."></a>
</p>

**Short-Horizon Subgoal Execution (SHSE)** focuses intermediate planning on the next executable segment while preserving long-horizon latent guidance. It reuses a frozen three-level H-JEPA model and requires no additional training. **SHSE-P** retains the upper-level target; **SHSE-R** refreshes it at the window midpoint.

[Quick start](#quick-start) · [Results](#results) · [Reproduction](#reproduction) · [Documentation](#documentation) · [Citation](#citation)

## Simulation videos

<table>
  <tr>
    <th width="50%">A rescued trajectory · task 08</th>
    <th width="50%">A counterexample · task 26</th>
  </tr>
  <tr>
    <td><a href="website/videos/antmaze-rescue.mp4"><img src="website/videos/antmaze-rescue.jpg" alt="Video cover: native H-JEPA and SHSE-P on AntMaze task 8."></a></td>
    <td><a href="website/videos/antmaze-loss.mp4"><img src="website/videos/antmaze-loss.jpg" alt="Video cover: native H-JEPA and SHSE-P on AntMaze task 26."></a></td>
  </tr>
  <tr>
    <td>Native: failure at 350<br>SHSE-P: success at 222<br><a href="website/videos/antmaze-rescue.mp4">Open video</a></td>
    <td>Native: success at 219<br>SHSE-P: failure at 350<br><a href="website/videos/antmaze-loss.mp4">Open video</a></td>
  </tr>
</table>

These post-hoc AntMaze examples use the same checkpoint and physical-step timeline. Videos render existing MuJoCo states without a policy call or physics step. Playback does not measure planning speed. [Source and regeneration](docs/VIDEOS.md) · [Project-page player](https://suooous.github.io/SHSE/#demos).

## Quick start

Use **Python 3.11**. Inspecting the released results needs no GPU or model download:

```bash
git clone https://github.com/suooous/SHSE.git
cd SHSE
python -m pip install -e .
shse results
```

To evaluate a model, install the CUDA dependencies, fetch the verified assets and run one bounded example:

<details>
<summary>Evaluation setup and a 12-step example</summary>

```bash
python -m pip install torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 \
  --index-url https://download.pytorch.org/whl/cu118
python -m pip install -e '.[eval,video]'
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl

shse assets fetch --environment fourroom --assets ./data
shse evaluate --environment fourroom --method shse_p \
  --checkpoint-seed 42 --tasks 0 --assets ./data \
  --output ./outputs/fourroom-smoke --max-steps 12 --record-video
```

Evaluation requires Linux and CUDA; AntMaze additionally requires NVIDIA EGL. The 12-step example reaches the midpoint short L2 solve and writes configuration, trajectories, events, video and a result receipt. Its `smoke_completed` status is excluded from full-task statistics. Existing task outputs are never overwritten. Use `--max-seconds` to bound per-task wall time, or a `STOP` file in the output root to stop before the next action.

The dependency declarations reconstruct the reference stack and are not an exact historical lock. See [installation and troubleshooting](docs/INSTALL.md) for driver requirements, constraints, asset caching and download endpoints.

</details>

You can inspect a configuration without importing a model or starting a simulator:

```bash
shse evaluate --config configs/antmaze/shse_r.json \
  --tasks 0 --output ./outputs/preview --dry-run
```

## Results

<p align="center">
  <img src="paper/figures/main_results_v21.png" width="100%" alt="Paper results: success rates for three environments and paired rescue/loss counts for each SHSE target schedule.">
</p>

Success rate (%), with 150 checkpoint-task outcomes per cell:

| Method | Visual AntMaze | FourRoom | Push-T |
| :--- | ---: | ---: | ---: |
| Native H-JEPA L3 | 74.00 | 91.33 | 10.67 |
| SHSE-P | **78.67** | 95.33 | **11.33** |
| SHSE-R | 78.00 | **96.67** | 10.00 |

Gains concentrate in navigation. AntMaze's paired intervals include zero and its task panel was reused during development. FourRoom's unadjusted intervals exclude zero, while multiplicity-adjusted lower bounds reach zero. Push-T establishes no net benefit.

Checkpoints 42/43/44 use the same 50 tasks; physical-step budgets are 350/210/90. Navigation inference clusters by 50 tasks, and overlapping Push-T windows by 21 source episodes. [Evaluation protocol](docs/PROTOCOL.md) · [Per-task results](results/main.csv).

## Reproduction

The public methods are `native`, `shse_p` and `shse_r`; environments are `antmaze`, `fourroom` and `pusht`. Named configurations and a finite launcher cover the complete 27-command matrix: 3 environments × 3 methods × 3 checkpoints, each on 50 tasks.

```bash
# Inspect all commands without launching evaluation.
python scripts/reproduce.py --assets ./data --output ./outputs --dry-run

# Summarize completed full-task runs.
shse results --directory ./outputs
```

The [reproduction guide](docs/REPRODUCING.md) covers asset retrieval, explicit execution, episode budgets and output validation. Installation and CI do not launch the full matrix.

Historical behavior is checked against a frozen adapter and bounded real-model prefixes in three environments. The original paper outcomes are preserved; these engineering checks are not a new 1,350-outcome evaluation. See [executed validation and its limits](validation/README.md).

## Documentation

| Guide | Contents |
| :--- | :--- |
| [Installation](docs/INSTALL.md) | Dependencies, CUDA/EGL, checkpoints and verified asset downloads |
| [Reproduction](docs/REPRODUCING.md) | Smoke run, full matrix, receipts and result summaries |
| [Protocol](docs/PROTOCOL.md) | Target schedules, budgets, paired comparisons and uncertainty |
| [Videos](docs/VIDEOS.md) | Existing trajectories, provenance and regeneration |
| [Migration](docs/MIGRATION.md) | Historical behavior, source mapping and compatibility |
| [Contributing](CONTRIBUTING.md) | Development and behavior checks |

<details>
<summary>Repository layout</summary>

```text
src/shse/              Standalone planner, public CLI and evaluation
  backbones/           Adapter for one frozen H-JEPA backbone
  visualization/       Saved-state rendering and observation videos
  resources/           Protocol configs, asset manifest and saved results
  _vendor/             Attributed, fixed H-JEPA source for checkpoint compatibility
configs/               Named environment and method configurations
examples/trajectories/ Portable video examples and rendering scene
results/               Released per-task outcomes
website/               Project page, paper figures and videos
docs/                  Installation, reproduction, protocol and provenance
tests/                 Historical behavior comparison and release checks
paper/                 Manuscript, original figures and evidence
```

Runtime evaluation does not import experiment-number directories or parent-run receipts. The original snapshots remain available at [the historical commit](https://github.com/suooous/SHSE/tree/e920ad4d5a8f751cf232b7942efb0256f29f8568). [Implementation provenance](docs/provenance/implementation.json).

</details>

<details>
<summary>Verify the released evidence and preview the website</summary>

```bash
python scripts/summarize_results.py
python verify_materials.py
python -m http.server 8000 --directory website
```

The first two commands verify saved results and release bytes without a model rollout. Visit `http://localhost:8000` for the project-page preview. [Publishing guide](docs/PUBLISHING.md).

</details>


## Citation

If you find SHSE useful in your research, please consider citing our paper.

```bibtex
@article{wang2026shse,
  title   = {{SHSE}: Short-Horizon Planning with Long-Horizon Guidance in Hierarchical World Models},
  author  = {Wang, Guojie and Wang, Haitao and Zou, Guowei and Wu, Hejun},
  journal = {arXiv preprint arXiv:2612.47561},
  year    = {2026},
  doi     = {10.48550/arXiv.2612.47561},
  url     = {https://arxiv.org/abs/2612.47561}
}
```

## Acknowledgments and license

We thank the [H-JEPA authors](https://github.com/kevinghst/H-JEPA) for their models, code and tasks. SHSE software is [MIT-licensed](LICENSE); the [H-JEPA license](third_party/H-JEPA-LICENSE) and original template notices are retained. Manuscript and third-party figure rights are separate.

Questions: [open an issue](https://github.com/suooous/SHSE/issues) or contact [Hejun Wu](mailto:wuhejun@mail.sysu.edu.cn).
