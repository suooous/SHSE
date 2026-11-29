<div align="center">

# SHSE

### Short-Horizon Planning with Long-Horizon Guidance in Hierarchical World Models

Guojie Wang · Haitao Wang · Guowei Zou · Hejun Wu<br>
Sun Yat-sen University, Guangzhou, China

[**Paper (PDF)**](paper/SHSE_v41.pdf) · [**中文**](README_zh.md) · [**Installation**](docs/INSTALL.md) · [**Code & Data**](docs/CODE_AND_DATA.md) · [**Citation**](#citation)

**Short intermediate planning, with long-range guidance from a frozen hierarchical world model.**

</div>

## Overview

Hierarchical world models plan at multiple temporal scales. When only the first segment of an intermediate plan is executed before replanning, optimizing its remaining continuation can influence an action sequence that will later be replaced.

**Short-Horizon Subgoal Execution (SHSE)** addresses this planning–execution mismatch at inference time. It optimizes one L2 latent macro-action while retaining L3 endpoint guidance through dense cross-level projection. The world model and L1 executor remain frozen; SHSE requires no additional training.

<p align="center">
  <img src="assets/framework.jpg" alt="SHSE framework: a one-step L2 solve retains L3 endpoint scoring, compared with native planning and its replaced continuation." width="100%">
</p>

- **Long-range guidance:** L3 supplies a latent subgoal; dense projection lets the short L2 solve score its endpoint in L3 space.
- **Short intermediate execution:** one L2 macro-action spans 10 physical steps, executed as two cached five-step action blocks by L1.
- **Explicit target timing:** persistent SHSE (**SHSE-P**, archive ID `FIXED`) retains its target within the guidance window; refreshed SHSE (**SHSE-R**, `N1`) refreshes it at the midpoint.

See the [method and algorithm](paper/sections/03_method.tex) for the objective, eligibility rules, state restoration, and target schedule. The released manuscript is the **v41 author manuscript**.

## Main results

Success rates (%) on the paired local three-level H-JEPA evaluation:

| Method | Visual AntMaze | FourRoom | Push-T |
| :--- | ---: | ---: | ---: |
| Native H-JEPA L3 | 74.00 | 91.33 | 10.67 |
| SHSE-P (`FIXED`) | **78.67** | 95.33 | **11.33** |
| SHSE-R (`N1`) | 78.00 | **96.67** | 10.00 |

<p align="center">
  <img src="paper/figures/main_results_v21.png" alt="Success rates and paired rescue/loss counts for native H-JEPA and the two SHSE variants on three environments." width="100%">
</p>

Each cell contains **150 checkpoint–task outcomes**: checkpoints 42/43/44 on the same 50 tasks. Budgets are 350/210/90 physical steps for AntMaze/FourRoom/Push-T. Comparisons use our local native L3 baseline with matched inputs and solver settings.

Gains concentrate in navigation. FourRoom's unadjusted paired 95% intervals exclude zero, while the corresponding multiplicity-adjusted lower bounds reach zero. AntMaze's paired intervals include zero, and its task panel was also used during method development. Push-T establishes no net benefit. The paper includes interface controls, continuation analyses, and separate native-protocol sensitivity checks; see [protocol and data coverage](docs/CODE_AND_DATA.md).

## Quick start

### Inspect the released evidence

These commands need only Python's standard library and launch no model or simulator:

```bash
git clone https://github.com/suooous/SHSE.git
cd SHSE
python verify_materials.py
python scripts/summarize_results.py
python reproducibility/v30_snapshot/verify_package.py
```

The summary command checks source hashes and checkpoint–task identities, then reconstructs the table above and displays the saved paired 95% intervals. It does not generate new experimental outcomes or rerun the bootstrap.

### Configure the evaluation dependencies

The archived H-JEPA code declares **Python 3.11** and **PyTorch 2.7.1**. A Linux/CUDA 11.8 setup matching the inspected V100 reference environment is:

```bash
conda create -n shse python=3.11.13 -y
conda activate shse
python -m pip install --upgrade pip
python -m pip install torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 \
  --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements/eval.txt
python scripts/check_environment.py
```

[Installation instructions](docs/INSTALL.md) cover headless rendering, source imports, upstream checkpoint/task downloads, and historical path dependencies. The requirements reconstruct the declared dependency set; they are not an exact historical lockfile.

**Evaluation status:** this release includes historical implementations and frozen configurations. Checkpoints, full task banks, parent-run receipts, and path adaptation are still required for fresh evaluation. An end-to-end evaluator for a clean checkout has not been validated. The environment check verifies installed metadata and module discovery only.

### Build the paper

Install [Tectonic](https://tectonic-typesetting.github.io/), then run:

```bash
make paper
# After the required TeX packages have been cached:
make paper-offline
```

Output: `paper/build/main.pdf`. These targets compile the saved v41 tables and figures. Some historical regeneration scripts use original workspace paths or older display labels; see [paper and figure tooling](docs/INSTALL.md#paper-and-figures) before using them.

## Repository guide

```text
SHSE/
├── paper/                      # v41 PDF, LaTeX, figures, tables, saved data
├── reproducibility/
│   ├── v30_snapshot/           # E040–E043, E045–E046, E049 source/config snapshots
│   └── runs/                   # E044 and E059 source/config/result snapshots
├── assets/                     # README artwork and its provenance
├── docs/                       # Installation, environment reference, code/data map
├── requirements/               # Evaluation and figure dependencies
├── scripts/                    # Environment check and saved-result summary
├── CITATION.cff
└── MANIFEST_SHA256.json         # Release integrity manifest
```

Start with [the code and data map](docs/CODE_AND_DATA.md) to locate the core `Commitment` implementation, experiment configurations, result CSVs, and provenance. E049 has a source/configuration snapshot but no standalone result table in this release. Selected case visualization arrays are included; full trajectories, all raw logs, and model weights are not bundled.

## Related work and acknowledgments

SHSE builds on **[H-JEPA](https://arxiv.org/abs/2610.06805)** and its [implementation](https://github.com/kevinghst/H-JEPA). We thank the authors for releasing code, [checkpoints](https://huggingface.co/jepa-world-models/h-jepa), and [evaluation data](https://huggingface.co/datasets/jepa-world-models/h-jepa).

Relevant background includes [LeWorldModel](https://arxiv.org/abs/2603.19312) and [Hierarchical Planning with Latent World Models](https://arxiv.org/abs/2604.03208). [D²PPO](https://doi.org/10.1609/aaai.v40i22.38959) and [OGPO](https://arxiv.org/abs/2601.20701) study generative policies; their policy-generation steps concern a different operation from SHSE's intermediate latent planning horizon. The manuscript's [bibliography](paper/sections/07_references.tex) contains the full references and the [related-work section](paper/sections/02_related_work.tex) explains these connections.

Redistributed H-JEPA code retains its [MIT license](third_party/H-JEPA-LICENSE). The LNCS template retains its original notices. This release does not assign a new license to the manuscript or SHSE-specific material.

## Citation

If you use this work, please cite the author manuscript. GitHub's **Cite this repository** action is also available through [CITATION.cff](CITATION.cff).

```bibtex
@misc{wang2026shse,
  title = {SHSE: Short-Horizon Planning with Long-Horizon Guidance in Hierarchical World Models},
  author = {Wang, Guojie and Wang, Haitao and Zou, Guowei and Wu, Hejun},
  year = {2026},
  howpublished = {Author manuscript},
  url = {https://github.com/suooous/SHSE}
}
```

For questions about the release, please [open an issue](https://github.com/suooous/SHSE/issues). Corresponding author: Hejun Wu ([wuhejun@mail.sysu.edu.cn](mailto:wuhejun@mail.sysu.edu.cn)).
