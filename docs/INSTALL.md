# Installation and reproduction guide

## Choose a workflow

| Goal | Requirements | Release status |
| :--- | :--- | :--- |
| Read the paper and inspect saved results | PDF reader; Python standard library for verification/summary | Available from a clean clone |
| Compile the saved v41 paper | Tectonic and its TeX package cache | Root Makefile uses the saved tables/figures |
| Work with plotting scripts | Python, `requirements/figures.txt`; script-specific inputs | Historical scripts may reference the original workspace |
| Re-evaluate frozen models | Linux, Python 3.11, compatible GPU/runtime, dependencies, checkpoints, task banks, receipts, adapted paths | Source/configuration snapshots supplied; clean-clone end-to-end evaluation not validated |

Run all commands below from the repository root unless stated otherwise.

## Python and PyTorch

The archived [dependency declaration](../reproducibility/runs/e044_native_fourroom_pusht_20261123_v1/code/repo/pyproject.toml) requires Python `>=3.11,<3.12`. The currently inspected author environment uses Python 3.11.13 and PyTorch 2.7.1 with CUDA 11.8 wheels on V100 hardware. This is a reference for reconstructing dependencies, not proof that every historical run used identical installed packages.

```bash
conda create -n shse python=3.11.13 -y
conda activate shse
python -m pip install --upgrade pip
python -m pip install torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 \
  --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements/eval.txt
python scripts/check_environment.py
```

The CUDA wheel must be compatible with the host NVIDIA driver. A different device/runtime needs its own validation before comparing simulator results. CPU-only file verification and saved-result summaries do not need PyTorch or a GPU.

The dependency list follows the archived project declaration, including its checkpoint-loading/training-stack imports. SHSE itself introduces no training. Exact declared versions are retained for PyTorch, Gymnasium, MuJoCo, dm-control, OGBench, and stable-pretraining. Unpinned dependencies follow the upstream declaration and may resolve differently over time.

Selected versions from the reference environment inspected on **2026-11-29**:

| Package | Installed version |
| :--- | :--- |
| Python | 3.11.13 |
| torch / torchvision / torchaudio | 2.7.1+cu118 / 0.22.1+cu118 / 2.7.1+cu118 |
| gymnasium | 1.2.3 |
| mujoco / dm-control | 3.14.0 / 1.0.47 |
| ogbench | 1.2.1 |
| stable-pretraining | 0.1.7 |
| numpy / scipy | 2.4.6 / 1.17.1 |
| hydra-core / omegaconf | 1.3.7 / 2.3.1 |

[REFERENCE_ENVIRONMENT.json](REFERENCE_ENVIRONMENT.json) records the inspected versions for the listed requirements. It is an observation of a current environment, not an installation lockfile or a full historical runtime capture.

`check_environment.py` reads installed package metadata, checks declared versions, and locates the archived `stable_worldmodel` and `planning_eval` modules. It does not import a model, create a simulator, check GPU execution, or establish numerical reproducibility.

## Headless rendering on Linux

MuJoCo and the visual-control environments require graphics libraries even without a desktop display. For Debian/Ubuntu hosts, the relevant packages typically include:

```bash
sudo apt-get install -y libegl1 libgl1 libgles2 libglfw3 libosmesa6 ffmpeg
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
```

EGL also requires a working GPU driver. Library installation alone does not validate rendering or simulator compatibility. Preserve the rendering backend and simulator versions when reconstructing historical evaluations.

## Archived source imports

The repository root is a release bundle, without an installable root Python package. To expose the E041 H-JEPA source snapshot to Python:

```bash
export SHSE_HOME="$PWD"
export SHSE_BACKBONE="$SHSE_HOME/reproducibility/v30_snapshot/runs/e041_fixed_feedback_controls_20261123_v1/code/repo"
export PYTHONPATH="$SHSE_BACKBONE:$SHSE_BACKBONE/h_jepa${PYTHONPATH:+:$PYTHONPATH}"
```

This makes the backbone modules discoverable. It does not resolve the historical runners' experiment roots, inputs, or parent-run imports. Keep a separate working copy when adapting runners so the released snapshots remain verifiable.

## Checkpoints and task assets

Upstream H-JEPA provides:

- [Code and upstream instructions](https://github.com/kevinghst/H-JEPA)
- [Model checkpoints](https://huggingface.co/jepa-world-models/h-jepa)
- [Datasets and evaluation tasks](https://huggingface.co/datasets/jepa-world-models/h-jepa)

For example, the Hugging Face CLI can download upstream evaluation trajectories:

```bash
export HJEPA_HOME="/absolute/path/to/hjepa-assets"
hf download jepa-world-models/h-jepa --repo-type dataset \
  --local-dir "$HJEPA_HOME/tasks" --include "eval_trajs/*"
```

Downloading upstream tasks does not reconstruct every experiment's processed task bank. Match downloaded checkpoints and prepared assets to the released `ASSET_MANIFEST.json`, `SOURCE_MANIFEST.json`, task provenance, and frozen configurations. Historical SHA-256 values identify the required files; current upstream files should not be assumed identical.

The E041 loader expects experiment-local assets such as `assets/tasks.pt` and `assets/seed42/ant_hjepa_l3_object.ckpt` (and the other fixed checkpoint seeds). Cross-environment runs also depend on their environment-specific task banks, normalizers, and receipts. Full model weights, task-bank tensors, and all parent-run receipts are not bundled.

## Historical evaluation entry points

Use the [code/data map](CODE_AND_DATA.md) to locate method implementations and experiment configurations. Important integration details include:

1. **Experiment roots:** E041's inherited `io_utils.py` reads `E040_ROOT`; using an invented `E041_ROOT` does not relocate it. E059 reads `E059_ROOT`.
2. **Original workspace layout:** runners may reference `envs/hjepa-v100/bin/python`, absolute source paths, or other experiments. Setting a root variable alone does not repair all dependencies.
3. **Integrity checks:** original protocol/source manifests contain absolute paths. Preserve the original manifests as evidence; path adaptation needs a separately recorded mapping and updated validation in the working copy.
4. **Protocol inputs:** reconstruct checkpoint–task identities, normalizers, planner seeds, budgets, solver settings, target timing, and receipt hashes before comparing outcomes.

No single evaluation command is advertised here because this release has not been validated as a standalone evaluator after these adaptations. Historical `manager.py`, `pipeline.py`, `prepare.py`, or similar orchestration scripts can launch jobs or rewrite artifacts; inspect their inputs and side effects before use.

## Paper and figures

To compile the current manuscript from saved tables and artwork, install [Tectonic](https://tectonic-typesetting.github.io/) and run:

```bash
make paper
# Requires an existing cache of the needed TeX packages:
make paper-offline
```

The output is `paper/build/main.pdf`. The online target fetches missing TeX packages on the first build. Neither target starts an experiment.

For figure work:

```bash
python -m pip install -r requirements/figures.txt
```

Saved publication figures are in [paper/figures](../paper/figures), and historical preparation/drawing scripts are in [paper/scripts](../paper/scripts). Some scripts need the original workspace, raw assets, or additional inputs. The historical `paper/Makefile` and `paper/scripts/build.py` regenerate tables with older display labels; use the root `make paper` target to retain the exact saved v41 labels and layout.

The README framework preview is a cropped/resized copy of existing paper artwork. [Its provenance](../assets/PROVENANCE.json) records the source hash and transform; the paper original is unchanged.

## Verify the release

```bash
python verify_materials.py
python scripts/summarize_results.py
python reproducibility/v30_snapshot/verify_package.py
```

These checks verify released bytes, selected saved-result identities, and the original v30 snapshot manifest. They do not establish that a fresh model evaluation reproduces the saved results.
