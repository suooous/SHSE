# Installation

Use Python 3.11 and Linux for the reference CUDA evaluation. Create a clean environment:

```bash
conda create -n shse python=3.11 -y
conda activate shse
python -m pip install torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 \
  --index-url https://download.pytorch.org/whl/cu118
python -m pip install -e '.[eval,video]'
```

`pip install -e .` alone supports saved-result inspection, command help, download/check and dry runs. Evaluation extras include dependencies needed to unpickle the frozen upstream checkpoint; they do not trigger training. Some transitive dependencies remain unpinned, so the declaration is not a historical lockfile. `requirements/constraints-cu118.txt` records the successfully inspected release-acceptance stack (not the historical run environment); after installing the CUDA wheels, use `python -m pip install -c requirements/constraints-cu118.txt -e '.[eval,video]'`. The reference installed package versions are in [REFERENCE_ENVIRONMENT.json](REFERENCE_ENVIRONMENT.json).

For AntMaze, **use NVIDIA EGL rather than a Mesa software renderer**. The frozen visual policy is sensitive to small rasterization differences. The runner records the OpenGL vendor/renderer and rejects a non-NVIDIA backend for the historical protocol. If NVIDIA EGL is installed normally, its system GLVND manifest is selected automatically. For an isolated driver installation, set `SHSE_EGL_LIBRARY_DIR` to a directory containing the matching `libEGL_nvidia.so.0`, companion libraries and `10_nvidia.json` (whose `library_path` points to that library). The launcher restarts before importing OpenGL so the linker sees the library path. A host cache at `~/.cache/shse/nvidia-egl/<driver-version>/` is also supported. Driver binaries are host dependencies and are not redistributed in this repository. Never mix driver versions. `MUJOCO_EGL_DEVICE_ID` chooses the physical EGL device independently of CUDA visibility.

`SHSE_ALLOW_SOFTWARE_RENDERING=1` explicitly permits software rendering for engineering exploration; its result is a protocol deviation and is excluded from paired-v41 summaries.

For Debian/Ubuntu, headless graphics commonly require `libegl1 libgl1 libgles2 libglfw3 libosmesa6`. Set `MUJOCO_GL=egl` and `PYOPENGL_PLATFORM=egl`. A working CUDA driver is required. The runner sets deterministic math options and uses the math SDPA backend. Rendering/runtime differences can still alter a long closed-loop trajectory.

The bundled H-JEPA source is activated only on model evaluation. Its original module names are needed by serialized models. Start a fresh process if a different `stable_worldmodel` or `planning_eval` has already been imported. No external H-JEPA clone or manual PYTHONPATH changes are required.

Use `shse assets fetch --environment fourroom --assets data` to download the seed42 model, normalizer and task data (hundreds of MB). Add `--checkpoint-seeds 42 43 44` for all models. If the default host is unreachable, `HF_ENDPOINT` can point to a trusted compatible endpoint; the same historical SHA256 checks still apply. Existing valid files are reused; corrupt downloads never replace existing files. `--from-local CACHE` accepts a tree with the layout specified in `src/shse/resources/assets.json`. The asset manifest pins model revision and every SHA256. Dataset retrieval uses its named upstream path on `main` but rejects any bytes differing from the historical SHA256.

Common failures:

- Missing asset: rerun `shse assets fetch`, then `shse assets check`.
- CUDA unavailable: saved results and dry runs work on CPU; the published evaluation path requires CUDA.
- EGL initialization failure: verify the graphics driver/libraries and select a supported rendering device.
- Normalizer/checkpoint mismatch: do not substitute a normalizer based on filename; use the manifest.
- Existing task output: choose a new output root. Runs are never silently overwritten or resumed.

For video-only saved-state rendering, install `.[video]`. The provided `.mjb` scene uses MuJoCo 3.14.0. Video export needs no model checkpoint, no task download, no CUDA planning and no external experiment directories.

To build the paper from saved assets, install Tectonic and use `make paper` (or `make paper-offline` once TeX packages are cached). Historical plotting scripts under `paper/scripts` preserve provenance and are not the public evaluation entry point.
