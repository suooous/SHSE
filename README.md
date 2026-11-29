# SHSE

Materials for **SHSE: Short-Horizon Planning with Long-Horizon Guidance in
Hierarchical World Models**.

Guojie Wang, Haitao Wang, Guowei Zou, and Hejun Wu  
Sun Yat-sen University, Guangzhou, China

This repository contains the current author manuscript (v41), its LaTeX sources,
figures, saved results, and historical implementation/configuration snapshots.

| Material | Location |
| --- | --- |
| Current paper | [SHSE_v41.pdf](paper/SHSE_v41.pdf) |
| LaTeX entry point | [main.tex](paper/main.tex) |
| Figures and editable assets | [paper/figures](paper/figures) |
| Saved result data and provenance | [paper/data](paper/data) |
| Table and figure scripts | [paper/scripts](paper/scripts) |
| Historical evaluator code and configurations | [reproducibility](reproducibility) |
| File integrity checker | [verify_materials.py](verify_materials.py) |
| 中文说明 | [README_zh.md](README_zh.md) |

Verify the uploaded files with Python's standard library:

```bash
python verify_materials.py
```

Compile the current source snapshot with Tectonic:

```bash
make paper
```

This writes `paper/build/main.pdf` using the saved tables and figures. Tectonic
downloads missing TeX packages on the first build; `make paper-offline` requires
an existing package cache. Neither command starts a model or simulator.

Historical experiment code retains its original paths, dependencies and asset
references. Checkpoints, task-bank tensors and the original runtime environment
are not bundled. These snapshots require asset provisioning and path adaptation
before re-evaluation; a fresh end-to-end evaluation has not been validated here.
See [reproducibility/README.md](reproducibility/README.md).

The original `paper/Makefile` and `paper/scripts/build.py` regenerate historical
tables, including older baseline display labels. Use the root `make paper`
command to preserve the exact v41 labels and saved table layout. Historical
version references in provenance documents describe their original snapshots.

Redistributed H-JEPA code retains its MIT license in
[third_party/H-JEPA-LICENSE](third_party/H-JEPA-LICENSE) and the snapshot roots.
The LNCS template retains its original notices. This upload does not introduce
a new license for the manuscript or SHSE-specific material.
