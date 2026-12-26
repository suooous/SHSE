# v41 manuscript and reproducibility

The manuscript, saved tables, figures and original result data are preserved in this directory. The standalone runtime and fresh evaluation instructions are now in [the reproduction guide](../docs/REPRODUCING.md) and [protocol](../docs/PROTOCOL.md).

The historical publication bundle, including the original reproduction notes and source/configuration snapshots, is fixed at [commit e920ad4](https://github.com/suooous/SHSE/tree/e920ad4d5a8f751cf232b7942efb0256f29f8568). Old absolute paths in original data provenance describe historical sources; the public runtime does not use them.

Use the root `make paper` target to compile saved paper assets. Historical scripts in this directory are retained as evidence and may require the original workspace; they are not the public evaluation interface.
