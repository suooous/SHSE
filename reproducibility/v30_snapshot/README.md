# SHSE v30: author-held reproducibility package

This package accompanies the local author revision. It has not been uploaded
to a public archive or submitted to a conference. Include it with a submission
only after checking the venue's supplement facilities and completing the
public availability/contact information. The manuscript accurately states
that no public archive is currently available.

Contents: byte-preserving historical evaluator/source snapshots; original
configuration/protocol files; task provenance; model/task hashes; saved CSV
and statistical snapshots; optimizer and seed specifications in PARAMETERS.json.
Source identity uses file hashes, not an invented upstream Git commit.
Third-party source files retain their original notices. No new license grant
or public redistribution is implied by this local author package.

No checkpoint weights, simulator environments, task-bank tensors, trajectory
tensors, or Python environment are bundled. Historical files retain runtime
interpolation and machine paths; those paths must be adapted for a fresh
installation. This export is not a verified turnkey evaluator and cannot
establish independent deployment equivalence. See the frozen worker code for
branch-specific random-stream and state-restoration rules.

To check package integrity using only the Python standard library:

    python verify_package.py

This command hashes local files only; it starts no model, simulator, or job.
The original experiment runners require their datasets, checkpoints,
normalizers, environment and dependency versions. Do not confuse an integrity
check or saved-statistics inspection with a rerun of the experiments.
