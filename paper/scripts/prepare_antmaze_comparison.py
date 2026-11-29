"""Generate AntMaze comparison from author-supplied summaries and saved outcomes."""
import csv
import hashlib
import json
from pathlib import Path

PAPER = Path(__file__).resolve().parent.parent


def main():
    summary_path = PAPER / "data/antmaze_author_reproductions.json"
    summary = json.loads(summary_path.read_text())
    assert summary["provenance"]["source_type"] == "user_reported_external_reproduction"
    references = summary["rows"]
    assert [r["label"] for r in references] == ["LeWM (flat)", "HWM (3 levels)"]
    result_path = PAPER / "data/e041_results.csv"
    provenance = json.loads((PAPER / "data/PROVENANCE.json").read_text())
    assert hashlib.sha256(result_path.read_bytes()).hexdigest() == provenance["source_sha256"]
    outcomes = list(csv.DictReader(result_path.open()))
    values = []
    for row in references:
        assert 0 <= row["mean_percent"] <= 100 and row["se_percent"] >= 0
        values.append("$" + f"{row['mean_percent']:.1f} \\pm {row['se_percent']:.1f}" + "$")
    counts = {}
    for arm, label in [("B", "H-JEPA L3 (native)"),
                       ("FIXED", "SHSE (persistent)"), ("N1", "SHSE (refreshed)")]:
        selected = [r for r in outcomes if r["arm"] == arm]
        assert len(selected) == 150
        assert {(int(r["seed"]), int(r["task"])) for r in selected} == {
            (seed, task) for seed in [42, 43, 44] for task in range(50)}
        success = sum(int(r["success"]) for r in selected)
        counts[arm] = {"success": success, "total": len(selected)}
        values.append(f"{100 * success / len(selected):.2f}")
    lines = [r"\begin{tabular}{lrrrrr}", r"\toprule",
             r"Method & LeWM~\cite{lewm} & HWM L3~\cite{hwm} & Native L3 & SHSE-P & SHSE-R\\",
             r"\midrule", r"Success (\%) & " + " & ".join(values) + r"\\",
             r"\bottomrule", r"\end{tabular}"]
    (PAPER / "tables/antmaze_comparison.tex").write_text("\n".join(lines) + "\n")
    audit = {"summary_sha256": hashlib.sha256(summary_path.read_bytes()).hexdigest(),
             "outcomes_sha256": hashlib.sha256(result_path.read_bytes()).hexdigest(),
             "provenance": summary["provenance"], "reproduced_baselines": references,
             "local_counts": counts,
             "scope": "Table generation only; no new experiment or paired inference for external summaries"}
    (PAPER / "tables/ANTMAZE_COMPARISON_AUDIT.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
