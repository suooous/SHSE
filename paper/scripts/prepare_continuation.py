"""Prepare the saved-state mechanism tables from immutable published snapshots."""
import csv
import hashlib
import json
import statistics
from collections import defaultdict
from pathlib import Path

PAPER = Path(__file__).resolve().parent.parent


def main():
    provenance = json.loads((PAPER / "data/PROVENANCE.json").read_text())
    for name in ("e046_results.csv", "e046_audit.json", "e046_results.json"):
        digest = hashlib.sha256((PAPER / "data" / name).read_bytes()).hexdigest()
        assert digest == provenance["additional_sources"][name]["sha256"], name
    rows = list(csv.DictReader((PAPER / "data/e046_results.csv").open()))
    audit = json.loads((PAPER / "data/e046_audit.json").read_text())
    sources = defaultdict(dict)
    for row in rows:
        key, branch = row["source_key"], row["branch"]
        assert branch not in sources[key], (key, branch)
        sources[key][branch] = row
    assert len(rows) == 960 and len(sources) == 300
    expected = {(s, t, position) for s in (42, 43, 44) for t in range(50)
                for position in ("early", "late")}
    observed = {(int(v["H1R"]["seed"]), int(v["H1R"]["task"]), v["H1R"]["position"])
                for v in sources.values()}
    assert observed == expected
    subset_tasks = set()
    for branches in sources.values():
        assert set(branches) in ({"H1R", "H2R", "H2T"},
                                 {"H1R", "H2R", "H2T", "H2PLUS_R"})
        assert len({(r["seed"], r["task"], r["source_step"], r["position"])
                    for r in branches.values()}) == 1
        if "H2PLUS_R" in branches:
            subset_tasks.add(int(branches["H2PLUS_R"]["task"]))
    assert len(subset_tasks) == 10
    comparisons = audit["comparisons_recomputed"]
    specs = [
        ("H1R", "H2R", "H1R-H2R@20", "H1R $-$ H2R"),
        ("H2T", "H2R", "H2T-H2R@20", "H2T $-$ H2R"),
        ("H2PLUS_R", "H2R", "H2PLUS_R-H2R@20_descriptive", "H2+ $-$ H2R"),
        ("H2T", "H1R", "H2T-H1R@20_posthoc_descriptive", "H2T $-$ H1R"),
    ]

    def write(name, spec, header, body):
        (PAPER / "tables" / name).write_text("\n".join([
            r"\begin{tabular}{" + spec + "}", r"\toprule", header,
            r"\midrule", *body, r"\bottomrule", r"\end{tabular}"]) + "\n")

    body = []
    for seed in (42, 43, 44, None):
        subset = [r for r in rows if r["branch"] == "H1R" and
                  (seed is None or int(r["seed"]) == seed)]
        means = [statistics.mean(float(r[branch]["progress20"]) for r in sources.values()
                                 if seed is None or int(r[branch]["seed"]) == seed)
                 for branch in ("H1R", "H2R", "H2T")]
        name = str(seed) if seed else "Fixed-model mean"
        body.append(f"{name} & {len(subset)} & " + " & ".join(f"{x:.5f}" for x in means) + r"\\")
    write("continuation_means.tex", "lrrrr", r"Checkpoint & States & H1R & H2R & H2T\\", body)

    body, checked = [], {}
    for left, right, key, label in specs:
        task_diffs = defaultdict(list)
        state_diffs = []
        for branches in sources.values():
            if left in branches and right in branches:
                difference = float(branches[left]["progress20"]) - float(branches[right]["progress20"])
                state_diffs.append(difference)
                task_diffs[int(branches[left]["task"])].append(difference)
        # Every task has two states from each of three fixed models.
        assert all(len(v) == 6 for v in task_diffs.values())
        mean = statistics.mean(statistics.mean(v) for v in task_diffs.values())
        reference = comparisons[key]
        assert abs(mean - reference["mean"]) < 1e-12, key
        assert len(task_diffs) == reference["clusters"]
        lo, hi = reference["ci"]
        body.append(f"{label} & {len(state_diffs)}/{len(task_diffs)} & ${mean:+.5f}$ & "
                    + f"$[{lo:+.5f},{hi:+.5f}]$" + r"\\")
        checked[key] = {"states": len(state_diffs), "tasks": len(task_diffs), "mean": mean,
                        "ci": reference["ci"], "level": reference["level"],
                        "positive_states": sum(x > 0 for x in state_diffs),
                        "negative_states": sum(x < 0 for x in state_diffs),
                        "tied_states": sum(x == 0 for x in state_diffs)}
    write("continuation_contrasts.tex", "lrrl",
          r"Comparison & States/tasks & Mean & Interval (cells)\\", body)

    body = []
    for seed in (42, 43, 44, None):
        subset = [v for v in sources.values() if "H2PLUS_R" in v
                  and (seed is None or int(v["H2PLUS_R"]["seed"]) == seed)]
        plus = statistics.mean(float(v["H2PLUS_R"]["progress20"]) for v in subset)
        paired = statistics.mean(float(v["H2R"]["progress20"]) for v in subset)
        name = str(seed) if seed else "Subset mean"
        body.append(f"{name} & {len(subset)} & {plus:.5f} & {paired:.5f} & ${plus-paired:+.5f}$" + r"\\")
    write("continuation_subset.tex", "lrrrr",
          r"Checkpoint & States & H2+ & Matched H2R & Difference\\", body)
    output = {"source_states": len(sources), "local_branch_outcomes": len(rows),
              "task_clusters": 50, "subset_task_clusters": len(subset_tasks),
              "comparisons": checked, "full_task_outcomes_unchanged": 2550,
              "scope": "CSV identities and task-weighted means recomputed; intervals inherited from the frozen final CPU audit. No bootstrap, fitting, model calls or simulation."}
    (PAPER / "tables/CONTINUATION_AUDIT.json").write_text(json.dumps(output, indent=2) + "\n")
    print("Continuation tables: 300 sources, 960 local branches, 50 task clusters.")


if __name__ == "__main__":
    main()
