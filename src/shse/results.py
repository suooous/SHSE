"""Inspect the released results, or summarize completed fresh evaluations."""
from collections import defaultdict
from pathlib import Path
import csv
import json

from .assets import RESOURCES

ENVIRONMENTS = ("antmaze", "fourroom", "pusht")
METHODS = ("native", "shse_p", "shse_r")


def saved():
    rows = list(csv.DictReader((RESOURCES / "results.csv").open()))
    groups = defaultdict(dict)
    for row in rows:
        key = row["environment"], row["method"]
        identity = int(row["checkpoint_seed"]), int(row["task"])
        if identity in groups[key]:
            raise ValueError(f"Duplicate outcome: {key}/{identity}")
        value = int(row["success"])
        if value not in (0, 1):
            raise ValueError("Non-binary success value")
        groups[key][identity] = value
    expected = {(seed, task) for seed in (42, 43, 44) for task in range(50)}
    print("Saved v41 results — 150 checkpoint-task outcomes per cell\n")
    print("| Method | AntMaze | FourRoom | Push-T |")
    print("| :--- | ---: | ---: | ---: |")
    for method in METHODS:
        cells = []
        for env in ENVIRONMENTS:
            panel = groups[env, method]
            if set(panel) != expected:
                raise ValueError(f"Incomplete panel: {env}/{method}")
            cells.append(f"{100 * sum(panel.values()) / 150:.2f}")
        print(f"| {method} | " + " | ".join(cells) + " |")
    print("\nNavigation uses 50 task clusters; Push-T uses 21 source-episode clusters.")
    print("This command reads existing outcomes and does not run a model.")


def summarize(directory):
    rows = []
    identities = set()
    for path in sorted(Path(directory).rglob("result.json")):
        result = json.loads(path.read_text())
        if result.get("status") != "completed" or result.get("protocol") != "paired-v41":
            continue
        identity = tuple(result[k] for k in ("environment", "method", "checkpoint_seed", "task"))
        if identity in identities:
            raise ValueError(f"Duplicate completed task: {identity}")
        identities.add(identity)
        rows.append({k: result[k] for k in ("environment", "method", "checkpoint_seed", "task", "success", "steps")})
    if not rows:
        raise ValueError("No complete evaluations found. Smoke runs and failed runs are excluded.")
    output = Path(directory) / "summary.csv"
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    groups = defaultdict(list)
    for row in rows:
        groups[row["environment"], row["method"]].append(bool(row["success"]))
    for key, outcomes in sorted(groups.items()):
        print(f"{'/'.join(key)}: {sum(outcomes)}/{len(outcomes)} ({100 * sum(outcomes) / len(outcomes):.2f}%)")
    print(f"Wrote {output}. Counts are descriptive; see docs/PROTOCOL.md for paired inference.")
