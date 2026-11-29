"""Extract two existing CPU trajectories; never load a model or create an environment.

Requires torch only to read trusted local experiment records. Run from the repo
with a Python environment that already supplies torch.
"""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import torch

PAPER = Path(__file__).resolve().parent.parent
ROOT = PAPER.parents[3]
RUN = ROOT / "runs/e040_subgoal_commitment_20261122_v1"
AUDIT = ROOT / "runtime/repo/docs/analysis/e040_value_review_20261122/CASES.csv"


def main():
    sources = {}
    def read(path):
        sources[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        return (torch.load(path, map_location="cpu", weights_only=False)
                if path.suffix == ".pt" else json.loads(path.read_text()))
    sources[str(AUDIT)] = hashlib.sha256(AUDIT.read_bytes()).hexdigest()
    rows = list(csv.DictReader(AUDIT.open()))
    arrays, descriptions = {}, []
    for tag, sign in [("rescue", "1"), ("loss", "-1")]:
        candidates = sorted((r for r in rows if r["comparison"] == "FIXED-B" and r["delta"] == sign),
                            key=lambda r: (int(r["seed"]), int(r["task"])))
        case = candidates[0]
        seed, task = int(case["seed"]), int(case["task"])
        bank = read(RUN / "banks" / f"r42_t{task}.pt")
        goal = np.asarray(bank["neutral"]["goal"]["goal_xy"]).reshape(2)
        start = np.asarray(bank["neutral"]["init"]["xy"]).reshape(2)
        traces = {}
        item = {"tag": tag, "model_seed": seed, "task": task,
                "first_intervention": int(case["first_decision"]), "candidate_count_in_stratum": len(candidates),
                "old_target_mse": {"persistent": float(case["fixed_error"]), "native": float(case["other_error"])},
                "outcomes": {}}
        for arm in ("B", "FIXED"):
            receipt = read(RUN / "done" / f"F_{arm}_s{seed}_t{task}.json")
            assert receipt["complete"] and receipt["steps"] == 350 and not receipt["error"]
            trace = read(Path(receipt["attempt"]) / "trajectory.pt")
            traces[arm] = trace
            # mjSTATE_INTEGRATION starts with time followed by qpos; check the
            # saved xy bank to verify the root-position slice for each case.
            xy = np.asarray(trace["states"])[:, 1:3]
            assert np.array_equal(xy[0], start)
            flags = np.asarray(trace["flags"])[:, 0].astype(bool)
            hit = np.flatnonzero(flags)
            first_success = int(hit[0] + 1) if len(hit) else None
            assert bool(len(hit)) == bool(receipt["success"])
            end = first_success or 350
            arrays[f"{tag}_{arm}_xy"] = xy[:end + 1]
            item["outcomes"][arm] = {"success": bool(len(hit)), "first_success_step": first_success, "plotted_through_step": end}
        t = item["first_intervention"]
        for field, endpoint in [("states", t + 1), ("actions", t)]:
            assert np.array_equal(traces["B"][field][:endpoint], traces["FIXED"][field][:endpoint])
        differences = np.flatnonzero(np.any(traces["B"]["actions"] != traces["FIXED"]["actions"], axis=(1, 2)))
        assert len(differences) and int(differences[0]) == t
        item["first_action_difference"] = int(differences[0])
        arrays[f"{tag}_goal"] = goal
        arrays[f"{tag}_start"] = start
        descriptions.append(item)
    np.savez_compressed(PAPER / "data/case_trajectories.npz", **arrays)
    manifest = {
        "selection_rule": "First (model_seed, task) in each audited Fixed-vs-native rescue/loss stratum; no visual or effect-size selection.",
        "scope": "Two post-hoc qualitative cases, not representative samples; xy is privileged offline diagnostic data.",
        "coordinate_schema": "Saved mjSTATE_INTEGRATION columns 1:3, checked against bank initial xy; no environment restored.",
        "sources": sources, "cases": descriptions,
        "snapshot_sha256": hashlib.sha256((PAPER / "data/case_trajectories.npz").read_bytes()).hexdigest(),
    }
    (PAPER / "data/CASE_PROVENANCE.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"cases": descriptions, "source_files": len(sources)}))


if __name__ == "__main__":
    main()
