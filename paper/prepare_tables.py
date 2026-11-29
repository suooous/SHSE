"""Rebuild paper counts from published results; no model or simulator imports."""
import csv
import hashlib
import json
import statistics
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent.parent
SOURCE = HERE / "data/e041_results.csv"


def main():
    provenance = json.loads((HERE / "data/PROVENANCE.json").read_text())
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest() == provenance["source_sha256"], "Result snapshot changed"
    rows = list(csv.DictReader(SOURCE.open()))
    previous_rows = len(rows)
    extra_sources = provenance["additional_sources"]
    for name, info in extra_sources.items():
        assert hashlib.sha256((HERE / "data" / name).read_bytes()).hexdigest() == info["sha256"], name
    interface_rows = list(csv.DictReader((HERE / "data/e042_results.csv").open()))
    assert len(interface_rows) == 750
    old_lookup = {(r["arm"], r["seed"], r["task"]): r for r in rows}
    new_rows = []
    interface_ids = set()
    for row in interface_rows:
        key = row["arm"], row["seed"], row["task"]
        assert key not in interface_ids, key
        interface_ids.add(key)
        if key in old_lookup:
            assert row["reused"] == "True"
            assert all(row[k] == old_lookup[key][k] for k in ("success", "seconds", "native_seconds", "side_seconds"))
        else:
            assert row["arm"] in ("A1", "A2") and row["reused"] == "False"
            new_rows.append(row)
    assert len(new_rows) == 300
    rows += new_rows
    interface_result = json.loads((HERE / "data/e042_results.json").read_text())
    assert interface_result["complete"] and interface_result["new_completed"] == 300
    counts = defaultdict(lambda: [0, 0])
    identities = set()
    for row in rows:
        identity = row["arm"], int(row["seed"]), int(row["task"])
        assert identity not in identities, identity
        identities.add(identity)
        assert row["success"] in ("0", "1")
        counts[identity[:2]][0] += int(row["success"])
        counts[identity[:2]][1] += 1
    arms = ("B", "FIXED", "N1", "N2", "O2", "FEEDBACK", "R1", "P1", "A1", "A2")
    assert len(rows) == 1500
    assert set(counts) == {(arm, seed) for arm in arms for seed in (42, 43, 44)}
    assert all(value[1] == 50 for value in counts.values())
    assert all({int(r["task"]) for r in rows if r["arm"] == arm and int(r["seed"]) == seed} == set(range(50))
               for arm in arms for seed in (42, 43, 44))
    totals = {arm: sum(counts[arm, seed][0] for seed in (42, 43, 44)) for arm in arms}
    labels = {"B": "H-JEPA (native)", "FIXED": "SHSE (persistent)", "N1": "SHSE (refreshed)",
              "N2": "Long / refreshed", "O2": "Long / persistent",
              "FEEDBACK": "Residual release", "R1": "Single release", "P1": "Progress-gated release",
              "A1": "Native horizon-one routing", "A2": "Local-waypoint baseline"}
    tex = []
    for arm in arms:
        model_counts = " & ".join(f"{counts[arm, seed][0]}/50" for seed in (42, 43, 44))
        tex.append(f"{labels[arm]} & {model_counts} & {totals[arm]}/150 & {totals[arm]/150*100:.2f} " + r"\\")
    (HERE / "tables/results_rows.tex").write_text("\n".join(tex) + "\n")
    # Input a complete tabular rather than placing LaTeX's input wrapper between
    # a final row break and booktabs' noalign-based bottom rule.
    tabular = [r"\begin{tabular}{p{0.36\linewidth}rrrrr}", r"\toprule",
               r"Method & 42 & 43 & 44 & Total & Success (\%)\\", r"\midrule",
               *tex, r"\bottomrule", r"\end{tabular}"]
    (HERE / "tables/main_results.tex").write_text("\n".join(tabular) + "\n")
    def write_table(name, spec, header, body):
        (HERE / "tables" / name).write_text("\n".join([
            r"\begin{tabular}{" + spec + "}", r"\toprule", header,
            r"\midrule", *body, r"\bottomrule", r"\end{tabular}"]) + "\n")
    # Keep cross-environment identities separate from AntMaze identities.
    baseline_rows = list(csv.DictReader((HERE / "data/e043_results.csv").open()))
    cross_rows = list(csv.DictReader((HERE / "data/e045_results.csv").open()))
    cross_result = json.loads((HERE / "data/e045_results.json").read_text())
    cross_audit = json.loads((HERE / "data/e045_audit.json").read_text())
    baseline_result = json.loads((HERE / "data/e043_results.json").read_text())
    native_sensitivity = json.loads((HERE / "data/e044_results.json").read_text())
    assert cross_result["complete"] and cross_audit["passed"]
    baseline = {(r["group"], int(r["checkpoint_seed"]), int(r["task"])): int(r["success"])
                for r in baseline_rows}
    assert len(baseline) == len(baseline_rows) == 450
    assert set(baseline) == {(g, s, t) for g in ("fourroom_l3", "pusht_l3", "pusht_l2")
                             for s in (42, 43, 44) for t in range(50)}
    cross_ids = {(r["group"], r["arm"], int(r["seed"]), int(r["task"])) for r in cross_rows}
    assert len(cross_ids) == len(cross_rows) == 600
    assert cross_ids == {(g, a, s, t) for g in ("fourroom_l3", "pusht_l3")
                         for a in ("FIXED", "N1") for s in (42, 43, 44) for t in range(50)}
    cross_counts, paired = {}, []
    for group in ("fourroom_l3", "pusht_l3", "pusht_l2"):
        cross_counts[group] = {"B": {s: sum(baseline[group, s, t] for t in range(50))
                                      for s in (42, 43, 44)}}
        assert sum(cross_counts[group]['B'].values()) == baseline_result['groups'][group]['success']
        if group == "pusht_l2":
            continue
        for arm in ("FIXED", "N1"):
            subset = [r for r in cross_rows if r["group"] == group and r["arm"] == arm]
            per_seed = {s: sum(int(r["success"]) for r in subset if int(r["seed"]) == s)
                        for s in (42, 43, 44)}
            cross_counts[group][arm] = per_seed
            result = cross_result["groups"][group][arm]
            diffs = [int(r["success"]) - baseline[group, int(r["seed"]), int(r["task"])] for r in subset]
            assert sum(per_seed.values()) == result["success"] and result["completed"] == 150
            assert abs(100 * sum(diffs) / 150 - result["delta_pp"]) < 1e-12
            assert sum(d == 1 for d in diffs) == result["gains"]
            assert sum(d == -1 for d in diffs) == result["losses"]
            assert result["ci9875"] == cross_audit["groups"][group][arm]["ci9875"]
            for s in (42, 43, 44):
                assert per_seed[s] == result["per_seed"][str(s)]["success"]
            env_label = "FourRoom" if group == "fourroom_l3" else "Push-T"
            arm_label = "Persistent" if arm == "FIXED" else "Refreshed"
            lo, hi = result["ci9875"]
            paired.append(f"{env_label} / {arm_label} & {result['delta_pp']:+.2f} & "
                          f"{result['gains']}/{result['losses']} & $[{lo:+.2f},{hi:+.2f}]$ " + r"\\")
    # Derive percentage-point changes from integer success counts, not displayed rates.
    coverage_successes = {
        arm: [totals[arm], sum(cross_counts['fourroom_l3'][arm].values()),
              sum(cross_counts['pusht_l3'][arm].values())]
        for arm in ("B", "FIXED", "N1")
    }
    coverage_deltas = {
        arm: [100 * (ours - native) / 150
              for ours, native in zip(coverage_successes[arm], coverage_successes["B"])]
        for arm in ("FIXED", "N1")
    }
    coverage_body = [labels[arm] + " & " + " & ".join(f"{100*k/150:.2f}" for k in coverage_successes[arm])
                     + r"\\" for arm in ("B", "FIXED", "N1")]
    coverage_body.append(r"\midrule")
    for arm, name in [("FIXED", "Persistent"), ("N1", "Refreshed")]:
        coverage_body.append(r"$\Delta$ " + name + " (pp) & "
                             + " & ".join(f"{delta:+.2f}" for delta in coverage_deltas[arm]) + r"\\")
    # Same-depth main comparison; preserve the full reference table for the companion.
    coverage_l3_body = list(coverage_body)
    coverage_l3_body[0] = coverage_l3_body[0].replace("H-JEPA (native)", "H-JEPA L3 (native)")
    write_table("coverage_l3_results.tex", "lrrr", r"Method & AntMaze & FourRoom & Push-T\\", coverage_l3_body)
    coverage_body += [r"\midrule", r"H-JEPA L2 (native) & -- & -- & "
                      + f"{sum(cross_counts['pusht_l2']['B'].values())/150*100:.2f}" + r"\\"]
    assert [f"{delta:+.2f}" for delta in coverage_deltas["N1"]] == ["+4.00", "+5.33", "-0.67"]
    write_table("coverage_results.tex", "lrrr", r"Method & AntMaze & FourRoom & Push-T\\", coverage_body)
    cross_body = []
    for group in ("fourroom_l3", "pusht_l3", "pusht_l2"):
        env_label = {"fourroom_l3": "FourRoom L3", "pusht_l3": "Push-T L3", "pusht_l2": "Push-T L2"}[group]
        for arm, per in cross_counts[group].items():
            k = sum(per.values())
            cross_body.append(env_label + " / " + {"B": "Native", "FIXED": "Persistent", "N1": "Refreshed"}[arm]
                              + " & " + " & ".join(f"{per[s]}/50" for s in (42,43,44))
                              + f" & {k}/150 & {100*k/150:.2f} " + r"\\")
    assert sum(cross_counts['pusht_l2']['B'].values()) == cross_result['pusht_l2_strong_reference']['success'] == 61
    write_table("cross_environment_counts.tex", "lrrrrr", r"Configuration / execution & 42 & 43 & 44 & Total & Success (\%)\\", cross_body)
    write_table("cross_environment_paired.tex", "lrrr", r"Environment / SHSE & $\Delta B$ (pp) & Rescue/loss & 98.75\% CI (pp)\\", paired)
    write_table("factorial.tex", "llrr", r"Target policy & L2 implementation & Success (\%) & $\Delta$ native (pp)\\", [
        f"{target} & {impl} & {totals[a]/150*100:.2f} & {(totals[a]-totals['B'])/150*100:+.2f} " + r"\\"
        for a,target,impl in [("N2","Refresh","Long / ordinary"),("N1","Refresh","Short / dense"),
                              ("O2","Persist","Long / ordinary"),("FIXED","Persist","Short / dense")]])
    write_table("recorded_cost.tex", "lrrr", r"Executed policy & Total (s) & Native (s) & Alternative (s)\\", [
        ("Native policy (wrapper)" if a == "B" else labels[a]) + " & " + " & ".join(f"{statistics.mean(float(r[k]) for r in rows if r['arm']==a):.1f}"
            for k in ["seconds","native_seconds","side_seconds"]) + r"\\" for a in ("B","FIXED","N1")])
    write_table("feedback.tex", "lrr", r"Release policy & Success (\%) & $\Delta$ persistent SHSE (pp)\\", [
        labels[a] + f" & {totals[a]/150*100:.2f} & {(totals[a]-totals['FIXED'])/150*100:+.2f} " + r"\\"
        for a in ("FIXED","FEEDBACK","R1","P1")])
    interface_body = [labels["N1"] + f" & {totals['N1']/150*100:.2f}" + r" & -- & --\\"]
    for arm in ("A1", "A2"):
        comp = interface_result["comparisons"]["N1-" + arm]
        val = comp["task98_75"]
        assert abs(val["mean"] - (totals["N1"] - totals[arm])/150) < 1e-12
        assert interface_result["overall"][arm]["success"] == totals[arm]
        lower, upper = (x * 100 for x in val["ci"])
        interface_label = "Native horizon-one routing" if arm == "A1" else "Local-waypoint baseline"
        interface_body.append(interface_label + f" & {totals[arm]/150*100:.2f} & {val['mean']*100:+.2f} & $[{lower:+.2f},{upper:+.2f}]$ " + r"\\")
    write_table("interface.tex", "lrrr", r"Execution & Success (\%) & $\Delta$ (pp) & 98.75\% CI (pp)\\", interface_body)
    short_effect = ((totals["FIXED"] - totals["O2"]) + (totals["N1"] - totals["N2"])) / 300 * 100
    audit = {
        "checked_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "source": str(SOURCE), "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        "rows": len(rows), "unique_model_task_arm_identities": len(identities),
        "totals": totals, "short_implementation_effect_pp": short_effect,
        "scope": "Published counts and identity audit only; intervals inherited from cited final audits, not recomputed.",
        "unique_new_formal_episodes": 2550, "antmaze_unique_formal_episodes": 1500,
        "rows_scope": "The rows and method totals above describe AntMaze; all-environment counts are below.",
        "e040_reused_rows_in_e041_table": 450,
        "e041_snapshot_rows": previous_rows, "e042_snapshot_rows": len(interface_rows),
        "e042_new_rows": len(new_rows), "e042_reused_rows_deduplicated": 450,
        "additional_source_sha256": {name: info["sha256"] for name, info in extra_sources.items()},
        "independent_clustering_unit": "50 tasks; three fixed model checkpoints nested within each task",
        "cross_environment_baseline_rows": len(baseline_rows),
        "cross_environment_new_shse_rows": len(cross_rows),
        "all_environments_unique_main_outcomes": len(rows) + len(baseline_rows) + len(cross_rows),
        "cross_environment_counts": cross_counts,
        "main_table_success_counts": coverage_successes,
        "main_table_delta_pp_from_counts": coverage_deltas,
        "cross_environment_intervals": "Four frozen comparisons; audited source-cluster ratio bootstrap, 50 FourRoom task clusters or21 Push-T source episodes; three fixed models nested.",
        "separate_native_protocol_sensitivity_outcomes": 450,
        "native_protocol_sensitivity_successes": {g: native_sensitivity['groups'][g]['success']
            for g in ('fourroom_l3', 'pusht_l3', 'pusht_l2')},
    }
    (HERE / "tables/TABLE_AUDIT.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps({"rows": len(rows), "totals": totals, "short_implementation_effect_pp": short_effect}))


if __name__ == "__main__":
    main()
    from prepare_continuation import main as prepare_continuation
    prepare_continuation()
    from prepare_antmaze_comparison import main as prepare_antmaze_comparison
    prepare_antmaze_comparison()
