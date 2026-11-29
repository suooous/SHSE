"""Check saved E059 outcomes and format estimates; no resampling or evaluation."""
import csv
import hashlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

PAPER = Path(__file__).resolve().parent.parent


def main():
    pin = json.loads((PAPER / 'data/E059_PROVENANCE.json').read_text())
    for name, item in pin['sources'].items():
        assert hashlib.sha256((PAPER / 'data' / name).read_bytes()).hexdigest() == item['sha256'], name
    result = json.loads((PAPER / 'data/e059_results.json').read_text())
    audit = json.loads((PAPER / 'data/e059_final_audit.json').read_text())
    config = json.loads((PAPER / 'data/e059_config.json').read_text())
    assert result['complete'] and not result['missing'] and audit['passed']
    assert config['bootstrap_replicates'] == 10000 and config['bootstrap_seed'] == 20261128
    assert (result['completed_sources'], result['branch_outcomes'], result['full_task_clusters']) == (300, 900, 50)
    with (PAPER / 'data/e059_results.csv').open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 900
    sources = defaultdict(dict)
    for row in rows:
        assert row['branch'] not in sources[row['source_key']]
        assert math.isfinite(float(row['progress20']))
        sources[row['source_key']][row['branch']] = row
    assert len(sources) == 300
    tasks = defaultdict(set)
    for source, branches in sources.items():
        assert set(branches) == {'H2T', 'H2F', 'H2R'}
        identities = {(r['seed'], r['task'], r['source_step']) for r in branches.values()}
        assert len(identities) == 1
        seed, task, _ = identities.pop()
        tasks[int(task)].add((int(seed), source))
        assert len({float(r['progress10']) for r in branches.values()}) == 1
    assert set(tasks) == set(range(50))
    for values in tasks.values():
        assert len(values) == 6
        assert all(sum(s == cp for s, _ in values) == 2 for cp in (42, 43, 44))

    # T/R reuse the original panel. They are not additional independent observations.
    with (PAPER / 'data/e046_results.csv').open() as f:
        historical = {(r['source_key'], r['branch']): float(r['progress20'])
                      for r in csv.DictReader(f) if r['branch'] in ('H2T', 'H2R')}
    for source, branches in sources.items():
        for branch in ('H2T', 'H2R'):
            assert abs(float(branches[branch]['progress20']) - historical[source, branch]) < 1e-12

    macros = ['% Generated from pinned E059 results; no new bootstrap.']
    comparisons = {}
    for name, command in [('H2T-H2R', 'FixedRetainRefresh'),
                          ('H2T-H2F', 'FixedRetainFeedback'),
                          ('H2F-H2R', 'FixedFeedbackRefresh')]:
        a, b = name.split('-')
        differences = {s: float(v[a]['progress20']) - float(v[b]['progress20'])
                       for s, v in sources.items()}
        task_means = [statistics.mean(differences[s] for _, s in tasks[t]) for t in range(50)]
        value = result['comparisons'][name]
        mean = statistics.mean(task_means)
        assert abs(mean - value['mean']) < 1e-12
        assert abs(mean - audit['comparisons'][name]['mean']) < 1e-12
        assert value['clusters'] == 50 and value['paired_sources'] == 300 and value['level'] == .95
        assert value['primary'] == (name == 'H2T-H2F')
        assert max(abs(x-y) for x, y in zip(value['ci'], audit['comparisons'][name]['ci'])) < 1e-12
        macros.append('\\newcommand{\\' + command + 'Mean}{' + f'{mean:+.5f}' + '}')
        macros.append('\\newcommand{\\' + command + 'CI}{[' + ', '.join(f'{x:+.5f}' for x in value['ci']) + ']}')
        # Compact prose keeps the near-zero primary interval at four decimals.
        macros.append('\\newcommand{\\' + command + 'CompactMean}{' + f'{mean:+.3f}' + '}')
        compact_digits = 4 if name == 'H2T-H2F' else 3
        macros.append('\\newcommand{\\' + command + 'CompactCI}{[' + ', '.join(
            f'{x:+.{compact_digits}f}' for x in value['ci']) + ']}')
        comparisons[name] = {'mean': mean, 'ci': value['ci'], 'primary': value['primary']}
        for cp, word in [(42, 'FortyTwo'), (43, 'FortyThree'), (44, 'FortyFour')]:
            selected = [differences[s] for s, v in sources.items() if int(v[a]['seed']) == cp]
            cp_mean = statistics.mean(selected)
            assert len(selected) == 100 and abs(cp_mean - value['by_checkpoint'][str(cp)]['mean']) < 1e-12
            if name == 'H2T-H2F':
                macros.append(r'\newcommand{\FixedCheckpoint' + word + '}{' + f'{cp_mean:+.5f}' + '}')
    (PAPER / 'tables/fixed_goal_macros.tex').write_text('\n'.join(macros) + '\n')
    (PAPER / 'tables/FIXED_GOAL_AUDIT.json').write_text(json.dumps({
        'scope': 'Snapshot hashes, complete paired identities, task/checkpoint means and historical T/R agreement. Saved CIs checked against prior final audit; no new bootstrap, model or simulator calls.',
        'sources': 300, 'branches': 900, 'task_clusters': 50, 'historical_replayed_branches': 600,
        'comparisons': comparisons, 'inputs': pin['sources']}, indent=2) + '\n')
    print('E059: 300 sources / 900 branches / 50 tasks; saved contrasts and historical T/R checked.')


if __name__ == '__main__':
    main()
