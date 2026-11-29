"""Summarize saved paired results. Uses only the standard library; runs no experiment."""
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'paper/data'
ENVS = {'AntMaze': 'Visual AntMaze', 'fourroom_l3': 'FourRoom', 'pusht_l3': 'Push-T'}
ARMS = {'B': 'Native H-JEPA L3', 'FIXED': 'SHSE-P', 'N1': 'SHSE-R'}


def read_json(name):
    return json.loads((DATA / name).read_text())


def verify_hash(name, expected):
    actual = hashlib.sha256((DATA / name).read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError(f'Source hash mismatch: {name}')


def main():
    provenance = read_json('PROVENANCE.json')
    statistics_provenance = read_json('STATISTICS95_PROVENANCE.json')
    names = ['e041_results.csv', 'e043_results.csv', 'e045_results.csv']
    for name in names:
        expected = (provenance['source_sha256'] if name == 'e041_results.csv'
                    else provenance['additional_sources'][name]['sha256'])
        verify_hash(name, expected)
        verify_hash(name, statistics_provenance['paired_csv_sha256'][name])
    verify_hash(statistics_provenance['snapshot'], statistics_provenance['sha256'])
    statistics = read_json(statistics_provenance['snapshot'])
    if statistics['level'] != 0.95:
        raise ValueError('Expected the saved 95% interval snapshot')

    outcomes = defaultdict(dict)
    for name in names:
        with (DATA / name).open(newline='') as source:
            for row in csv.DictReader(source):
                if name == 'e041_results.csv':
                    env, arm, seed = 'AntMaze', row['arm'], row['seed']
                elif name == 'e043_results.csv':
                    env, arm, seed = row['group'], 'B', row['checkpoint_seed']
                else:
                    env, arm, seed = row['group'], row['arm'], row['seed']
                if env not in ENVS or arm not in ARMS:
                    continue
                identity = int(seed), int(row['task'])
                panel = outcomes[env, arm]
                if identity in panel:
                    raise ValueError(f'Duplicate identity: {env}/{arm}/{identity}')
                success = int(row['success'])
                if success not in (0, 1):
                    raise ValueError(f'Non-binary outcome: {env}/{arm}/{identity}')
                panel[identity] = success

    expected_ids = {(seed, task) for seed in (42, 43, 44) for task in range(50)}
    rates = {}
    for env in ENVS:
        for arm in ARMS:
            panel = outcomes[env, arm]
            if set(panel) != expected_ids:
                raise ValueError(f'Unexpected checkpoint-task panel: {env}/{arm}')
            rates[env, arm] = 100 * sum(panel.values()) / len(panel)

    print('Saved full-task success (%) — successes / 150 checkpoint-task outcomes\n')
    print('| Method | ' + ' | '.join(ENVS.values()) + ' |')
    print('| :--- | ---: | ---: | ---: |')
    for arm, label in ARMS.items():
        cells = [f'{rates[env, arm]:.2f} ({sum(outcomes[env, arm].values())}/150)' for env in ENVS]
        print('| ' + label + ' | ' + ' | '.join(cells) + ' |')
    print('\nSaved paired differences from native L3 (percentage points):\n')
    print('| Environment | Method | Difference | Unadjusted 95% CI | Clusters |')
    print('| :--- | :--- | ---: | :--- | ---: |')
    for env, label in ENVS.items():
        for arm in ('FIXED', 'N1'):
            entry = statistics['full_task_pp'][f'{env}/{arm}-B']
            delta = rates[env, arm] - rates[env, 'B']
            if abs(delta - entry['mean']) > 1e-9:
                raise ValueError(f'Saved interval mean differs from counts: {env}/{arm}')
            lo, hi = entry['ci']
            print(f'| {label} | {ARMS[arm]} | {delta:+.2f} | [{lo:+.2f}, {hi:+.2f}] | {entry["clusters"]} |')
    print('\nIntervals are read from the verified frozen snapshot; no bootstrap was run.')
    print('Clusters retain all three fixed checkpoints: 50 tasks for navigation,')
    print('21 source episodes for overlapping Push-T windows. See docs/CODE_AND_DATA.md.')


if __name__ == '__main__':
    main()
