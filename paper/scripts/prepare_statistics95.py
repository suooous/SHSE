"""Generate current-paper 95% tables and interval macros from a pinned snapshot."""
import csv
import hashlib
import json
from pathlib import Path

PAPER = Path(__file__).resolve().parent.parent


def main():
    pin = json.loads((PAPER / 'data/STATISTICS95_PROVENANCE.json').read_text())
    path = PAPER / 'data' / pin['snapshot']
    assert hashlib.sha256(path.read_bytes()).hexdigest() == pin['sha256']
    for name, expected in pin['paired_csv_sha256'].items():
        assert hashlib.sha256((PAPER / 'data' / name).read_bytes()).hexdigest() == expected, name
    data = json.loads(path.read_text())
    assert data['level'] == .95
    full, local = data['full_task_pp'], data['continuation_cells']

    def interval(value, digits=2):
        return '[' + ','.join(f'{v:+.{digits}f}' for v in value['ci']) + ']'

    def write(name, spec, header, rows):
        (PAPER / 'tables' / name).write_text('\n'.join([
            r'\begin{tabular}{' + spec + '}', r'\toprule', header, r'\midrule',
            *rows, r'\bottomrule', r'\end{tabular}']) + '\n')

    ant = list(csv.DictReader((PAPER / 'data/e041_results.csv').open()))
    lookup = {(r['arm'], int(r['seed']), int(r['task'])): int(r['success']) for r in ant}
    cross = json.loads((PAPER / 'data/e045_results.json').read_text())
    rows = []
    for group, env in [('AntMaze', 'AntMaze'), ('fourroom_l3', 'FourRoom'), ('pusht_l3', 'Push-T')]:
        for arm, label in [('FIXED', 'Persistent'), ('N1', 'Refreshed')]:
            key = group + '/' + arm + '-B'
            value = full[key]
            if group == 'AntMaze':
                differences = [lookup[arm, s, t] - lookup['B', s, t] for s in (42, 43, 44) for t in range(50)]
                rescue, loss = differences.count(1), differences.count(-1)
            else:
                result = cross['groups'][group][arm]
                rescue, loss = result['gains'], result['losses']
            assert abs(value['mean'] - 100 * (rescue - loss) / 150) < 1e-12
            rows.append(f'{env} / {label} & ${value["mean"]:+.2f}$ & {rescue}/{loss} & '
                        + '$' + interval(value) + '$ ' + r'\\')
    write('task_paired95.tex', 'lrrr',
          r'Environment / SHSE & $\Delta$ native (pp) & Rescue/loss & 95\% CI (pp)\\', rows)

    records = json.loads((PAPER / 'data/e042_results.json').read_text())
    rows = [r'SHSE (refreshed) & 78.00 & -- & --\\']
    for arm, label, count in [('A1', 'Native horizon-one routing', 50), ('A2', 'Local-waypoint baseline', 107)]:
        value = full['AntMaze/N1-' + arm]
        assert max(abs(a - b / 100) for a, b in zip(
            records['comparisons']['N1-' + arm]['task95']['ci'], value['ci'])) < 1e-12
        rows.append(f'{label} & {100 * count / 150:.2f} & ${value["mean"]:+.2f}$ & '
                    + '$' + interval(value) + '$ ' + r'\\')
    write('interface95.tex', 'lrrr',
          r'Execution & Success (\%) & $\Delta$ (pp) & 95\% CI (pp)\\', rows)

    commands = {'AntPersistCI': 'AntMaze/FIXED-B', 'AntRefreshCI': 'AntMaze/N1-B',
                'ShortEffectCI': 'AntMaze/short_horizon_effect', 'RerunCI': 'AntMaze/N2-B',
                'TargetEffectCI': 'AntMaze/target_effect', 'InteractionCI': 'AntMaze/interaction',
                'ResidualCI': 'AntMaze/FEEDBACK-FIXED', 'SingleCI': 'AntMaze/R1-FIXED',
                'ProgressCI': 'AntMaze/P1-FIXED'}
    macros = [r'% Generated 95% intervals; do not edit numbers by hand.']
    for command, key in commands.items():
        macros.append('\\newcommand{\\' + command + '}{\\ensuremath{' + interval(full[key]) + '}}')
    for command, key in [('LocalShortCI', 'H1R-H2R@20'), ('LocalRetainCI', 'H2T-H2R@20'),
                         ('LocalExtraCI', 'H2PLUS_R-H2R@20_descriptive'), ('LocalOrderCI', 'H2T-H1R@20')]:
        macros.append('\\newcommand{\\' + command + '}{\\ensuremath{' + interval(local[key], 3) + '}}')
    (PAPER / 'tables/statistics95_macros.tex').write_text('\n'.join(macros) + '\n')
    print('Current paper: 95% intervals; 15 full-task and 4 continuation estimates checked.')


if __name__ == '__main__':
    main()
