"""Build v21 tables and plotting evidence from saved outcomes; no new inference."""
import csv
import hashlib
import json
import statistics
from collections import defaultdict
from pathlib import Path

PAPER = Path(__file__).resolve().parent.parent
NOTE = PAPER / 'notes/p1_revision_v30_20261128'
SOURCE_NOTE = PAPER / 'notes/visual_restructure_v21_20261126'
SEEDS = (42, 43, 44)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(name):
    with (PAPER / 'data' / name).open() as f:
        return list(csv.DictReader(f))


def main():
    pin = json.loads((PAPER / 'data/STATISTICS95_PROVENANCE.json').read_text())
    stats_path = PAPER / 'data' / pin['snapshot']
    assert digest(stats_path) == pin['sha256']
    for name, sha in pin['paired_csv_sha256'].items():
        assert digest(PAPER / 'data' / name) == sha
    old_pin = json.loads((PAPER / 'data/PROVENANCE.json').read_text())
    for name in ['e046_results.csv', 'e043_results.csv', 'e045_results.csv']:
        assert digest(PAPER / 'data' / name) == old_pin['additional_sources'][name]['sha256']
    stats = json.loads(stats_path.read_text())['full_task_pp']
    # v23 restores an already reported task-paired interval, without new inference.
    supplemental_path = PAPER / 'notes/polish_v23_20261126/e041_results_verified.json'
    assert digest(supplemental_path) == 'bb495775ced6798cb79b87d6a61d40830752a807218a2fc1b27464c541ed1460'
    supplemental = json.loads(supplemental_path.read_text())['comparisons']['O2-B']['task95']
    stats['AntMaze/O2-B'] = {k: [100*x for x in v] if k == 'ci' else 100*v
                             for k, v in supplemental.items() if k in ('mean', 'ci')}
    outcomes = {}
    for name in ['e041_results.csv', 'e042_results.csv']:
        for r in read(name):
            key = ('AntMaze', r['arm'], int(r['seed']), int(r['task']))
            value = int(r['success'])
            assert key not in outcomes or outcomes[key] == value
            outcomes[key] = value
    for r in read('e043_results.csv'):
        if r['group'].endswith('_l3'):
            env = {'fourroom_l3': 'FourRoom', 'pusht_l3': 'Push-T'}[r['group']]
            outcomes[env, 'B', int(r['checkpoint_seed']), int(r['task'])] = int(r['success'])
    for r in read('e045_results.csv'):
        env = {'fourroom_l3': 'FourRoom', 'pusht_l3': 'Push-T'}[r['group']]
        outcomes[env, r['arm'], int(r['seed']), int(r['task'])] = int(r['success'])
    assert len(outcomes) == 2400  # 1500 AntMaze + 900 cross-environment L3 outcomes.

    def rate(env, arm):
        counts = [sum(outcomes[env, arm, s, t] for t in range(50)) for s in SEEDS]
        return {'counts': counts, 'success': sum(counts), 'total': 150,
                'rate': 100 * sum(counts) / 150}

    def comparison(env, arm, ref, key=None, reverse=False):
        diffs = [outcomes[env, arm, s, t] - outcomes[env, ref, s, t]
                 for s in SEEDS for t in range(50)]
        mean = 100 * sum(diffs) / 150
        ci = None
        if key:
            v = stats[key]
            expected = -v['mean'] if reverse else v['mean']
            assert abs(mean - expected) < 1e-10
            ci = [-v['ci'][1], -v['ci'][0]] if reverse else v['ci']
        return {'mean': mean, 'ci': ci, 'rescue': diffs.count(1), 'loss': diffs.count(-1)}

    main_rows = []
    for env, group in [('AntMaze', 'AntMaze'), ('FourRoom', 'fourroom_l3'), ('Push-T', 'pusht_l3')]:
        for arm in ['B', 'FIXED', 'N1']:
            row = {'env': env, 'arm': arm, **rate(env, arm)}
            if arm != 'B':
                row.update(comparison(env, arm, 'B', group + '/' + arm + '-B'))
            main_rows.append(row)

    def ci_text(ci):
        return '--' if ci is None else '$[' + ','.join(f'{x:+.2f}' for x in ci) + ']$'

    def table(name, spec, header, body):
        (PAPER / 'tables' / name).write_text('\n'.join([
            r'\begin{tabular}{' + spec + '}', r'\toprule', *header, r'\midrule',
            *body, r'\bottomrule', r'\end{tabular}']) + '\n')

    references = json.loads((PAPER / 'data/antmaze_author_reproductions.json').read_text())['rows']
    body = []
    labels = {'B': 'H-JEPA L3 (native)', 'FIXED': 'SHSE (persistent)', 'N1': 'SHSE (refreshed)'}
    for env in ['AntMaze', 'FourRoom', 'Push-T']:
        if body:
            body.append(r'\midrule')
        body.append(r'\multicolumn{5}{@{}l}{\textit{' + env + r'}}\\')
        if env == 'AntMaze':
            for ref, name in zip(references, [r'LeWM~\cite{lewm} (reproduced)', r'HWM L3~\cite{hwm} (reproduced)']):
                body.append(name + f" & ${ref['mean_percent']:.1f} \\pm {ref['se_percent']:.1f}$ & -- & -- & --" + r'\\')
        selected = [r for r in main_rows if r['env'] == env]
        best = max(r['rate'] for r in selected)
        for row in selected:
            value = f"{row['rate']:.2f}"
            if row['rate'] == best:
                value = r'\textbf{' + value + '}'
            delta = '--' if row['arm'] == 'B' else f"${row['mean']:+.2f}$"
            rl = '--' if row['arm'] == 'B' else f"{row['rescue']}/{row['loss']}"
            body.append(f"{labels[row['arm']]} & {value} & {delta} & {ci_text(row.get('ci'))} & {rl}" + r'\\')
    table('consolidated_main.tex', '@{}lrrrr@{}',
          [r'Method & Success (\%) & $\Delta$ (pp) & 95\% CI (pp) & R/L\\'], body)

    ablations = []
    groups = [
        ('Core configurations: reference native', [
            ('B', labels['B'], '2/O/8', 'Native', None, None, False),
            ('FIXED', labels['FIXED'], '1/D/4', 'Persist', 'B', 'FIXED-B', False),
            ('N1', labels['N1'], '1/D/4', 'Refresh', 'B', 'N1-B', False)]),
        ('(a) Interface controls: reference SHSE-R', [
            ('A1', 'Midpoint skip', 'Skip', 'True goal', 'N1', 'N1-A1', True),
            ('A2', 'Local waypoint', '1/L2/4', 'Native pred.', 'N1', 'N1-A2', True)]),
        ('(b) Combined interface: reference native', [
            ('N2', 'Long refreshed rerun', '2/O/8', 'Refresh', 'B', 'N2-B', False),
            ('O2', 'Long persistent', '2/O/8', 'Persist', 'B', 'O2-B', False)]),
        ('(c) Target release: reference SHSE-P', [
            ('FEEDBACK', 'Residual release', '1/D/4', 'Adaptive', 'FIXED', 'FEEDBACK-FIXED', False),
            ('R1', 'Single release', '1/D/4', 'Adaptive', 'FIXED', 'R1-FIXED', False),
            ('P1', 'Progress-gated release', '1/D/4', 'Adaptive', 'FIXED', 'P1-FIXED', False)])]
    body = []
    for title, variants in groups:
        if body:
            body.append(r'\midrule')
        body.append(r'\multicolumn{6}{@{}l}{\textit{' + title + r'}}\\')
        for arm, label, l2, policy, ref, key, reverse in variants:
            row = {'arm': arm, 'label': label, 'l2': l2, 'policy': policy, 'reference': ref,
                   **rate('AntMaze', arm)}
            if ref:
                row.update(comparison('AntMaze', arm, ref, 'AntMaze/' + key if key else None, reverse))
            ablations.append(row)
            value = f"{row['rate']:.2f}"
            # Bold the best within the two tested reference SHSE instances and each control group.
            if arm in ['FIXED', 'A2', 'N2', 'P1']:
                value = r'\textbf{' + value + '}'
            delta = '--' if ref is None else f"${row['mean']:+.2f}$"
            body.append(f"{label} & {l2} & {policy} & {value} & {delta} & {ci_text(row.get('ci'))}" + r'\\')
    table('consolidated_ablations.tex', '@{}lllrrr@{}', [
        r'Variant & L2 & Target & Success (\%) & $\Delta$ (pp) & 95\% CI (pp)\\'], body)

    branches = defaultdict(dict)
    for row in read('e046_results.csv'):
        assert row['branch'] not in branches[row['source_key']]
        branches[row['source_key']][row['branch']] = row
    assert len(branches) == 300
    body = []
    for seed in [42, 43, 44, None]:
        full = [v for v in branches.values() if seed is None or int(v['H1R']['seed']) == seed]
        subset = [v for v in full if 'H2PLUS_R' in v]
        means = [statistics.mean(float(v[b]['progress20']) for v in full) for b in ['H1R', 'H2R', 'H2T']]
        extra = [statistics.mean(float(v[b]['progress20']) for v in subset) for b in ['H2PLUS_R', 'H2R']]
        name = str(seed) if seed else 'Mean'
        body.append(name + ' & ' + ' & '.join(f'{x:.3f}' for x in means + extra)
                    + f' & ${extra[0] - extra[1]:+.3f}$' + r'\\')
    table('consolidated_continuation.tex', '@{}lrrrrrr@{}', [
        r'& \multicolumn{3}{c}{\shortstack{Full panel\\300 states / 50 tasks}} & \multicolumn{3}{c}{\shortstack{Compute subset\\60 states / 10 tasks}}\\',
        r'\cmidrule(lr){2-4}\cmidrule(l){5-7}',
        r'Checkpoint & H1R & H2R & H2T & H2+ & Matched H2R & $\Delta$\\'], body)

    path = SOURCE_NOTE / 'tracking_cases.csv'
    case_pin = json.loads((PAPER / 'data/CASE_PROVENANCE.json').read_text())
    source = next(k for k in case_pin['sources'] if k.endswith('/CASES.csv'))
    assert digest(path) == case_pin['sources'][source]
    with path.open() as f:
        tracking = [r for r in csv.DictReader(f) if r['comparison'] == 'FIXED-B']
    assert len(tracking) == 31
    for r in tracking:
        seed, task = int(r['seed']), int(r['task'])
        delta = outcomes['AntMaze', 'FIXED', seed, task] - outcomes['AntMaze', 'B', seed, task]
        assert delta == int(r['delta']) and delta in [-1, 1]
    rescues = [r for r in tracking if int(r['delta']) == 1]
    losses = [r for r in tracking if int(r['delta']) == -1]
    assert len(rescues) == 19 and len(losses) == 12
    assert sum(float(r['fixed_error']) < float(r['other_error']) for r in rescues) == 16
    assert sum(float(r['fixed_error']) < float(r['other_error']) for r in losses) == 10
    tracking_evidence = [{**r, 'native_error': float(r['other_error']), 'shse_error': float(r['fixed_error'])} for r in tracking]
    evidence = {'main': main_rows, 'ablations': ablations, 'tracking': tracking_evidence,
                'inputs_sha256': {name: digest(PAPER / 'data' / name) for name in [
                    'e041_results.csv', 'e042_results.csv', 'e043_results.csv', 'e045_results.csv',
                    'e046_results.csv', 'statistics95_v19.json', 'antmaze_author_reproductions.json']},
                'tracking_source': source, 'tracking_csv_sha256': digest(path),
                'supplemental_interval_source': str(supplemental_path.relative_to(PAPER)),
                'supplemental_interval_sha256': digest(supplemental_path),
                'scope': 'Existing outcomes only. Paired 95% CIs inherited, interface contrasts sign-reversed with bounds reordered. No new bootstrap or model/environment execution.'}
    (NOTE / 'PLOT_EVIDENCE.json').write_text(json.dumps(evidence, indent=2) + '\n')
    print('v21: 3 consolidated tables; 2400 unique L3/control outcomes; 31 paired tracking cases checked.')


if __name__ == '__main__':
    main()
