"""Print or execute the finite v41 evaluation matrix; no automatic downloads/retries."""
import argparse
from pathlib import Path
import shlex
import subprocess
import sys

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--assets', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
g = p.add_mutually_exclusive_group(required=True)
g.add_argument('--dry-run', action='store_true')
g.add_argument('--run', action='store_true')
a = p.parse_args()
for env in ('antmaze', 'fourroom', 'pusht'):
    for method in ('native', 'shse_p', 'shse_r'):
        for seed in (42, 43, 44):
            command = [sys.executable, '-m', 'shse', 'evaluate', '--environment', env,
                       '--method', method, '--checkpoint-seed', str(seed), '--tasks', '0:50',
                       '--assets', str(a.assets.resolve()), '--output', str(a.output.resolve() / f'{env}-{method}-s{seed}')]
            print(shlex.join(command), flush=True)
            if a.run:
                subprocess.run(command, check=True)
