"""Check dependency metadata and archived module discovery without model/simulator imports."""
from importlib import metadata, util
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
BACKBONE = ROOT / 'reproducibility/v30_snapshot/runs/e041_fixed_feedback_controls_20261123_v1/code/repo'


def version_tuple(value):
    # Declared requirements use release versions only; compare numeric release parts.
    parts = tuple(map(int, value.split('+', 1)[0].split('.')))
    return parts + (0,) * max(0, 3 - len(parts))


def main():
    errors = []
    print(f'Python: {sys.version.split()[0]}')
    if sys.version_info[:2] != (3, 11):
        errors.append('Archived code requires Python >=3.11,<3.12')
    for line in (ROOT / 'requirements/eval.txt').read_text().splitlines():
        requirement = line.split('#', 1)[0].strip()
        if not requirement:
            continue
        match = re.fullmatch(r'([A-Za-z0-9_.-]+)(?:(==|>=)([0-9.]+))?', requirement)
        if not match:
            raise ValueError(f'Unsupported requirement syntax: {requirement}')
        name, operator, expected = match.groups()
        try:
            installed = metadata.version(name)
        except metadata.PackageNotFoundError:
            errors.append(f'Missing dependency: {requirement}')
            continue
        print(f'  {name}: {installed}')
        if operator:
            try:
                actual_version, expected_version = version_tuple(installed), version_tuple(expected)
                valid = actual_version == expected_version if operator == '==' else actual_version >= expected_version
            except ValueError:
                valid = False
            if not valid:
                errors.append(f'{name}: installed {installed}, declared {operator}{expected}')

    sys.path[:0] = [str(BACKBONE), str(BACKBONE / 'h_jepa')]
    for module in ('stable_worldmodel', 'planning_eval'):
        spec = util.find_spec(module)
        if spec is None:
            errors.append(f'Archived module not found: {module}')
        else:
            print(f'  {module}: {spec.origin}')
    if errors:
        print('\nDependency check failed:\n' + '\n'.join(f'- {error}' for error in errors))
        return 1
    print('\nDependency metadata and archived module discovery checks passed.')
    print('No model, simulator, or GPU execution was tested. External assets and path adaptation remain required.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
