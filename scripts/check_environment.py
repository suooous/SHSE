"""Inspect the installed evaluation stack without constructing a model or simulator."""
from importlib import metadata, util
import sys


def main():
    errors = []
    print('Python:', sys.version.split()[0])
    if sys.version_info[:2] != (3, 11):
        errors.append('Evaluation requires Python 3.11')
    for name, required in {'torch': '2.7.1', 'gymnasium': '1.2.3', 'mujoco': '3.14.0',
                           'dm-control': '1.0.47', 'ogbench': '1.2.1', 'stable-pretraining': '0.1.7'}.items():
        try:
            version = metadata.version(name)
            print(f'{name}: {version}')
            if version.split('+')[0] != required:
                errors.append(f'{name}: expected {required}')
        except metadata.PackageNotFoundError:
            errors.append(f'Missing {name}')
    try:
        from shse.backbones.hjepa import activate
        activate()
        for name in ('stable_worldmodel', 'planning_eval'):
            spec = util.find_spec(name)
            if spec is None:
                errors.append(f'Missing bundled module {name}')
            else:
                print(name + ':', spec.origin)
    except ImportError:
        errors.append('Install SHSE with: python -m pip install -e .')
    if errors:
        print('\n'.join(errors))
        return 1
    print('Dependency metadata and bundled module discovery passed; no model, GPU or simulator was run.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
