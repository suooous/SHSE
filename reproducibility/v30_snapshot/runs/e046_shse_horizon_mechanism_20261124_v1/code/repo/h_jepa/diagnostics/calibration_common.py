"""Frozen-world-model L2->L1 experiment utilities. No external model APIs."""
from pathlib import Path
import hashlib
import json
import os
import time

ROOT = Path(os.environ.get('HJEPA_CAL_ROOT', '/data/wgh/hjepa-history/legacy/home_data/l2_feedback_calibration_20261025'))
BASE = ROOT.parent / 'subgoal_stage2_20261023'
REPO = Path('/data/wgh/hjepa-history/runtime/repo')
PYTHON = '/data/wgh/hjepa-history/envs/hjepa-v100/bin/python'
SEEDS = (42, 43, 44)


def read(path):
    return json.loads(Path(path).read_text())


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n')
    tmp.replace(path)


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def verify_manifest():
    for path, expected in read(ROOT / 'manifest.json')['files'].items():
        assert sha(path) == expected, f'Frozen input/source changed: {path}'


def status(name, state, **kwargs):
    write(ROOT / f'{name}.json', dict(status=state, pid=os.getpid(), time=time.time(), **kwargs))
