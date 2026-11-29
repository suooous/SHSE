"""Choose tasks/states without consulting future execution quality."""
import argparse
import shutil
import numpy as np
import torch
from calibration_common import ROOT, BASE, REPO, SEEDS, sha, write


def main():
    assert not (ROOT / 'selection.json').exists(), 'Selection already frozen'
    for name in ('states', 'data', 'eval', 'models', 'logs', 'source', 'pilot'):
        (ROOT / name).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261025)
    tasks = rng.permutation(50).tolist()
    splits = {'train': tasks[:30], 'validation': tasks[30:40], 'test': tasks[40:]}
    mapping = {t: split for split, ts in splits.items() for t in ts}
    # Balance each split across devices. Never assign branches to different GPUs.
    devices = {t: i % 3 for ts in splits.values() for i, t in enumerate(ts)}
    identities, files, states = {}, {}, []
    for t in range(50):
        path = BASE / 'bank' / f'task_{t:03d}.pt'
        b = torch.load(path, weights_only=False)
        key = sha_bytes(np.r_[b['qpos_qvel'].reshape(-1), np.asarray(b['goal_xy']).reshape(-1)])
        assert key not in identities, f'Duplicate task identity {t}, {identities.get(key)}'
        identities[key] = t
        files[str(path)] = sha(path)
    for seed in SEEDS:
        for task in range(50):
            path = BASE / 'results' / f'seed{seed}' / f'task_{task:03d}_trace.pt'
            tr = torch.load(path, weights_only=False)
            entries = {}
            for p in tr['plans']:
                entries.setdefault(p['env_step'], {})[p['level']] = p
            pool = []
            for snap in tr['snapshots']:
                step = snap['step']; es = entries.get(step, {})
                if step + 10 > len(tr['actions']) or bool(tr['done'][:step].any()):
                    continue
                if not all(k in es for k in (1, 2)):
                    continue
                low, upper = es[1], es[2]
                if low['compute']['horizon'] != 2:
                    continue
                if not low['input'].get('goal_embed_0_in_upper_space', False):
                    continue
                if not torch.equal(low['input']['goal_embed_0'], upper['output']['predictions']['predicted_embed_0'][:, 1:2]):
                    continue
                pool.append((snap, low))
            assert len(pool) >= 2, (seed, task, len(pool))
            # One state in each half of eligible chronological states; no outcome stratification.
            halves = np.array_split(np.arange(len(pool)), 2)
            picks = [int(rng.choice(h)) for h in halves]
            files[str(path)] = sha(path)
            for slot, i in enumerate(picks):
                snap, low = pool[i]
                sid = f'seed{seed}_task{task:03d}_step{snap["step"]:03d}'
                row = dict(id=sid, seed=seed, task=task, step=snap['step'], slot=slot,
                           split=mapping[task], gpu=devices[task], eligible_states=len(pool))
                payload = dict(selection=row, snapshot=snap, initial_info=low['input'],
                               source_trace=str(path), source_sha256=files[str(path)])
                torch.save(payload, ROOT / 'states' / f'{sid}.pt')
                states.append(row)
            print('PREPARED', seed, task, flush=True)
    pilot = []
    for gpu in range(3):
        pilot.append(next(s['id'] for s in states if s['gpu'] == gpu and s['split'] == 'train' and s['seed'] == 42))
    write(ROOT / 'selection.json', dict(splits=splits, states=states, pilot_ids=pilot,
          task_identity='full starting qpos/qvel plus navigation goal xy', identity_to_task=identities,
          limitation='Existing tasks were used for previous diagnostics; test is internal holdout.'))
    for seed in SEEDS:
        path = ROOT.parent / f'ckpts/ant/ant_hjepa_l3/seed{seed}/ant_hjepa_l3_object.ckpt'
        files[str(path)] = sha(path)
    # Inputs selected for every split are frozen; test labels are not collected yet.
    for path in (ROOT / 'states').glob('*.pt'):
        files[str(path)] = sha(path)
    write(ROOT / 'input_manifest.json', dict(files=files))


def sha_bytes(x):
    import hashlib
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


if __name__ == '__main__':
    main()
