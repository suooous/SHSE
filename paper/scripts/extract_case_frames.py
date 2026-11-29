"""Extract original stored observations, without rendering, model calls or environment steps."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image

PAPER = Path(__file__).resolve().parent.parent
ROOT = PAPER.parents[3]
RUN = ROOT / 'runs/e040_subgoal_commitment_20261122_v1'

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    cases = json.loads((PAPER/'data/CASE_PROVENANCE.json').read_text())
    arrays, records, sources = {}, [], {}
    normalizer_path = RUN/'assets/seed42/normalizer.pt'
    stats = torch.load(normalizer_path, map_location='cpu', weights_only=False)['stats']['qpos']
    sources[str(normalizer_path.relative_to(ROOT))] = sha(normalizer_path)
    mean = np.asarray(stats['mean'], dtype=np.float64).reshape(15)
    scale = np.asarray(stats['std'], dtype=np.float64).reshape(15)
    for case in cases['cases']:
        tag, task, seed = case['tag'], case['task'], case['model_seed']
        for arm in ('B', 'FIXED'):
            receipt_path = RUN/'done'/f'F_{arm}_s{seed}_t{task}.json'
            receipt = json.loads(receipt_path.read_text())
            attempt = Path(receipt['attempt'])
            trajectory = torch.load(attempt/'trajectory.pt', map_location='cpu', weights_only=False)
            end = case['outcomes'][arm]['plotted_through_step']
            available = {}
            for path in sorted((attempt/'solves').glob('*.pt')):
                d = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
                step = d['physical_step']
                if d['level'] != 1 or d['branch'] != 'native' or step > end:
                    continue
                obs = d['input']['observation'].numpy().reshape(64,64,3)
                qpos = d['input']['qpos'].numpy().reshape(15)
                assert obs.dtype == np.uint8
                assert np.allclose(qpos*scale+mean, trajectory['states'][step,1:16], rtol=0, atol=1e-12)
                available.setdefault(step, (path, obs.copy()))
            times = [10,100,max(available)]
            assert len(set(times)) == 3
            for i,step in enumerate(times):
                path, obs = available[step]
                key = f'{tag}_{arm}_{i}'
                arrays[key] = obs
                sources[str(path.relative_to(ROOT))] = sha(path)
                records.append(dict(key=key, task=task, checkpoint=seed, arm=arm,
                    physical_step=step, source=str(path.relative_to(ROOT)),
                    field='input.observation', shape=[64,64,3],
                    observation_sha256=hashlib.sha256(obs.tobytes()).hexdigest(),
                    denormalized_qpos_matches_saved_trajectory_atol_1e_minus12=True))
            sources[str(receipt_path.relative_to(ROOT))] = sha(receipt_path)
            sources[str((attempt/'trajectory.pt').relative_to(ROOT))] = sha(attempt/'trajectory.pt')
    image_dir = PAPER/'figures/case_frames'
    image_dir.mkdir(exist_ok=True)
    for key, frame in arrays.items():
        Image.fromarray(frame).save(image_dir/f'{key}.png')
    target = PAPER/'data/case_frames.npz'
    np.savez_compressed(target, **arrays)
    manifest = dict(selection='Existing first audited rescue/loss cases; for each arm use steps 10,100,and the last native L1 input at or before first success or episode end.',
        scope='Original 64x64 uint8 simulator observations; no reconstruction, interpolation, rerendering, model forward, or environment execution. Outcome-selected qualitative examples.',
        frames=records,sources=sources,snapshot_sha256=sha(target))
    (PAPER/'data/CASE_FRAMES_PROVENANCE.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps([{'key':r['key'],'step':r['physical_step']} for r in records]))

if __name__ == '__main__':
    main()
