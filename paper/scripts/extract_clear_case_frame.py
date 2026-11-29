"""Export a visible earlier observation from the same saved successful trajectory."""
from pathlib import Path
import hashlib
import json
import numpy as np
import torch
from PIL import Image
PAPER=Path(__file__).resolve().parent.parent
ROOT=PAPER.parents[3]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    run=ROOT/'runs/e040_subgoal_commitment_20261122_v1'
    receipt_path=run/'done/F_FIXED_s42_t8.json'
    receipt=json.loads(receipt_path.read_text());attempt=Path(receipt['attempt'])
    source=attempt/'solves/0067.pt';trajectory_path=attempt/'trajectory.pt'
    normalizer_path=run/'assets/seed42/normalizer.pt'
    saved=torch.load(source,map_location='cpu',weights_only=False)
    assert saved['physical_step']==160 and saved['level']==1 and saved['branch']=='native'
    obs=saved['input']['observation'].numpy().reshape(64,64,3)
    assert obs.dtype==np.uint8
    trajectory=torch.load(trajectory_path,map_location='cpu',weights_only=False)
    stats=torch.load(normalizer_path,map_location='cpu',weights_only=False)['stats']['qpos']
    raw_qpos=saved['input']['qpos'].numpy().reshape(15)*np.asarray(stats['std'],dtype=float).reshape(15)+np.asarray(stats['mean'],dtype=float).reshape(15)
    assert np.allclose(raw_qpos,trajectory['states'][160,1:16],rtol=0,atol=1e-12)
    assert int(np.flatnonzero(np.asarray(trajectory['flags'])[:,0])[0])+1==222
    target=PAPER/'figures/case_frames/rescue_FIXED_t160.png'
    Image.fromarray(obs).save(target)
    manifest=dict(frame_key='rescue_FIXED_2',image=str(target.relative_to(PAPER)),
        image_sha256=sha(target),physical_step=160,checkpoint=42,task=8,arm='FIXED',
        field='input.observation',source=str(source.relative_to(ROOT)),
        observation_sha256=hashlib.sha256(obs.tobytes()).hexdigest(),
        denormalized_qpos_matches_saved_trajectory_atol_1e_minus12=True,
        first_success_step=222,
        selection='Visually inspected original native L1 observations at steps 140 through 220 of this same successful trajectory; step 160 shows the robot without foreground-wall occlusion. Selected for visual clarity only, not as a terminal observation.',
        sources={str(f.relative_to(ROOT)):sha(f) for f in [source,trajectory_path,normalizer_path,receipt_path]},
        scope='Unmodified original uint8 observation; no rerendering, simulation, model call, interpolation, or experimental-outcome change.')
    (PAPER/'figures/CASE_FRAME_SELECTION.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(target)
if __name__=='__main__':main()
