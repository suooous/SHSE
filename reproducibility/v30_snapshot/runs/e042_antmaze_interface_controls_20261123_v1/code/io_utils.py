"""Finite E029 experiment utilities; importing this module starts nothing."""
import hashlib,json,os,pickle,time
from collections import deque
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
W=Path(__file__).resolve().parents[4] if 'runs' not in str(Path(__file__).resolve().parent) else Path(__file__).resolve().parents[3]
ROOT=Path(os.environ.get('E040_ROOT',str(W/'runs/e042_antmaze_interface_controls_20261123_v1'))).resolve()
W=ROOT.parent.parent
PYTHON=W/'envs/hjepa-v100/bin/python'
def now(): return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
def read(p): return json.loads(Path(p).read_text())
def clean(v):
    if isinstance(v,dict):return {str(k):clean(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)):return [clean(x) for x in v]
    if hasattr(v,'tolist'):return clean(v.tolist())
    if isinstance(v,float) and not __import__('math').isfinite(v):return None
    if isinstance(v,Path):return str(v)
    return v

def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+f'.{os.getpid()}.tmp');tmp.write_text(json.dumps(clean(v),ensure_ascii=False,indent=2,allow_nan=False)+'\n');tmp.replace(p)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()
def cpu(x):
    import torch,numpy as np
    if torch.is_tensor(x):return x.detach().cpu().clone()
    if isinstance(x,np.ndarray):return x.copy()
    if isinstance(x,dict):return {k:cpu(v) for k,v in x.items()}
    if isinstance(x,list):return [cpu(v) for v in x]
    if isinstance(x,tuple):return tuple(cpu(v) for v in x)
    return x

def digest(x):
    import numpy as np,torch
    h=hashlib.sha256()
    def visit(v):
        if torch.is_tensor(v):v=v.detach().cpu().contiguous().numpy()
        if isinstance(v,np.ndarray) and v.dtype.hasobject:
            visit(v.tolist());return
        if isinstance(v,np.ndarray):
            h.update(b'array'+str(v.dtype).encode()+str(v.shape).encode());h.update(v.tobytes());return
        if isinstance(v,dict):
            h.update(b'dict')
            for k in sorted(v,key=str):
                if str(k) in ('render_time','wall_clock','wall_clock_per_env','guidance_seconds'):continue
                visit(str(k));visit(v[k])
        elif isinstance(v,(list,tuple,deque)):
            h.update(b'seq'+str(len(v)).encode())
            for a in v:visit(a)
        else:h.update((type(v).__name__+':'+repr(v)).encode())
    visit(x);return h.hexdigest()
def save(p,x):
    import torch
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+f'.{os.getpid()}.tmp');torch.save(cpu(x),tmp);tmp.replace(p)
def load(p):
    import torch
    return torch.load(p,map_location='cpu',weights_only=False)
def storage():
    total=0
    for p in ROOT.rglob('*'):
        try:
            if p.is_symlink():continue
            st=p.stat()
        except FileNotFoundError:continue
        if __import__('stat').S_ISREG(st.st_mode):total+=st.st_size
    return total
def verify():
    cfg=read(ROOT/'CONFIG.json');frozen=read(ROOT/'CONFIG_FROZEN.json')
    assert all(cfg[k]==v for k,v in frozen.items() if k not in ('start_epoch','deadline_epoch','engineering_deadline_epoch')),'config drift'
    for f,s in read(ROOT/'PROTOCOL_MANIFEST.json').items():
        assert sha(f)==s,('protocol changed',f)
    for f,s in read(ROOT/'CODE_MANIFEST.json').items():
        assert sha(f)==s,('code changed',f)

def seeds_all(seed):
    import random,numpy as np,torch
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
def settings():
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('highest');torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True)
def runtime_imports():
    import sys
    repo=ROOT/'code/repo'
    sys.path[:0]=[str(repo),str(repo/'h_jepa')]
    import planning_eval as pe,stable_worldmodel as swm
    return pe,swm
