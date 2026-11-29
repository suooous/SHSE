"""Post-hoc CPU sensitivity of saved E046 endpoints; never load models or environments."""
import ast
import csv
import hashlib
import heapq
import json
import math
import random
from collections import defaultdict, deque
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
import torch

PAPER = Path(__file__).resolve().parent.parent
ROOT = PAPER.parents[3]
RUN = ROOT / 'runs/e046_shse_horizon_mechanism_20261124_v1'
OUT = PAPER / 'notes/interface_revision_v16_20261124'

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def extract_function(path, name, namespace):
    tree = ast.parse(path.read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), namespace)
    return namespace[name]

class MazeDistances:
    def __init__(self, geometry):
        self.unit = geometry['maze_unit']
        self.offset = np.array([geometry['offset_x'], geometry['offset_y']])
        self.grid = np.array(geometry['maze_map'])
        self.cells = np.argwhere(self.grid == 0)
        # Geometry below is measured in maze-cell units, with integer centers.
        self.centers = self.cells[:, ::-1].astype(float)
        wall_centers = np.argwhere(self.grid == 1)[:, ::-1].astype(float)
        self.wall_lo, self.wall_hi = wall_centers-.5, wall_centers+.5
        self.eps = 1e-6
        self.corners = np.concatenate([self.centers + [dx*(.5-self.eps), dy*(.5-self.eps)]
            for dx,dy in [(-1,-1),(-1,1),(1,-1),(1,1)]])
        self.graphs = {}
        for name,nodes in [('center8',self.centers),('corner_visibility',self.corners)]:
            matrix = np.full((len(nodes),len(nodes)),np.inf)
            np.fill_diagonal(matrix,0)
            for i,a in enumerate(nodes):
                visible = self.visible(a,nodes)
                if name == 'center8':
                    visible &= (np.abs(nodes-a).max(axis=1)<=1.0000001)
                matrix[i,visible] = np.linalg.norm(nodes[visible]-a,axis=1)
            assert np.allclose(matrix,matrix.T)
            for k in range(len(nodes)):
                matrix = np.minimum(matrix,matrix[:,k,None]+matrix[None,k,:])
            assert np.isfinite(matrix).all(), name
            self.graphs[name] = (nodes,matrix)
        self.cache = {}
        self.goal_cost = {}
        self.raw = NS(maze_map=self.grid,_maze_unit=self.unit,
            _offset_x=self.offset[0],_offset_y=self.offset[1],
            xy_to_ij=lambda xy: (int((xy[1]+self.offset[1]+.5*self.unit)/self.unit),
                                int((xy[0]+self.offset[0]+.5*self.unit)/self.unit)),
            ij_to_xy=lambda ij: np.array([ij[1],ij[0]])*self.unit-self.offset)
        self.world = NS(envs=NS(unwrapped=NS(envs=[NS(unwrapped=self.raw)])))
        self.original = extract_function(RUN/'code/sources.py','path_distance',
            {'np':np,'math':math,'heapq':heapq})
        # Conservative closed-wall visibility rejects wall-boundary/corner contact.
        assert self.visible(np.array([1.,1.]),np.array([[2.,1.]])).item()
        assert not self.visible(np.array([2.,1.]),np.array([[4.,1.]])).item()

    def visible(self,a,ends):
        delta = ends[:,None,:]-a
        parallel = np.abs(delta)<1e-14
        safe_delta = np.where(parallel,1.,delta)
        t1 = (self.wall_lo[None,:,:]-a)/safe_delta
        t2 = (self.wall_hi[None,:,:]-a)/safe_delta
        lo,hi = np.minimum(t1,t2),np.maximum(t1,t2)
        inside = (a>=self.wall_lo)&(a<=self.wall_hi)
        lo = np.where(parallel,np.where(inside[None,:,:],-np.inf,np.inf),lo)
        hi = np.where(parallel,np.where(inside[None,:,:],np.inf,-np.inf),hi)
        entry = np.maximum(lo.max(axis=2),0.)
        leave = np.minimum(hi.min(axis=2),1.)
        return ~np.any(entry<=leave+1e-12,axis=1)

    def distances(self,xy,goal,success=False):
        if success:
            return dict(original=0.,center8=0.,corner_visibility=0.)
        key=tuple(xy)+tuple(goal)
        if key in self.cache:return self.cache[key]
        a=(np.asarray(xy)+self.offset)/self.unit
        g=(np.asarray(goal)+self.offset)/self.unit
        result={'original':self.original(self.world,xy=np.asarray(xy),goal=np.asarray(goal))}
        direct=self.visible(a,g[None,:]).item()
        for name,(nodes,paths) in self.graphs.items():
            gkey=(name,tuple(g))
            if gkey not in self.goal_cost:
                links=np.where(self.visible(g,nodes),np.linalg.norm(nodes-g,axis=1),np.inf)
                self.goal_cost[gkey]=np.min(paths+links[None,:],axis=1)
            links=np.where(self.visible(a,nodes),np.linalg.norm(nodes-a,axis=1),np.inf)
            value=np.min(links+self.goal_cost[gkey])
            if direct:value=min(value,np.linalg.norm(a-g))
            assert np.isfinite(value)
            result[name]=float(value)
        self.cache[key]=result
        return result

def main():
    OUT.mkdir(exist_ok=True)
    evidence={}
    def read_json(path):
        evidence[str(path.relative_to(ROOT))]=sha(path)
        return json.loads(path.read_text())
    def read_trace(path):
        evidence[str(path.relative_to(ROOT))]=sha(path)
        trace=torch.load(path,map_location='cpu',weights_only=False)
        assert len(trace['xy'])==trace['actual_steps']+1
        assert np.array_equal(np.asarray(trace['xy']),np.asarray(trace['states'])[:,1:3])
        return trace
    geometry_path=PAPER/'figures/MAZE_GEOMETRY.json'
    geometry=read_json(geometry_path)
    metric=MazeDistances(geometry)
    digest=extract_function(RUN/'code/io_utils.py','digest',{'hashlib':hashlib,'deque':deque})
    frozen=list(csv.DictReader((PAPER/'data/e046_results.csv').open()))
    lookup={(r['job'],r['branch']):r for r in frozen}
    keys=read_json(RUN/'FORMAL_JOBS.json')
    rows=[];max_error=0.;formal_steps=0;initialization_steps=0;trace_steps=0
    first_names={'H1R':'H1','H2R':'H2','H2T':'H2','H2PLUS_R':'H2PLUS'}
    tails={'H1R':'H1_R_tail','H2R':'H2_R_tail','H2T':'H2_T_tail','H2PLUS_R':'H2PLUS_R_tail'}
    for index,key in enumerate(keys):
        receipt=read_json(RUN/'done'/f'{key}.json')
        assert receipt['complete'] and not receipt['error']
        attempt=Path(receipt['attempt'])
        traces={path.stem:read_trace(path) for path in sorted((attempt/'trajectories').glob('*.pt'))}
        executed=sum(t['actual_steps'] for t in traces.values())
        assert executed+receipt['initialization_steps']==receipt['interaction_steps']
        formal_steps+=receipt['interaction_steps'];initialization_steps+=receipt['initialization_steps'];trace_steps+=executed
        for branch,reference in receipt['branches'].items():
            first=traces[first_names[branch]+'_first']
            tail=traces.get(tails[branch]) if not first['success'] else None
            assert digest(first)==reference['first_trajectory_hash']
            assert (digest(tail) if tail else None)==reference['tail_trajectory_hash']
            goal=np.asarray(first['initial_observation']['goal_xy']).reshape(2)
            start=np.asarray(first['xy'][0]);end=np.asarray((tail or first)['xy'][-1])
            success=bool(reference['diagnostic_success'])
            d0=metric.distances(start,goal);d20=metric.distances(end,goal,success)
            refrow=lookup[key,branch]
            progress={name:d0[name]-d20[name] for name in d0}
            error=max(abs(progress['original']-reference['progress20']),abs(progress['original']-float(refrow['progress20'])))
            max_error=max(max_error,error);assert error<1e-11
            rows.append(dict(job=key,source_key=receipt['source_key'],seed=int(receipt['seed']),task=int(receipt['task']),
                branch=branch,success=success,x0=float(start[0]),y0=float(start[1]),x20=float(end[0]),y20=float(end[1]),
                goal_x=float(goal[0]),goal_y=float(goal[1]),**progress))
        if index%50==49:print('Audited sources',index+1,flush=True)
    assert len(rows)==960 and len(keys)==300
    assert formal_steps==17693 and initialization_steps==1500 and trace_steps==16193
    attempts=[json.loads(path.read_text()) for path in (RUN/'attempts').glob('*/*/result.json')]
    all_steps=sum(r['interaction_steps'] for r in attempts)
    assert all_steps==18934 and all_steps-formal_steps==1241
    by_source=defaultdict(dict)
    for r in rows:by_source[r['source_key']][r['branch']]=r
    comparisons={}
    for name in ('original','center8','corner_visibility'):
        comparisons[name]={}
        for left,right in [('H1R','H2R'),('H2T','H2R'),('H2T','H1R'),('H2PLUS_R','H2R')]:
            by_task=defaultdict(list);by_seed=defaultdict(list);state_values=[]
            for branches in by_source.values():
                if left not in branches:continue
                r=branches[left];difference=r[name]-branches[right][name]
                by_task[r['task']].append(difference);by_seed[r['seed']].append(difference);state_values.append(difference)
            assert all(len(v)==6 for v in by_task.values())
            task_values=np.array([np.mean(by_task[t]) for t in sorted(by_task)])
            rng=random.Random(20261124)
            bootstrap=np.array([np.mean(rng.choices(task_values,k=len(task_values))) for _ in range(10000)])
            comparisons[name][left+'-'+right]=dict(mean=float(task_values.mean()),ci95=np.quantile(bootstrap,[.025,.975]).tolist(),
                tasks=len(by_task),states=len(state_values),positive_states=sum(x>0 for x in state_values),
                negative_states=sum(x<0 for x in state_values),by_checkpoint={str(k):float(np.mean(v)) for k,v in by_seed.items()})
    for f in ['code/sources.py','code/io_utils.py','RESULTS.json','queries/AUDIT.json']:
        evidence[str((RUN/f).relative_to(ROOT))]=sha(RUN/f)
    evidence[str((PAPER/'data/e046_results.csv').relative_to(ROOT))]=sha(PAPER/'data/e046_results.csv')
    result=dict(scope='Post-hoc descriptive sensitivity on all original endpoints; no models, environment, rerendering or new branch execution.',
        sources=300,branches=960,task_clusters=50,original_progress_max_abs_error=max_error,
        metrics={'original':'Frozen four-neighbor center graph and original endpoint visibility, extracted as a pure function.',
                 'center8':'Eight-neighbor center graph with closed-wall segment collision checks and visible endpoint connections.',
                 'corner_visibility':'All-pairs visibility graph of free-cell corners inset 1e-6 cell; closed-wall collision checks. Point-root diagnostic, not body-radius geodesic.'},
        inference='All alternative intervals descriptive 95%, 10000 task-cluster bootstrap draws, Python Random seed 20261124; no change to frozen primary endpoint or 97.5% intervals.',
        comparisons=comparisons,interaction_accounting={'experiment':'E046 only','unit':'primitive environment control steps, not MuJoCo integration substeps',
            'formal_unique_control_steps':trace_steps,'formal_initialization_steps':initialization_steps,'formal_total':formal_steps,
            'engineering_total':all_steps-formal_steps,'all_total':all_steps,'shared_H2_first_segments_counted_once':True},
        evidence_sha256=evidence)
    (OUT/'DISTANCE_SENSITIVITY.json').write_text(json.dumps(result,indent=2)+'\n')
    with (OUT/'DISTANCE_ENDPOINTS.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print(json.dumps({name:{c:values[c] for c in ['H1R-H2R','H2T-H2R']} for name,values in comparisons.items()},indent=2))
    print('Accounting',result['interaction_accounting'])

if __name__=='__main__':main()
