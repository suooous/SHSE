"""Small residual calibrators trained only on the frozen training tasks."""
import argparse
import copy
import json
import numpy as np
import torch
from torch import nn
from calibration_common import ROOT, SEEDS, read, write, sha


def network(dim, width):
    return nn.Linear(dim,1) if width==0 else nn.Sequential(nn.Linear(dim,width),nn.ReLU(),nn.Linear(width,1))


def dataset(seed, split):
    rows=[r for r in read(ROOT/'selection.json')['states'] if r['seed']==seed and r['split']==split]
    data=[torch.load(ROOT/'data'/r['id']/'dataset.pt',weights_only=False) for r in rows]
    assert all((ROOT/'data'/r['id']/'COMPLETE.json').exists() for r in rows)
    return rows,torch.cat([d['features'] for d in data]),torch.stack([d['actual_costs'] for d in data]),torch.stack([d['candidates']['model_costs'] for d in data])


def task_average(rows, values):
    return float(np.mean([np.mean([float(v) for r,v in zip(rows,values) if r['task']==t])
                          for t in sorted({r['task'] for r in rows})]))


def train(seed):
    folder=ROOT/'models'/f'seed{seed}';folder.mkdir(exist_ok=True)
    if (folder/'selection.json').exists():return
    tr,x,y,j=dataset(seed,'train');va,vx,vy,vj=dataset(seed,'validation')
    mean=x.mean(0);std=x.std(0).clamp_min(.01)
    residual=(y-j).flatten();rmean=residual.mean();rstd=residual.std().clamp_min(1e-6)
    tx=((x-mean)/std).cuda();target=((residual-rmean)/rstd).cuda()
    vtx=((vx-mean)/std).cuda();vt=((vy-vj).flatten()-rmean).div(rstd).cuda()
    configs=[('linear',0,wd) for wd in (.0001,.01,1.)]+[('mlp',width,wd) for width in (16,32) for wd in (.001,.1)]
    results=[]
    for idx,(kind,width,decay) in enumerate(configs):
        torch.manual_seed(20261025+seed)
        net=network(x.shape[1],width).cuda()
        opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=decay)
        best=float('inf');best_state=None;best_epoch=0
        for epoch in range(300):
            net.train();opt.zero_grad(set_to_none=True)
            loss=nn.functional.smooth_l1_loss(net(tx).flatten(),target)
            loss.backward();opt.step()
            if epoch%5==0:
                net.eval()
                with torch.no_grad():vl=float(nn.functional.smooth_l1_loss(net(vtx).flatten(),vt))
                if vl<best:
                    best=vl;best_state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()};best_epoch=epoch
                if epoch-best_epoch>=50:break
        net.load_state_dict(best_state);net.eval()
        with torch.no_grad():delta=(net(vtx).flatten().cpu()*rstd+rmean).reshape_as(vj)
        name=f'{kind}_{idx}'
        path=folder/f'{name}.pt'
        torch.save(dict(width=width,dim=x.shape[1],state=best_state,mean=mean,std=std,
            residual_mean=rmean,residual_std=rstd,training_tasks=sorted({r['task'] for r in tr})),path)
        for lam in (0.,.25,.5,1.):
            chosen=(vj+lam*delta).argmin(1)
            costs=vy[torch.arange(len(va)),chosen]
            results.append(dict(name=name,kind=kind,width=width,weight_decay=decay,lambda_=lam,
                validation_actual_mse=task_average(va,costs),epoch=best_epoch,validation_huber=best))
        print('TRAIN',seed,name,best_epoch,flush=True)
    # Ties favor zero lambda, then linear, then smaller model. No test access here.
    results.sort(key=lambda r:(r['validation_actual_mse'],r['lambda_'],r['width']))
    selected=dict(results[0]);selected['lambda']=selected.pop('lambda_')
    by_kind={}
    for kind in ('linear','mlp'):
        r=dict(next(r for r in results if r['kind']==kind));r['lambda']=r.pop('lambda_');by_kind[kind]=r
    write(folder/'selection.json',dict(selected=selected,by_kind=by_kind,grid=results,
        training_tasks=sorted({r['task'] for r in tr}),validation_tasks=sorted({r['task'] for r in va}),
        model_sha256={p.name:sha(p) for p in folder.glob('*.pt')}))


def load_predictor(seed, spec):
    if spec['lambda']==0:
        # A true fallback: do not pay for an inference whose output is discarded.
        return lambda x: torch.zeros(len(x))
    path=ROOT/'models'/f'seed{seed}'/f'{spec["name"]}.pt'
    expected=read(path.parent/'selection.json')['model_sha256'][path.name]
    assert sha(path)==expected
    payload=torch.load(path,weights_only=False)
    net=network(payload['dim'],payload['width']).cuda().eval().requires_grad_(False)
    net.load_state_dict(payload['state'])
    mean,std=payload['mean'].cuda(),payload['std'].cuda()
    def predict(x):
        with torch.no_grad():
            return (net((x.cuda()-mean)/std).flatten()*payload['residual_std'].cuda()+payload['residual_mean'].cuda()).cpu()
    return predict


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--seed',type=int,required=True);args=ap.parse_args()
    torch.set_num_threads(4);train(args.seed)
