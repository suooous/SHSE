"""Offline fixed-candidate comparison; all four selectors share execution labels."""
import argparse
import numpy as np
import torch
from calibration_common import ROOT, read, write
from calibration_train import load_predictor
from calibration_report import aggregate


def main(seed):
    spec=read(ROOT/'models'/f'seed{seed}'/'selection.json')
    predictors={k:load_predictor(seed,v) for k,v in spec['by_kind'].items()}
    rows=[]
    for row in read(ROOT/'selection.json')['states']:
        if row['seed']!=seed or row['split']!='test':continue
        data=torch.load(ROOT/'data'/row['id']/'dataset.pt',weights_only=False)
        y,j=data['actual_costs'],data['candidates']['model_costs'];oracle=float(y.min())
        values={'random_expected':float(y.mean()),'model':float(y[int(j.argmin())])}
        for kind,predictor in predictors.items():
            delta=predictor(data['features']);lam=spec['by_kind'][kind]['lambda']
            values[kind]=float(y[int((j+lam*delta).argmin())])
        for name,value in values.items():
            rows.append(dict(**row,selector=name,actual_mse=value,regret=value-oracle,
                             difference_from_model=value-values['model'],candidate_oracle_mse=oracle))
    summary={name:{metric:aggregate([r for r in rows if r['selector']==name],metric)
                      for metric in ('actual_mse','regret','difference_from_model')}
             for name in ('random_expected','model','linear','mlp')}
    write(ROOT/f'RANKING_seed{seed}.json',dict(seed=seed,summary=summary,rows=rows))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--seed',type=int,required=True);args=ap.parse_args();main(args.seed)
