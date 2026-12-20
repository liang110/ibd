"""Empirical-population calibration of paired AUROC intervals (S15f).

The outer sample is drawn from the observed HMP2 participant distribution.
The inner sample is drawn from the outer sample. Scores for every model, visit
and run travel together. No prediction model is trained in this calculation.
"""
import os
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[name]='1'
from pathlib import Path
import argparse
import sys
import numpy as np
import pandas as pd

DEMO=Path(__file__).resolve().parents[1]/'examples'/'cross_window_demo'
sys.path.insert(0,str(DEMO))
from run_group_decomposition import kernels, as_metrics, require
from simulate_group_coverage import draws

def observed(registry):
    order=pd.read_csv(DEMO/'order_hmp2_full.csv').sort_values(['participant_id','retained_order'])
    frame=pd.read_csv(registry,float_precision='round_trip')
    require(len(frame)==638000, 'Registry count')
    frame=frame.loc[frame.direction=='NielsenHB_2014_to_HMP2_full']
    counts=order.groupby('participant_id',sort=False).size()
    runs=[]
    for model in ('logistic_l2','shallow_mlp_es_off'):
        sub=frame[frame.model==model]
        y=sub.groupby('bootstrap_cluster').outcome_ibd
        require(y.nunique().eq(1).all(),'Conflicting labels')
        labels=y.first().loc[counts.index].to_numpy(int)
        if runs:
            np.testing.assert_array_equal(labels,reference)
        reference=labels
        z=sub.pivot(index='split',columns='sample_id',values='probability').loc[:,order.sample_id].to_numpy()
        require(z.shape==(10,1584) and np.all((z>=0)&(z<=1)),'Invalid probabilities')
        require(len(sub)==z.size and sub.merge(order,on='sample_id').eval('bootstrap_cluster==participant_id').all(),'Roster')
        k=as_metrics(kernels(z,counts.to_numpy(),labels))
        runs.append(np.stack([k[t] for t in ('control','control_window','control_averaging','joint','case','interaction')]))
    require(runs[0].shape==(6,103,27),'Class size mismatch')
    v=np.concatenate((runs[0],runs[1],runs[0]-runs[1]))
    np.testing.assert_allclose(v[::6], v[1::6]+v[2::6],atol=2e-15,rtol=0)
    return v

def evaluate(k, a, b):
    size,p,q=k.shape
    v=(a @ k.transpose(1,0,2).reshape(p,-1)).reshape(-1,size,q)
    return np.einsum('ijk,ik->ij',v,b)/(a.sum(1)*b.sum(1))[:,None]

def run(args):
    k=observed(args.registry)
    base=k.mean((1,2))
    rng,boot=(np.random.default_rng(s) for s in np.random.SeedSequence(args.seed).spawn(2))
    vals=[]; bounds=[]; rejected=0
    for r in range(args.cohorts):
        n=int(rng.binomial(130,103/130))
        if n in (0,130):
            raise ValueError('Outer sample with a single class')
        ix=rng.integers(103,size=n)
        iy=rng.integers(27,size=130-n)
        sub=k[:,ix,:][:,:,iy]
        samples,dropped=draws(boot,n,130-n,args.draws)
        rejected+=dropped
        samples=samples[:args.draws+1]
        s=evaluate(sub,samples[:,:n],samples[:,n:])
        if r==0:
            np.testing.assert_allclose(s[0],sub.mean((1,2)),rtol=0,atol=1e-14)
            a,b=samples[1,:n].astype(int),samples[1,n:].astype(int)
            direct=np.repeat(np.repeat(sub,a,axis=1),b,axis=2).mean((1,2))
            np.testing.assert_allclose(s[1],direct,rtol=0,atol=1e-14)
        np.testing.assert_allclose(s[:,12:],s[:,:6]-s[:,6:12],rtol=0,atol=1e-14)
        vals.append(s[0]);bounds.append(np.quantile(s[1:],[.025,.975],axis=0,method='linear'))
    lo,hi=np.moveaxis(np.array(bounds),1,0)
    coverage=np.mean((lo<=base)&(base<=hi),axis=0)
    df=pd.DataFrame(dict(source='Nielsen-full',target='HMP2-full',path='C',
        model=np.repeat(['logistic_l2','shallow_mlp_es_off','L2_minus_MLP'],6),
        term=['first_total','first_window','first_averaging','joint','case_only','interaction']*3,
        U=130,cohorts=args.cohorts,draws=args.draws,seed=args.seed,reference_pp=base*100,
        empirical_mean_pp=100*np.mean(vals,0),empirical_sd_pp=100*np.std(vals,0,ddof=1),
        percentile_coverage_pct=coverage*100,mcse_pp=100*np.sqrt(coverage*(1-coverage)/args.cohorts),
        mean_width_pp=100*(hi-lo).mean(0),rejected_draws=rejected))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    df.to_csv(args.output,index=False,float_format='%.14g')
    print(df.to_string(index=False))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--registry',required=True,type=Path)
    p.add_argument('--output',type=Path,default=Path('results/Supplementary_Table_S15f_paired_empirical_coverage.csv'))
    p.add_argument('--seed',type=int,default=581732)
    p.add_argument('--cohorts',type=int,default=1000)
    p.add_argument('--draws',type=int,default=2000)
    run(p.parse_args())
