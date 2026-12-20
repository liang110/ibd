"""HMP2-informed R4 Monte Carlo experiment with analytic AUROC targets (S15h)."""
from pathlib import Path
import argparse
import os
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[name]='1'
import numpy as np
import pandas as pd
from scipy.special import ndtr, ndtri

ROOT = Path(__file__).resolve().parents[1]
NAMES = ['R4_constant_unstratified','R4_matched_bernoulli','R4_matched_stratified']
TERMS = ['A','E','E_minus_A']

def pools(registry):
    order = pd.read_csv(ROOT/'examples/cross_window_demo/order_hmp2_full.csv')
    df = pd.read_csv(registry,usecols=['direction','bootstrap_cluster','outcome_ibd','sample_id'])
    x = df[df.direction=='NielsenESP_to_HMP2_full'].drop_duplicates()
    assert len(x)==1584 and len(order)==1584
    z = x.merge(order,on='sample_id',validate='1:1')
    assert len(z)==1584 and (z.bootstrap_cluster==z.participant_id).all()
    n = z.groupby(['participant_id','outcome_ibd']).size().reset_index(name='m')
    visits = [n[n.outcome_ibd==v].m.to_numpy() for v in [1,0]]
    assert [(len(m),m.sum()) for m in visits]==[(103,1172),(27,412)]
    g = pd.read_csv(next((ROOT/'supplementary_tables').glob('*_S15g_*')))
    for m,c in zip(visits,['cases','controls']):
        np.testing.assert_array_equal(np.sort(m),np.repeat(g.specimens,g[c]))
    return visits

def target(cases):
    h = ndtr(np.where(cases<=3,1.05,1.9)/np.sqrt(2*(.85**2+.65**2+.25**2)))
    a,e = np.average(h,weights=cases),h.mean()
    return [a,e,e-a]

def cohort(j,seed,visits,B):
    rng = np.random.default_rng(seed)
    y = np.arange(130)<103
    if j==1:
        while True:
            y = rng.binomial(1,103/130,size=130).astype(bool)
            if 2<=y.sum()<=128: break
    m = np.zeros(130,int)
    for mask,pool in zip((y,~y),visits):
        m[mask] = rng.choice(pool,mask.sum())
    u = rng.normal(np.where(y,np.where(m<=3,.20,1.05),-.85),.85)
    start=np.cumsum(m)-m
    noise = rng.normal(size=m.sum())*.65
    for first,k in zip(start,m):
        for i in range(first+1,first+k):
            noise[i]=.6*noise[i-1]+.8*noise[i]
    score = np.repeat(u,m)+noise+rng.normal(0,.25,(2,m.sum()))
    draws = np.empty((B,130))
    if j==2:
        for mask in [y,~y]:
            draws[:,mask]=rng.multinomial(mask.sum(),np.full(mask.sum(),1/mask.sum()),size=B)
    else:
        r=0
        while r<B:
            a=rng.multinomial(130,np.full(130,1/130),size=max(B-r,64))
            b=a[(a[:,y].sum(1)>0)&(a[:,~y].sum(1)>0)][:B-r]
            draws[r:r+len(b)]=b
            r+=len(b)
    w=np.vstack([np.ones(130),draws,1-np.eye(130)])
    tag=np.repeat(y,m)
    a,b=m[y],m[~y]
    k=np.zeros((len(a),len(b)))
    for z in score:
        diff=z[tag,None]-z[None,~tag]
        v=(diff>0)+.5*(diff==0)
        k+=.5*np.add.reduceat(np.add.reduceat(v,np.cumsum(a)-a,axis=0),np.cumsum(b)-b,axis=1)
    k/=a[:,None]*b
    def auc(l,r):
        return np.einsum('ij,ij->i',l@k,r)/(l.sum(1)*r.sum(1))
    A=auc(w[:,y]*a,w[:,~y]*b)
    E=auc(w[:,y],w[:,~y])
    out=[]
    for s in [A,E,E-A]:
        t=s[0]
        bs=s[1:1+B]
        jk=s[1+B:]
        d=jk.mean()-jk
        acc=(d**3).sum()/(6*(d@d)**1.5) if d@d>0 else 0
        z=ndtri(np.clip(((bs<t).sum()+.5*(bs==t).sum())/B,.5/B,1-.5/B))
        q=np.array([.025,.975])
        h=z+ndtri(q)
        adj=np.where(abs(1-acc*h)>1e-12,ndtr(z+h/(1-acc*h)),q)
        out.append([t,*np.quantile(bs,np.r_[q,adj],method='linear')])
    return out

def main(args):
    visits=pools(args.registry)
    ref=target(visits[0])
    old=pd.read_csv(next((ROOT/'supplementary_tables').glob('*_S15b_*')))
    rows=[]
    args.output.mkdir(exist_ok=True,parents=True)
    for j,design in enumerate(NAMES):
        seed=(20261204+j)*10000
        vals=np.array([cohort(j,seed+i,visits,2000) for i in range(1000)])
        np.save(args.output/(design+'.npy'),vals)
        for i,term in enumerate(TERMS):
            z=old[(old.regime==design)&(old.estimand==term)&(old.metric=='roc_auc')].iloc[0]
            t,lo,hi,bl,bh=vals[:,i,:].T
            def count(x,left,right): return int(np.sum((left<=x)&(x<=right)))
            cp,cb=count(ref[i],lo,hi),count(ref[i],bl,bh)
            print(design,term,t.mean()-z.mean_estimate,cp,cb,flush=True)
            np.testing.assert_allclose(t.mean(),z.mean_estimate,atol=2e-13,rtol=0)
            assert [count(z.own_truth,lo,hi),count(z.own_truth,bl,bh)]==[round(z.pct_coverage_95*1000),round(z.bca_coverage_95*1000)]
            rows.append(dict(regime=design,estimand=term,metric='roc_auc',reference=ref[i],
                cohorts=1000,draws=2000,first_seed=seed,mean_estimate=t.mean(),bias=t.mean()-ref[i],
                percentile_hits=cp,bca_hits=cb,percentile_coverage=cp/1000,bca_coverage=cb/1000))
    pd.DataFrame(rows).to_csv(args.output/'Supplementary_Table_S15h_analytic_AUROC.csv',index=False)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--registry',type=Path,required=True)
    p.add_argument('--output',type=Path,default=Path('results/r4'))
    main(p.parse_args())
