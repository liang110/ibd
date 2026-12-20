"""Participant means and group-specific concordance changes in HMP2 (S19f)."""
import argparse
from pathlib import Path
from statistics import mean
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
ROOT=Path(__file__).resolve().parents[1]
def h(u,v):
    return np.greater(u,v)+0.5*np.equal(u,v)

def run(registry, output):
    order=pd.read_csv(ROOT/'examples/cross_window_demo/order_hmp2_full.csv').sort_values(['participant_id','retained_order'])
    n=order.groupby('participant_id',sort=False).size()
    assert tuple(np.quantile(n,[0,.25,.5,.75,1]))==(1,9,12,16,24)
    starts=np.cumsum(n.to_numpy())-n.to_numpy()
    f=pd.read_csv(registry,float_precision='round_trip')
    assert len(f)==638000
    def read(name):
        return pd.read_csv(next((ROOT/'supplementary_tables').glob('*_'+name+'_*')))
    m=read('S12m').set_index(['direction','model','term']).point_pp
    v=read('S12v').set_index(['source','model','path'])
    cal=read('S19a').set_index(['direction','model','unit'])
    rows=[]
    for key,src in [('NielsenESP','Nielsen-ESP'),('NielsenHB_2014','Nielsen-full'),('PRISM','PRISM')]:
        direction=key+'_to_HMP2_full'
        for model in ['logistic_l2','shallow_mlp_es_off','elastic_net','linear_svm','xgboost','random_forest']:
            u=f.loc[(f.direction==direction)&(f.model==model)]
            y=u.groupby('bootstrap_cluster').outcome_ibd
            assert y.nunique().eq(1).all()
            pos=y.first().loc[n.index].to_numpy()==1
            z=u.pivot(index='split',columns='sample_id',values='probability').loc[:,order.sample_id].to_numpy()
            assert z.shape==(10,1584) and pos.sum()==103 and np.isfinite(z).all()
            pts=[]
            for i,p in enumerate(z,1):
                parts=np.split(p,starts[1:])
                q=np.array([mean(x) for x in parts])
                med=np.array([np.median(x) for x in parts])
                a,b=p[starts[pos]],p[starts[~pos]]
                fe=np.array([h(a[:,None],x).mean(1) for x,k in zip(parts,pos) if not k])
                ef=np.array([h(x[:,None],b).mean(0) for x,k in zip(parts,pos) if k])
                fm=h(a[:,None],q[~pos]).T
                mf=h(q[pos,None],b)
                fd=h(a[:,None],med[~pos]).T
                if (src,model,'run_%02d'%i) in v.index:
                    t=v.loc[src,model,'run_%02d'%i]
                    np.testing.assert_allclose(t.mean_minus_median_pp,100*(fm-fd).mean(),atol=1e-10,rtol=0)
                pts.append([q.mean(),h(a[:,None],b).mean(),fe.mean(),fm.mean(),ef.mean(),mf.mean(),fd.mean()])
            pr,ff,fe,fm,ef,mf,fd=np.mean(pts,0)
            np.testing.assert_allclose(pr,cal.loc[direction,model,'participant_D'].mean_pred_prob,atol=1e-12,rtol=0)
            for t,x in zip(['first','control_specimens','control_mean','case_specimens','case_mean'],[ff,fe,fm,ef,mf]):
                np.testing.assert_allclose(100*x,m.loc[direction,model,t],atol=1e-10,rtol=0)
            rows.append(dict(source=src,model=model,participant_mean_probability=pr,first_auc=ff,
                control_visit_auc=fe,control_mean_auc=fm,control_median_auc=fd,case_visit_auc=ef,
                case_mean_auc=mf,control_step_pp=100*(fm-fe),case_step_pp=100*(mf-ef)))
    r=pd.DataFrame(rows)
    for name,frame in [('All',r),*r.groupby('source')]:
        print(name,[spearmanr(frame.participant_mean_probability,frame[c]).statistic for c in ['control_step_pp','case_step_pp']])
    output.parent.mkdir(exist_ok=True,parents=True)
    r.to_csv(output,index=False)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--registry',type=Path,required=True)
    p.add_argument('--output',type=Path,default=Path('results/Supplementary_Table_S19f_probability_diagnostics.csv'))
    args=p.parse_args()
    run(args.registry,args.output)
