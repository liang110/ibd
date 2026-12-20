"""Verify Figure 4e and its paired comparison from joint bootstrap summaries.

With --registry, recompute the summaries directly from the long-format
prediction archive. Without it, only the aggregated draw scores are needed.
No specimen, participant, site or multiplicity column is written.
"""
from pathlib import Path
import argparse
import json
import sys
import numpy as np
import pandas as pd

DEMO=Path(__file__).resolve().parents[1]/'examples'/'cross_window_demo'
sys.path.insert(0,str(DEMO))
from run_group_decomposition import SOURCES, MODELS, kernels, require, sha256_file
from run_paired_paths import REGISTRY_SHA256
SCORES=['first','control_mean','case_mean','both_mean','both_specimens',
        'control_specimens','case_specimens']
PANELS=[('ESP_L2',SOURCES[0],MODELS[0]),('full_L2',SOURCES[2],MODELS[0]),
        ('full_MLP',SOURCES[2],MODELS[-1])]
ARCHIVE=DEMO/'figure4_scores.csv.gz'


def compute(registry):
    require(sha256_file(registry)==REGISTRY_SHA256,'Check registry digest against S10a')
    digests = json.loads((DEMO / 'demo_checksums.json').read_text(encoding='utf-8'))['files']
    for name in ('order_hmp2_full.csv', 'weights_hmp2_full_2000.csv.gz'):
        require(sha256_file(DEMO / name) == digests[name], 'Input digest mismatch: ' + name)
    order=pd.read_csv(DEMO/'order_hmp2_full.csv').sort_values(['participant_id','retained_order'])
    w=pd.read_csv(DEMO/'weights_hmp2_full_2000.csv.gz')
    n=order.groupby('participant_id',sort=False).size()
    weights=w.pivot(index='replicate',columns='bootstrap_cluster',values='weight').loc[:,n.index]
    require(weights.shape==(2000,130) and weights.sum(axis=1).eq(130).all(),'Unexpected weight grid')
    weights=np.vstack((np.ones(len(n)),weights.values))
    pred=pd.read_csv(registry,float_precision='round_trip')
    result={}
    for panel,src,model in PANELS:
        subset=pred.query('direction==@src and model==@model')
        y=subset.groupby('bootstrap_cluster').outcome_ibd.first().loc[n.index].to_numpy()
        x=subset.pivot(index='split',columns='sample_id',values='probability').loc[:,order.sample_id]
        require(x.shape==(10,1584) and np.isfinite(x.values).all(),'Incomplete score matrix')
        pos,neg=weights[:,y==1],weights[:,y==0]
        den=pos.sum(1)*neg.sum(1)
        require(np.all(den>0),'A draw lacks a class')
        for name,k in zip(SCORES,kernels(x.values,n.values,y)):
            result[panel+'_'+name]=np.sum((pos@k)*neg,axis=1)/den
    # Joint sorting preserves the pairing and decouples row numbers from draw IDs.
    observations=pd.DataFrame(result)
    return pd.concat([observations.iloc[:1],observations.iloc[1:].sort_values(list(observations))],
                     ignore_index=True)


def metrics(frame,panel):
    def get(key):
        return frame[panel+'_'+key].to_numpy()
    first=get('first')
    d={key:get(key) for key in SCORES}
    d.update(control=d['control_mean']-first,case=d['case_mean']-first,joint=d['both_mean']-first,
             window=d['both_specimens']-first,averaging=d['both_mean']-d['both_specimens'])
    for group in ['case','control']:
        d[group+'_window']=d[group+'_specimens']-first
        d[group+'_averaging']=d[group+'_mean']-d[group+'_specimens']
    d['interaction']=d['both_mean']-d['case_mean']-d['control_mean']+first
    for group in ['case','control']:
        np.testing.assert_allclose(d[group], d[group+'_window']+d[group+'_averaging'],rtol=0,atol=1e-14)
    np.testing.assert_allclose(d['joint'],d['control']+d['case']+d['interaction'],rtol=0,atol=1e-14)
    return d


def check(frame,tables):
    require(frame.shape==(2001,21) and np.isfinite(frame.to_numpy()).all(),'Incomplete draws')
    m=pd.read_csv(next(tables.glob('Supplementary_Table_S12m_*.csv'))).set_index(['direction','model','term'])
    s=pd.read_csv(next(tables.glob('Supplementary_Table_S12s_*.csv'))).set_index(['source','model','path','term'])
    rows=[]
    def compare(panel,term,v,ref):
        val=100*np.r_[v[0],np.quantile(v[1:],[.025,.975])]
        np.testing.assert_allclose(val,ref[['point_pp','lo_pp','hi_pp']].to_numpy(float),rtol=0,atol=1e-10)
        rows.append([panel,term,*val])
    scores={}
    for panel,src,model in PANELS:
        scores[panel]=metrics(frame,panel)
        for term,v in scores[panel].items():
            compare(panel,term,v,m.loc[src,model,term])
    for term,label in [('control','first_total'),('control_window','first_window'),
                       ('control_averaging','first_averaging'),('joint','joint'),
                       ('interaction','interaction'),('case','case_only')]:
        v=scores['full_L2'][term]-scores['full_MLP'][term]
        compare('full_L2_minus_MLP',term,v,s.loc['Nielsen-full','L2_minus_MLP','C',label])
    return pd.DataFrame(rows,columns=['panel','term','estimate_x100','low_x100','high_x100'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--registry',type=Path)
    p.add_argument('--tables',type=Path,default=Path('supplementary_tables'))
    p.add_argument('--output',type=Path,default=Path('results/figure4'))
    args=p.parse_args()
    data=compute(args.registry) if args.registry else pd.read_csv(ARCHIVE,float_precision='round_trip')
    out=check(data,args.tables)
    args.output.mkdir(parents=True,exist_ok=True)
    if args.registry:
        data.to_csv(args.output/ARCHIVE.name,index=False,float_format='%.17g',compression={'method':'gzip','mtime':0})
    out.to_csv(args.output/'figure4_contrasts.csv',index=False,float_format='%.14g')
    print(out[out.term.isin(['joint','control','control_window','control_averaging'])].to_string(index=False))
    print('Verified',len(out),'estimates with paired bounds.')
