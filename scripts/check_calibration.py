"""Check B/D calibration and compare the rank orientation of two SVM procedures."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import rankdata

def log_odds(x):
    return logit(np.clip(x, 1e-6, 1-1e-6))


def check_calibration(p, table):
    fields = ['mean_pred_prob','target_prevalence','ece_10bin','brier_raw','brier_prior_recal','bss_raw','bss_recal']
    sample = p.groupby(['direction','model','sample_id']).agg(
        y=('outcome_ibd','first'),score=('probability','mean'),person=('bootstrap_cluster','first')).reset_index()
    rows=[]
    for (dr,model), group in sample.groupby(['direction','model']):
        people = group.groupby('person').agg(y=('y','first'),score=('score','mean'))
        for unit, g in [('specimen_B',group),('participant_D',people)]:
            x, y = g.score.to_numpy(),g.y.to_numpy()
            pi=y.mean()
            bins=np.linspace(0,1,11)
            ece=0
            for lo,hi in zip(bins,bins[1:]):
                mask=(x>=lo)&((x<hi)|((x==1)&(hi==1)))
                if mask.any():
                    ece+=mask.mean()*abs(x[mask].mean()-y[mask].mean())
            shifted=expit(log_odds(x)+log_odds(pi)-log_odds(x.mean()))
            a, b = np.mean((x-y)**2),np.mean((shifted-y)**2)
            rows.append((dr,model,unit,x.mean(),pi,ece,a,b,1-a/(pi*(1-pi)),1-b/(pi*(1-pi))))
    keys=['direction','model','unit']
    results=pd.DataFrame(rows,columns=keys+fields).set_index(keys).sort_index()
    expected=pd.read_csv(table).set_index(keys).sort_index()
    expected['bss_recal']=1-expected.brier_prior_recal/expected.const_brier_baseline
    if not results.index.equals(expected.index) or len(results)!=208:
        raise ValueError('Incomplete set of calibration panels')
    np.testing.assert_allclose(results[fields],expected[fields],rtol=0,atol=1e-12)
    print('Calibration verified for',len(results),'panels')


def calc(scores,y):
    n=y.sum()
    return (rankdata(scores)[y].sum()-n*(n+1)/2)/(n*(y.size-n))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--registry', required=True, type=Path)
    ap.add_argument('--platt', required=True, type=Path)
    ap.add_argument('--tables', type=Path, default=Path('supplementary_tables'))
    ap.add_argument('--output',type=Path,default=Path('results/diagnostics'))
    args=ap.parse_args()
    p=pd.read_csv(args.registry,float_precision='round_trip')
    check_calibration(p,next(args.tables.glob('Supplementary_Table_S19a_*.csv')))
    z=pd.read_csv(args.platt,float_precision='round_trip')
    a=z[z.branch=='grouped_platt_svm']
    raw=p[p.model=='linear_svm']
    paired=a.merge(raw,on=['direction','model','split','sample_id'],validate='one_to_one',suffixes=('_group','_base'))
    if len(paired)!=len(a) or (paired.outcome_ibd_group!=paired.outcome_ibd_base).any():
        raise ValueError('Specimen or outcome mismatch')
    rows=[]
    for (direction,seed),df in paired.groupby(['direction','split']):
        y=df.outcome_ibd_group.values.astype(bool)
        x=df.probability_base.values
        q=df.probability_group.values
        rows.append([direction,seed,len(x),calc(x,y),calc(q,y),np.corrcoef(rankdata(x),rankdata(q))[0,1]])
    df=pd.DataFrame(rows,columns=['direction','run','specimens','benchmark_auroc','grouped_auroc','spearman'])
    args.output.mkdir(exist_ok=True,parents=True)
    df.to_csv(args.output/'Supplementary_Table_S21d_svm_rank_orientation.csv',index=False,float_format='%.14g')
    print(df.groupby('direction')[['benchmark_auroc','grouped_auroc']].mean())
if __name__=='__main__':
    main()

