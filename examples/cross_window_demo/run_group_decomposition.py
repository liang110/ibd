"""Paired case/control and assessment-window AUROC analyses, in percentage points.

python examples/cross_window_demo/run_group_decomposition.py
For the 18-model/source panel add --registry PATH_TO_638000_ROW_CSV_GZ.
The bundled panel is one real L2 example. No individual predictions are exported.
"""
from __future__ import annotations
import argparse
from fractions import Fraction
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from estiscore import sha256_file, summarize_interval, validate_inputs

MODELS = ["logistic_l2", "elastic_net", "linear_svm", "random_forest", "xgboost", "shallow_mlp_es_off"]
SOURCES = ["NielsenESP_to_HMP2_full", "PRISM_to_HMP2_full", "NielsenHB_2014_to_HMP2_full"]
FILES = ["S12m_group_decomposition", "S12n_paired_windows", "S12o_control_contributions",
         "S12j_HMP2_case_vs_control_followup_2000", "S12k_HMP2_constant118_paired_calendar_2000"]


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def mean_score(v):
    return float(sum(Fraction.from_float(float(x)) for x in v) / len(v))


def concordance(a, b):
    d = a[:, None] - b[None, :]
    return (d > 0).astype(float) + 0.5 * (d == 0)


def kernels(x, n, y):
    """Mean across runs of case-by-control pair kernels; within-person order is chronological."""
    starts = np.r_[0, np.cumsum(n)[:-1]]
    c, t = y == 1, y == 0
    ic, it = np.flatnonzero(c), np.flatnonzero(t)
    runs = []
    for v in x:
        f = v[starts]
        m = np.array([mean_score(v[i:i+k]) for i, k in zip(starts, n)])
        ff = concordance(f[c], f[t])
        fm = concordance(f[c], m[t])
        mf = concordance(m[c], f[t])
        mm = concordance(m[c], m[t])
        # Compare all eligible specimens, then average ranks separately in each class.
        ee = np.add.reduceat(np.add.reduceat(concordance(v[np.repeat(c, n)], v[np.repeat(t, n)]),
                        np.r_[0, np.cumsum(n[c])[:-1]], axis=0),
                        np.r_[0, np.cumsum(n[t])[:-1]], axis=1) / n[c,None] / n[t]
        fe = np.add.reduceat(concordance(f[c],v), starts, axis=1)[:,it] / n[t]
        ef = np.add.reduceat(concordance(v,f[t]), starts, axis=0)[ic,:] / n[c,None]
        runs.append([ff, fm, mf, mm, ee, fe, ef])
    return np.mean(runs, axis=0)


def as_metrics(k):
    ff, fm, mf, mm, ee, fe, ef = k
    return dict(first=ff, control_mean=fm, case_mean=mf, both_mean=mm, both_specimens=ee,
                control_specimens=fe, case_specimens=ef, joint=mm-ff, window=ee-ff, averaging=mm-ee,
                control=fm-ff, control_window=fe-ff, control_averaging=fm-fe, case=mf-ff,
                case_window=ef-ff, case_averaging=mf-ef, control_minus_case=fm-mf,
                interaction=mm-mf-fm+ff, twice_control_minus_joint=2*fm-ff-mm)


def evaluate_pairs(metrics, pos, neg, bca=True):
    p, q = pos.shape[1], neg.shape[1]
    tot = pos.sum(1)*neg.sum(1)
    ok = tot > 0
    a = np.vstack([np.ones(p),pos[ok]])
    b = np.vstack([np.ones(q),neg[ok]])
    den = a.sum(1)*b.sum(1)
    out, values = [], {}
    for term, mat in metrics.items():
        v = ((a @ mat)*b).sum(1) / den
        values[term] = v
        point, _, lo, hi, _ = summarize_interval(v,'percentile_95')
        row = dict(term=term, point_pp=point*100, lo_pp=lo*100, hi_pp=hi*100, valid=int(ok.sum()),
                   negative=int((v[1:] < -1e-12).sum()), zero=int((np.abs(v[1:])<=1e-12).sum()),
                   positive=int((v[1:] > 1e-12).sum()))
        if bca:
            jk = np.r_[(mat.sum()-mat.sum(1))/((p-1)*q), (mat.sum()-mat.sum(0))/(p*(q-1))]
            _, _, bl, bh, _ = summarize_interval(v,'bca_95',jk)
            row.update(bca_lo_pp=bl*100,bca_hi_pp=bh*100)
        out.append(row)
    for total, parts in [('joint',['window','averaging']),('joint',['control','case','interaction']),
                         ('control',['control_window','control_averaging']),('case',['case_window','case_averaging'])]:
        if all(t in metrics for t in [total]+parts):
            np.testing.assert_allclose(values[total],sum(values[j] for j in parts),atol=2e-14,rtol=0)
    return out


def panel(frame, order, w):
    frame = frame.copy()
    g = frame.groupby('bootstrap_cluster').outcome_ibd
    require(g.nunique().eq(1).all(), 'Conflicting outcomes')
    people = order.participant_id.drop_duplicates().to_numpy()
    y = g.first().loc[people].to_numpy()
    x = frame.pivot(index='split',columns='sample_id',values='probability').loc[:,order.sample_id].to_numpy()
    n = order.groupby('participant_id', sort=False).size().to_numpy()
    require((y.sum(),len(y),x.shape) == (103,130,(10,1584)), 'Unexpected HMP2 roster')
    a,b = w[:,y==1],w[:,y==0]
    full = kernels(x,n,y)
    metrics = as_metrics(full)
    firstrows = evaluate_pairs(metrics,a,b)
    windows = []
    def add(name, d, aa=a, bb=b):
        windows.extend(dict(comparison=name, cases=aa.shape[1], controls=bb.shape[1], **v)
                       for v in evaluate_pairs(d,aa,bb,False))
    repeat = n[y==1] > 1
    two = order.retained_order.to_numpy() <= 2
    twoK = kernels(x[:,two],np.minimum(n,2),y)
    def subset(k):
        return {t:v[repeat] for t,v in as_metrics(k).items() if t in ['control','case','joint','control_minus_case','interaction','control_window','control_averaging']}
    for name,k in [('two_vs_first',twoK),('all_vs_first',full),('all_vs_two',full-twoK)]:
        add(name,subset(k),a[:,repeat])
    add('single_case_subset',{'control':metrics['control'][~repeat]},a[:,~repeat])
    # Common population with a specimen by day 14; baseline is the personal mean through day 14.
    days=order.days_since_enrollment.to_numpy()
    early=days[np.r_[0,np.cumsum(n)[:-1]]]<=14
    mask=np.repeat(early,n)
    def by_day(day):
        eligible=mask & (days<=day)
        sizes=np.add.reduceat(eligible.astype(int),np.r_[0,np.cumsum(n)[:-1]])[early]
        return np.array([[mean_score(z) for z in np.split(row,np.cumsum(sizes)[:-1])] for row in x[:,eligible]])
    x14,x90=by_day(14),by_day(90)
    case=y[early]==1
    def calc(u,v):
        return np.mean([concordance(g[case],h[~case]) for g,h in zip(u,v)],axis=0)
    base=calc(x14,x14)
    add('day90_vs_day14', {'joint':calc(x90,x90)-base,'control':calc(x14,x90)-base,
                            'case':calc(x90,x14)-base},a[:,early[y==1]],b[:,early[y==0]])
    # Paired sensitivity runs use the same random draws across model/source combinations.
    rng=np.random.default_rng(20261220)
    sens={k:metrics[k] for k in ['control','case','joint','interaction','control_minus_case','control_window','control_averaging']}
    u=rng.multinomial(130,np.ones(130)/130,20000)
    add('cohort_20000',sens,u[:,y==1],u[:,y==0])
    add('stratified_20000',sens,rng.multinomial(103,np.ones(103)/103,20000),rng.multinomial(27,np.ones(27)/27,20000))
    # Sorted contributions have no identifiers. The net change allows half credit at ties.
    d=metrics['control']
    contrib=pd.DataFrame(dict(net_pairs=d.sum(0),pp=d.mean(0)*100/d.shape[1],
           positive_mass=np.maximum(d,0).sum(0),negative_mass=-np.minimum(d,0).sum(0),
           window_pp=metrics['control_window'].mean(0)*100/d.shape[1],
           averaging_pp=metrics['control_averaging'].mean(0)*100/d.shape[1]))
    contrib=contrib.sort_values('net_pairs',kind='stable').reset_index(drop=True)
    contrib.insert(0,'rank',np.arange(1,1+d.shape[1]))
    np.testing.assert_allclose(contrib.pp.sum(),100*d.mean(),atol=1e-12)
    source = frame.direction.iloc[0]
    label = ['Nielsen-ESP','PRISM','Nielsen-full'][SOURCES.index(source)]+' -> HMP2-full'
    j = dict(analysis_block='case_vs_control_followup_attribution', label=label)
    def record(prefix, term, comparison=None):
        records = firstrows if comparison is None else [v for v in windows if v['comparison']==comparison]
        z=next(v for v in records if v['term']==term)
        swap = '_swap' if prefix in ['ctrl_only','case_only'] else '_ctrl_driven' if prefix=='single19' else ''
        j[prefix+swap+('_pp' if prefix=='eq2_ctrl_minus_case' else '_delta_pp')]=z['point_pp']
        for tail in ['lo','hi']:
            j[prefix+('_' if prefix=='eq2_ctrl_minus_case' else '_ci_')+tail+'_pp']=z[tail+'_pp']
        if prefix=='interaction':
            return
        j[prefix+'_excl_0']=z['lo_pp']>1e-10 or z['hi_pp']< -1e-10
        if comparison is None:
            for tail in ['lo','hi']:
                j[prefix+'_bca_'+tail+'_pp']=z['bca_'+tail+'_pp']
            j[prefix+'_bca_excl_0']=z['bca_lo_pp']>1e-10 or z['bca_hi_pp']< -1e-10
    record('full130','joint')
    record('multi84','joint','all_vs_first')
    record('single19','control','single_case_subset')
    for key,term in [('ctrl_only','control'),('case_only','case'),('ctrl_minus_case','control_minus_case'),
                     ('two_ctrl_minus_joint','twice_control_minus_joint'),('interaction','interaction')]:
        record(key,term)
    for key,term in [('ctrl_only','control'),('joint','joint')]:
        mat=metrics[term]
        obs=100*mat.mean()
        omit=100*(mat.sum()-mat.sum(0))/(mat.size-len(mat))
        prefix='loco27_'+key
        j[prefix+'_min_pp'],j[prefix+'_max_pp']=omit.min(),omit.max()
        if term=='control':
            j[prefix+'_max_abs_shift_pp']=np.abs(omit-obs).max()
        j[prefix+'_sign_flips']=int((omit*obs<0).sum())
    j['weighted_case_identity_abs_err']=abs(j['full130_delta_pp']-
        (84*j['multi84_delta_pp']+19*j['single19_ctrl_driven_delta_pp'])/103)/100
    for key,term in [('joint','joint'),('ctrl','control'),('case','case'),('ctrl_minus_case','control_minus_case')]:
        record('eq2_'+key,term,'two_vs_first')
    cal = {'first':full[0][early[y==1]][:,early[y==0]], '14d':base, '28d':calc(by_day(28),by_day(28)),
           '90d':calc(x90,x90),'all':full[3][early[y==1]][:,early[y==0]]}
    k = dict(label=label,n_participants=int(early.sum()))
    k.update({'C_'+name:mat.mean() for name,mat in cal.items()})
    for left,right in [('28d','14d'),('90d','14d'),('90d','first'),('all','14d')]:
        z=evaluate_pairs({'change':cal[left]-cal[right]},a[:,early[y==1]],b[:,early[y==0]],False)[0]
        k['delta_'+left+'_minus_'+right+'_pp']=z['point_pp']
        for tail in ['lo','hi']:
            k['ci_'+left+'_'+right+'_'+tail+'_pp']=z[tail+'_pp']
        k['excl_0_'+left+'_'+right]=z['lo_pp']>1e-10 or z['hi_pp']< -1e-10
    return pd.DataFrame(firstrows),pd.DataFrame(windows),contrib,pd.DataFrame([j]),pd.DataFrame([k])


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--registry',type=Path,help='Complete 638000-row prediction archive (.csv.gz)')
    ap.add_argument('--output',type=Path,default=Path('results/group'))
    args=ap.parse_args()
    for f,h in json.loads((HERE/'demo_checksums.json').read_text())['files'].items():
        require(sha256_file(HERE/f)==h,'Input digest mismatch: '+f)
    order=pd.read_csv(HERE/'order_hmp2_full.csv').sort_values(['participant_id','retained_order'])
    weights=pd.read_csv(HERE/'weights_hmp2_full_2000.csv.gz')
    w=weights.pivot(index='replicate',columns='bootstrap_cluster',values='weight').loc[:,order.participant_id.unique()].to_numpy(dtype=float)
    preds=pd.read_csv(args.registry or HERE/'predictions_nielsen_esp_to_hmp2_full_l2.csv.gz',float_precision='round_trip')
    if args.registry:
        require(len(preds)==638000,'Unexpected registry size')
    results=[[] for _ in FILES]
    for source in (SOURCES if args.registry else SOURCES[:1]):
        for model in (MODELS if args.registry else MODELS[:1]):
            sub=preds.loc[(preds.direction==source)&(preds.model==model)].copy()
            for window in ['all','earliest']:
                decl=json.loads((HERE/f'declaration_{window}.json').read_text())
                decl.update(direction=source,model=model)
                result=validate_inputs(decl,sub,weights.assign(direction=source),order=order)
                require(result['status']=='PASS','Invalid input panel')
            for store,df in zip(results,panel(sub,order,w)):
                df.insert(0,'model',model)
                df.insert(0,'direction',source)
                store.append(df)
    args.output.mkdir(parents=True,exist_ok=True)
    for name,items in zip(FILES,results):
        all_rows=pd.concat(items,ignore_index=True)
        if name.startswith('S12j'):
            cols=all_rows.columns.tolist()
            all_rows=all_rows[['analysis_block','direction','label','model']+cols[4:]]
        elif name.startswith('S12k'):
            all_rows=all_rows[['direction','label','model']+all_rows.columns.tolist()[3:]]
        path=args.output/f'Supplementary_Table_{name}.csv'
        all_rows.to_csv(path,index=False,float_format='%.14g')
        print(path,len(all_rows))
    observed=results[0][0]
    print(observed[['term','point_pp','lo_pp','hi_pp']].to_string(index=False))
    expected=HERE/'expected_group_decomposition.csv'
    require(expected.is_file(), 'Missing expected_group_decomposition.csv')
    ref=pd.read_csv(expected)
    require(ref.term.to_list()==observed.term.to_list(),'Unexpected contrast order')
    np.testing.assert_allclose(observed.iloc[:,3:].values.astype(float),ref.iloc[:,3:].values.astype(float),rtol=0,atol=1e-10)
    print('PASS: group contrasts and intervals')


if __name__=='__main__':
    main()
