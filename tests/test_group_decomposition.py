"""Direct checks of the class-specific empirical AUROC decomposition."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.stats import rankdata

HERE=Path(__file__).resolve().parents[1]/'examples'/'cross_window_demo'
sys.path.insert(0,str(HERE))
import run_group_decomposition as group


def test_averaging_control_scores_can_reverse_a_gain():
    counts = np.array([1,1,3,2])
    y = np.array([1,1,0,0])
    scores = np.array([[.5,.6,.55,.45,.90,.50,.50]])
    m = group.as_metrics(group.kernels(scores,counts,y))
    first = np.array([[0.,.5],[1.,1.]])
    means = np.array([[0.,.5],[0.,1.]])
    window = np.array([[1/3,.5],[2/3,1.]])
    np.testing.assert_allclose(m["control"],means-first)
    np.testing.assert_allclose(m["control_window"],window-first)
    np.testing.assert_allclose(m["control_averaging"],means-window)
    np.testing.assert_allclose(m["case"],0)
    np.testing.assert_allclose(m["joint"],means-first)


def test_all_single_visit():
    vals=np.array([[.1,.2,.2,.4],[.9,.6,.7,.6]])
    mat=group.as_metrics(group.kernels(vals,np.ones(4,dtype=int),np.array([1,0,1,0])))
    for term in ['control','control_window','control_averaging','case','case_window','case_averaging','interaction','joint']:
        np.testing.assert_allclose(mat[term],0)


def test_against_expanded_mann_whitney_draws():
    df=pd.read_csv(HERE/'predictions_nielsen_esp_to_hmp2_full_l2.csv.gz',float_precision='round_trip')
    o=pd.read_csv(HERE/'order_hmp2_full.csv')
    df=df[df.split==1].merge(o,on='sample_id',validate='one_to_one').sort_values(['bootstrap_cluster','retained_order'])
    people=df.groupby('bootstrap_cluster')
    means=people.probability.mean().values
    first=people.probability.first().values
    label=people.outcome_ibd.first().values
    n=people.size().values
    ctrl=np.where(label==1,first,means)
    mats=group.as_metrics(group.kernels(df.probability.values[None,:],n,label))
    w=pd.read_csv(HERE/'weights_hmp2_full_2000.csv.gz').pivot(index='replicate',columns='bootstrap_cluster',values='weight').values
    for weights in np.vstack([np.ones(len(n),dtype=int),w[:40]]):
        y=np.repeat(label,weights).astype(bool)
        def auc(x):
            a=rankdata(np.repeat(x,weights))
            return (a[y].sum()-y.sum()*(y.sum()+1)/2)/(y.sum()*(~y).sum())
        pos,neg=weights[label==1],weights[label==0]
        calc=pos@mats['control']@neg/(pos.sum()*neg.sum())
        np.testing.assert_allclose(calc,auc(ctrl)-auc(first),atol=1e-14,rtol=0)
    assert int((mats['control']==1).sum())==204
    assert int((mats['control']==-1).sum())==46
    assert np.isin(mats['control'],[-1,0,1]).all()


def test_native_roster_detects_whole_specimen_omission():
    import json
    import pytest
    decl=json.loads((HERE/'declaration_all.json').read_text())
    df=pd.read_csv(HERE/'predictions_nielsen_esp_to_hmp2_full_l2.csv.gz')
    weights=pd.read_csv(HERE/'weights_hmp2_full_2000.csv.gz')
    order=pd.read_csv(HERE/'order_hmp2_full.csv')
    missing=df.loc[df.sample_id!=df.sample_id.iloc[-1]]
    with pytest.raises(ValueError,match='(?i)specimen|order|sample|eligib|roster'):
        group.validate_inputs(decl,missing,weights,order=order)

