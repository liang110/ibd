"""Cross-table checks at full numeric precision and manuscript display precision."""
from pathlib import Path
import re
import numpy as np
import pandas as pd

T=Path(__file__).resolve().parents[1]/'supplementary_tables'

def read(n):
    paths=list(T.glob(('Supplementary_Table_' if n.startswith('S') else 'Main_Table_')+n+'_*.csv'))
    assert len(paths)==1
    return pd.read_csv(paths[0],float_precision='round_trip')

def test_table3_fractions():
    assert len(read('3'))==5
    for row in read('3').itertuples(index=False,name=None):
        v=lambda x:[int(q.strip().replace(',','')) for q in x.split(' (')[0].split('/')]
        a,b=v(row[3]),v(row[4])
        assert [sum(a),sum(b)]==v(row[2])
        ps,pp=a[0]/sum(a),b[0]/sum(b)
        assert abs(row[6]-pp*(1-pp))<=.00005
        f=[float(i) for i in re.findall(r'[+-]?\d+\.\d+',row[7].replace('−','-'))]
        np.testing.assert_allclose(f[:2],[ps,pp],rtol=0,atol=.00005)
        assert abs(f[2]-100*(pp-ps))<=.005

def test_table4_intervals():
    a=read('S4').set_index(['scope','model','object','metric'])
    c=read('S16a').set_index(['scope','model','contrast','metric'])
    vals=read('4')
    assert len(vals)==19
    for row in vals.itertuples(index=False,name=None):
        mo='logistic_l2' if row[0].startswith('L2') else 'shallow_mlp_es_off'
        name=row[1].split(' (')[0].replace('EB','E_B').replace(' − ','_minus_')
        for k,s in zip(['roc_auc','average_precision','ap_std_05','brier','brier_skill_score'],row[2:]):
            ref=(c if 'minus' in name else a).loc['PRISM_to_HMP2',mo,name,k]
            x=[float(v) for v in re.findall(r'[+-]?\d+\.\d+',s.replace('−','-'))]
            assert len(x)==3,(s,x)
            np.testing.assert_allclose(x,ref[['point','ci_low','ci_high']].to_numpy(float),rtol=0,atol=.00005000001)

def test_all_rule_contrasts():
    tables=[]
    for name in ['S4','S12a','S14a','S14e']:
        d=read(name)
        if 'row_type' in d:
            d=d[d.row_type=='object_score'].rename(columns={'contrast_or_object':'object'})
        tables.append(d[['scope','model','object','metric','point']])
    a=pd.concat(tables)
    scores=a.pivot_table(index=['scope','model','object'],columns='metric',values='point')
    assert len(scores)==16*8*6
    src=read('S16a')
    assert len(src)==8064
    def lookup(scope,model,obj,metric):
        x=scores.loc[(scope,model,obj)]
        if metric=='brier_skill_score' and pd.isna(x[metric]):
            pi=x.average_precision-x.ap_minus_prevalence
            return 1-x.brier/(pi*(1-pi))
        return x[metric]
    vals=[]
    for row in src.itertuples():
        v=[lookup(row.scope,row.model,k,row.metric) for k in row.contrast.split('_minus_')]
        vals.append(v[0]-v[1])
    np.testing.assert_allclose(src.point,vals,rtol=0,atol=1e-13)

def test_control_components():
    a=read('S12m')
    a['source']=a.direction.map({'NielsenESP_to_HMP2_full':'Nielsen-ESP',
       'NielsenHB_2014_to_HMP2_full':'Nielsen-full','PRISM_to_HMP2_full':'PRISM'})
    a['link']=a.term.map(dict(control='first_total',control_window='first_window',
        control_averaging='first_averaging',case='case_only',interaction='interaction',joint='joint'))
    q=a.dropna(subset=['link']).merge(read('S12s').query("path=='C'"),
        left_on=['source','model','link'],right_on=['source','model','term'],validate='1:1')
    assert len(q)==108
    for col in ['point_pp','lo_pp','hi_pp','negative','zero','positive']:
        np.testing.assert_allclose(q[col+'_x'],q[col+'_y'],atol=1e-12,rtol=0)
    r=a.pivot(index=['direction','model'],columns='term',values='point_pp')
    z=read('S12o')
    assert len(z)==486
    vals=z.groupby(['direction','model'])[['window_pp','averaging_pp','pp']].sum()
    np.testing.assert_allclose(vals.loc[r.index].to_numpy(),r[['control_window','control_averaging','control']],atol=1e-10,rtol=0)
