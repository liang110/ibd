"""Summarize HMP2 training choices and the empirical class-specific visit pools."""
import argparse
from pathlib import Path
from hashlib import sha256
import pandas as pd
import numpy as np
import json

def run(ssot, results, out, crosswalk=None):
    out.mkdir(exist_ok=True,parents=True)
    reg=ssot/'master_prediction_registry.csv.gz'
    tune,=results.glob('*combined_tuning.csv')
    pred,=results.glob('*combined_predictions.csv')
    w=ssot/'master_shared_weights_2000.csv.gz'
    o=ssot/'master_specimen_order.csv'
    meta=pd.read_csv(tune)
    raw=pd.read_csv(pred,float_precision='round_trip')
    panel=pd.read_csv(reg,float_precision='round_trip')
    info=[]
    for f,counts,key in [(reg,len(panel),'direction, model, split, sample_id'),
                        (w,len(pd.read_csv(w)),'direction, replicate, bootstrap_cluster'),
                        (o,len(pd.read_csv(o)),'target, sample_id'),
                        (tune,len(meta),'direction, model, split'),
                        (pred,len(raw),'direction, model, split, sample_id')]:
        info.append(dict(file={tune:'combined_tuning.csv',pred:'combined_predictions.csv'}.get(f,f.name),records=counts,primary_key=key,sha256=sha256(f.read_bytes()).hexdigest()))
    demo_files=Path(__file__).resolve().parents[1]/'examples'/'cross_window_demo'
    for name, key in [('figure4_scores.csv.gz','observation followed by 2000 jointly ordered draws'),
                      ('order_hmp2_full.csv','target, sample_id'),
                      ('weights_hmp2_full_2000.csv.gz','direction, replicate, bootstrap_cluster'),
                      ('predictions_nielsen_esp_to_hmp2_full_l2.csv.gz','direction, model, split, sample_id')]:
        f=demo_files/name
        info.append(dict(file=name,records=len(pd.read_csv(f)),primary_key=key,
                         sha256=sha256(f.read_bytes()).hexdigest()))
    name = 'all_cohorts_subtype_crosswalk.csv'
    if crosswalk is None and (ssot / name).is_file():
        crosswalk = ssot / name
    if crosswalk is not None:
        x = pd.read_csv(crosswalk, dtype=str, keep_default_na=False)
        if not x.sample_id.is_unique or set(x.sample_id) != set(panel.sample_id):
            raise ValueError('The S17 crosswalk must cover each registry specimen exactly once')
        info.append(dict(file=name, records=len(x), primary_key='sample_id',
                         sha256=sha256(crosswalk.read_bytes()).hexdigest()))
    else:
        print('S17 crosswalk omitted from the manifest. Supply --crosswalk to include it.')
    pd.DataFrame(info).to_csv(out/'Supplementary_Table_S10a_input_manifest.csv',index=False)
    methods=['logistic_l2','elastic_net','linear_svm','random_forest','xgboost','shallow_mlp']
    settings=[]
    names=['NielsenESP_to_HMP2_full','PRISM_to_HMP2_full','NielsenHB_2014_to_HMP2_full']
    def subset(d):
        return d[d.direction.isin(names)&d.model.isin(methods)].copy()
    m=subset(meta)
    p=subset(raw)
    p['model']=p.model.replace({'shallow_mlp':'shallow_mlp_es_off'})
    index=['direction','model','split','sample_id']
    comp=panel.set_index(index).loc[p.set_index(index).index]
    assert p.shape[0]==len(comp)==285120
    assert not p.duplicated(index).any()
    np.testing.assert_allclose(p.probability,comp.probability,rtol=0,atol=1e-14)
    np.testing.assert_array_equal(p.outcome_ibd,comp.outcome_ibd)
    assert len(m)==180 and not m.duplicated(index[:3]).any()
    for row in m.itertuples():
        params=json.loads(row.parameters_json)
        if row.model=='shallow_mlp':
            assert not params['early_stopping']
        pick={k:v for k,v in params.items() if k in ('C','alpha','l1_ratio','hidden_layer_sizes','max_depth','min_samples_leaf','learning_rate')}
        settings.append(dict(direction=row.direction,split=row.split,model=row.model if row.model!='shallow_mlp' else 'shallow_mlp_es_off',
          selected_parameters=json.dumps(pick,sort_keys=True),class_weight=params.get('class_weight') or 'none',
          inner_specimen_auc_mean=row.inner_auc_mean,inner_specimen_auc_sd=row.inner_auc_std))
    pd.DataFrame(settings).to_csv(out/'Supplementary_Table_S1a_HMP2_full_training_choices.csv',index=False)
    demo=p[(p.direction==names[0])&(p.model==methods[0])&(p.split==1)]
    people=demo.groupby('bootstrap_cluster',sort=False).agg(y=('outcome_ibd','first'),n=('sample_id','nunique'))
    assert len(people)==130 and people.y.sum()==103 and people.n.sum()==1584
    pool=pd.DataFrame([dict(specimens=n,cases=sum((people.y==1)&(people.n==n)),controls=sum((people.y==0)&(people.n==n))) for n in range(1,25)])
    assert pool.specimens@pool.cases==1172 and pool.specimens@pool.controls==412
    pool.to_csv(out/'Supplementary_Table_S15g_visit_distribution.csv',index=False)
    print('Matched 180 training records and 285120 predictions. Visit counts',pool[['cases','controls']].sum().to_dict())
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ssot',type=Path,required=True)
    parser.add_argument('--results',type=Path,required=True)
    parser.add_argument('--crosswalk',type=Path,help='S17 specimen subtype CSV, by default in --ssot')
    parser.add_argument('--output',type=Path,default=Path('results/inputs'))
    args=parser.parse_args()
    run(args.ssot,args.results,args.output,args.crosswalk)
