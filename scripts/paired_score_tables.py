"""Generate the aggregate paired score table S10d and its 57 checks S10e."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from reproduce_figure4 import ARCHIVE, PANELS, check, compute

def build(scores, tables):
    x = scores.copy()
    limits=check(x,tables)
    formulas={
        'case':'case_mean - first', 'control':'control_mean - first',
        'joint':'both_mean - first', 'window':'both_specimens - first',
        'averaging':'both_mean - both_specimens',
        'interaction':'both_mean - case_mean - control_mean + first'}
    for group in ['case','control']:
        formulas[group+'_window']=group+'_specimens - first'
        formulas[group+'_averaging']=group+'_mean - '+group+'_specimens'
    labels={'control':'first_total','control_window':'first_window',
            'control_averaging':'first_averaging','case':'case_only'}
    definitions=[]
    for r in limits.itertuples():
        pair=r.panel=='full_L2_minus_MLP'
        definitions.append(dict(panel=r.panel,field=r.term,formula_within_panel=formulas.get(r.term,r.term),
            operation='full_L2 minus full_MLP' if pair else 'single panel',
            units='pp' if r.term in formulas else 'AUROC x 100',
            source_table='S12s' if pair else 'S12m',
            source_term=labels.get(r.term,r.term) if pair else r.term,
            estimate=r.estimate_x100,lower=r.low_x100,upper=r.high_x100))
    x.insert(0,'joint_row',np.arange(len(x)))
    return x,pd.DataFrame(definitions)

def main(args):
    f=pd.read_csv(ARCHIVE,float_precision='round_trip')
    if args.registry:
        a=compute(args.registry)
        np.testing.assert_allclose(f.values,a.values,rtol=0,atol=1e-13)
        f=a
    a,b=build(f,args.tables)
    args.output.mkdir(exist_ok=True,parents=True)
    for name,data in [('S10d_joint_AUROC_draws',a),('S10e_paired_score_map',b)]:
        data.to_csv(args.output/('Supplementary_Table_'+name+'.csv'),index=False,lineterminator='\n')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--registry',type=Path)
    p.add_argument('--tables',type=Path,default=Path('supplementary_tables'))
    p.add_argument('--output',type=Path,default=Path('results/paired_scores'))
    main(p.parse_args())
