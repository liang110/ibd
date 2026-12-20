from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from paired_score_tables import build
from reproduce_figure4 import check, ARCHIVE
from r4_reference import target

T=ROOT/'supplementary_tables'

def test_joint_table():
    scores=pd.read_csv(ARCHIVE,float_precision='round_trip')
    a,b=build(scores,T)
    for x,c in [(a,'S10d'),(b,'S10e')]:
        df=pd.read_csv(next(T.glob('*_'+c+'_*')),float_precision='round_trip')
        pd.testing.assert_frame_equal(x,df,rtol=1e-12,atol=1e-12)
    assert len(b)==57
    assert b.panel.nunique()==4

def test_shuffled_panel_fails():
    data=pd.read_csv(ARCHIVE,float_precision='round_trip')
    columns=data.filter(regex='^full_MLP_').columns
    data.loc[1:,columns]=np.random.default_rng(911).permutation(data.loc[1:,columns].values)
    with pytest.raises(AssertionError):
        check(data,T)

def test_r4_reference():
    dist=pd.read_csv(next(T.glob('*_S15g_*')))
    a=target(np.repeat(dist.specimens,dist.cases))
    table=pd.read_csv(next(T.glob('*_S15h_*')))
    np.testing.assert_allclose(table.reference,np.tile(a,3),rtol=0,atol=1e-14)
    for n in ['percentile','bca']:
        np.testing.assert_allclose(table[n+'_coverage'],table[n+'_hits']/table.cohorts)
