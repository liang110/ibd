"""Verify aggregate draw pairing, interval checks and empirical draw weights."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import reproduce_figure4 as figure
from paired_empirical_coverage import evaluate


def test_figure4():
    frame=pd.read_csv(figure.ARCHIVE,float_precision='round_trip')
    estimates=figure.check(frame,ROOT/'supplementary_tables')
    assert estimates.shape==(57,5)
    disturbed=frame.copy()
    cols=frame.columns[frame.columns.str.startswith('full_MLP_')]
    disturbed.loc[1:,cols]=frame.loc[1:,cols].values[::-1]
    with pytest.raises(AssertionError):
        figure.check(disturbed,ROOT/'supplementary_tables')


def test_weights_apply_to_both_axes():
    k=np.array([[[0.,1.],[.5,0.],[1.,0.]],[[1.,0.],[1.,0.],[0.,1.]]])
    pos=np.array([[1,0,2],[0,2,1]]);neg=np.array([[2,1],[1,1]])
    direct=[np.repeat(np.repeat(k,u,axis=1),v,axis=2).mean((1,2)) for u,v in zip(pos,neg)]
    np.testing.assert_allclose(evaluate(k,pos,neg),direct)


def test_reference_points_match_paired_paths():
    def read(tag):
        f,=(ROOT/'supplementary_tables').glob('Supplementary_Table_'+tag+'_*.csv')
        return pd.read_csv(f)
    obs=read('S12s')
    ref=read('S15f').merge(obs,on=['source','path','model','term'],validate='one_to_one')
    assert len(ref)==18
    np.testing.assert_allclose(ref.reference_pp,ref.point_pp,atol=1e-10,rtol=0)

