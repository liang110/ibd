"""Independent numerical tests for the W4 group-contrast simulation."""
import math
from pathlib import Path
from statistics import NormalDist
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import simulate_group_coverage as sim
import numpy as np


def direct_reference(data, w):
    (xf,xm,_), (yf,ym,yv), n0, _ = data
    pos = np.repeat(np.arange(xf.shape[1]), w[:xf.shape[1]].astype(int))
    neg = np.repeat(np.arange(yf.shape[1]), w[xf.shape[1]:].astype(int))
    def paired(x,y):
        diff = x[:,pos,None] - y[:,None,neg]
        return np.mean((diff>0)+0.5*(diff==0))
    result = []
    for _, i, j in sim.SHIFTS:
        base = paired(xf, yf)
        cc = paired(xf, ym[j])-base
        ca = paired(xm[i], yf)-base
        both = paired(xm[i], ym[j])-base
        eq = []
        for a in neg:
            diff = xf[:,pos,None] - yv[j,:,a,None,:n0[a]]
            eq.append(np.mean((diff>0)+0.5*(diff==0)))
        win = np.mean(eq)-base
        result.append([cc,ca,cc-ca,both,both-cc-ca,2*cc-both,win,cc-win])
    return np.array(result)


def scalar_bca(x, draws):
    normal = NormalDist()
    boot = x[1:draws+1]
    jack = x[draws+1:]
    rank = sum(float(i<x[0])+.5*float(i==x[0]) for i in boot)
    z0 = normal.inv_cdf(min(max(rank,.5),draws-.5)/draws)
    delta = jack.mean()-jack
    denominator = 6*sum(delta**2)**1.5
    a = sum(delta**3)/denominator if denominator else 0.
    levels = [.025,.975]
    for alpha in levels.copy():
        num = z0+normal.inv_cdf(alpha)
        levels.append(normal.cdf(z0+num/(1-a*num)))
    return np.quantile(boot,levels,method="linear")


class TestGroupSimulation(unittest.TestCase):
    def test_unit_mass_ties_and_draws(self):
        rng = np.random.default_rng(4421)
        def discrete(n):
            p = rng.integers(0,5,size=(2,2,len(n),max(n)))/4
            p[1,:,:,0] = p[0,:,:,0]
            p *= np.arange(max(n)) < n[:,None]
            return p[0,:,:,0], p.sum(axis=3)/n, p
        n1, n0 = np.array([1,3,1,4,6]), np.array([2,3,5,8])
        d = discrete(n1),discrete(n0),n0,n1
        w, _ = sim.draws(rng, len(n1),len(n0),300)
        scores = sim.weighted_estimates(*sim.kernels(d), w)
        for r in list(range(20))+list(range(301,len(w))):
            np.testing.assert_allclose(scores[r],direct_reference(d,w[r]),atol=1e-14)
        ci = sim.intervals(scores, 300)
        for i in range(4):
            for j in range(8):
                np.testing.assert_allclose(ci[:,i,j],scalar_bca(scores[:,i,j],300),atol=1e-13)

    def test_one_visit_and_zero_delta(self):
        n1, n0 = np.ones(5,int), np.ones(7,int)
        rng = np.random.default_rng(82)
        sample = sim.sample_scores(rng,n1,True), sim.sample_scores(rng,n0,False), n0, n1
        w, _ = sim.draws(rng, 5, 7, 200)
        vals = sim.weighted_estimates(*sim.kernels(sample), w)
        np.testing.assert_array_equal(vals,0)
        np.testing.assert_array_equal(sim.intervals(vals,200),0)

    def test_independent_reference_code_and_kernel_estimates(self):
        rng = np.random.default_rng(331)
        pools = np.arange(1,25),np.arange(5,25)
        d = sim.cohort(rng,130,pools)
        x,y,n0,n1 = d
        empirical = sim.rank_matrix(sim.visit_grid(*x,n1),sim.visit_grid(*y,n0))
        grid = np.r_[empirical[:3,:3].ravel(),empirical[0,3:]]
        w, _ = sim.draws(rng,len(n1),len(n0),10)
        estimates = sim.weighted_estimates(*sim.kernels(d),w)
        np.testing.assert_allclose(estimates[0],sim.contrasts(grid),atol=1e-13)
        np.testing.assert_allclose(estimates[1],direct_reference(d,w[1]),atol=1e-13)
        known = sim.analytic_windows(pools)
        self.assertEqual(known[0,1],known[0,0])
        self.assertEqual(known[1,0],known[0,0])
        self.assertGreater(known[2,2],known[0,2])
        ref,_ = sim.reference_grid(d, known)
        self.assertAlmostEqual(ref[0],known[0,0])

    def test_analytic_zero_shift_and_variance(self):
        k = sim.analytic_windows((np.ones(6,dtype=int),np.ones(8,dtype=int)))
        prob = NormalDist().cdf(1.05/math.sqrt(2*(.85**2+.65**2+.25**2)))
        np.testing.assert_allclose(k, prob, atol=1.e-14)


if __name__ == "__main__":
    unittest.main()
