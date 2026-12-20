"""Coverage of case/control AUROC contrasts under the HMP2-like W4 design.

From the project root:
python scripts/simulate_group_coverage.py --demo examples/cross_window_demo \
  --output group_coverage.csv

Only class labels and counts of distinct specimens are read from the demo.
All AUROC differences are computed from simulated probabilities. No classifier
is trained. Random numbers are shared across the four shift patterns, with
independent streams for reference batches, cohorts and bootstrap draws.
"""
import argparse
import csv
import gzip
import math
import os
import statistics
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np

NORMAL = statistics.NormalDist()
U, R = 130, 2
SHIFTS = (("W4", 1, 1), ("neither", 0, 0), ("controls_only", 0, 1), ("cases_only", 1, 0))
NAMES = ("control_only", "case_only", "control_minus_case", "joint", "interaction",
         "twice_control_minus_joint", "control_window", "control_averaging")
D = 0.35


def visit_counts(demo):
    """Recover visit counts per participant directly from one prediction grid."""
    path = Path(demo) / "predictions_nielsen_esp_to_hmp2_full_l2.csv.gz"
    labels, visits, runs = {}, {}, {}
    with gzip.open(path, "rt", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            j, s, y = row["bootstrap_cluster"], row["sample_id"], int(row["outcome_ibd"])
            if labels.setdefault(j, y) != y or y not in (0, 1):
                raise ValueError("Participant labels are inconsistent")
            if visits.setdefault(s, j) != j:
                raise ValueError("Specimen appears under two participant IDs")
            key = s, j
            if row["split"] in runs.setdefault(key, set()):
                raise ValueError("Duplicate prediction key")
            runs[key].add(row["split"])
    if len(runs) != 1584 or any(len(v) != 10 for v in runs.values()):
        raise ValueError("Incomplete HMP2 prediction grid")
    from collections import Counter
    counts = Counter(visits.values())
    pools = tuple(np.array(sorted(counts[j] for j in labels if labels[j] == y)) for y in [1, 0])
    if tuple(map(len, pools)) != (103, 27) or tuple(map(sum, pools)) != (1172, 412):
        raise ValueError("Unexpected HMP2 sampling structure")
    return pools


def sample_scores(rng, n, case):
    """Return first scores, individual means and individual visit probabilities.

    Each run shares Z and the stationary AR(1) process within each subject.
    The first axis of means/visits indexes no shift and post-first shift.
    """
    k, m = len(n), int(n.max())
    means = np.where(n <= 3, 0.20, 1.05) if case else -0.85
    z = rng.normal(means, 0.85, k)
    v = rng.normal(0, 0.52, (m, k))
    v[0] /= 0.8
    for i in range(1, m):
        v[i] += 0.60 * v[i-1]
    eta = rng.normal(0, 0.25, (R, k, m)) + z[None, :, None] + v.T
    mask = np.arange(m) < n[:, None]
    p = np.empty((2, R, k, m))
    for a, shift in enumerate((0.0, D if case else -D)):
        eta[:, :, 1:] += shift
        p[a] = mask / (1.0 + np.exp(-eta))
    return p[0, :, :, 0], p.sum(axis=3) / n, p


def cohort(rng, size, pools):
    positives = rng.binomial(size, 103 / U)
    if min(positives, size-positives) < 2:
        raise ValueError("At least two participants per class required for acceleration")
    n1, n0 = (rng.choice(pool, count) for pool, count in zip(pools, (positives, size-positives)))
    return sample_scores(rng, n1, True), sample_scores(rng, n0, False), n0, n1


def half_units(x, y):
    """Twice the per-pair concordance, summed over runs."""
    xl, yr = x[:, :, None], y[:, None, :]
    return (xl > yr).sum(axis=0) + (xl >= yr).sum(axis=0)


def kernels(data):
    """Integer-valued kernels for the 9 score pairs and 2 control intermediates."""
    (xf, xm, _), (yf, ym, yv), n0, _ = data
    grid = [half_units(x, y) for x in (xf, *xm) for y in (yf, *ym)]
    scale = int(np.lcm.reduce(n0))
    if scale * U**2 * 2 * R >= 2**53:
        raise ValueError("Too many visits for integer accumulation")
    rows, cols = np.where(np.arange(yv.shape[-1]) < n0[:, None])
    starts = np.cumsum(n0) - n0
    for values in yv:
        k = half_units(xf, values[:, rows, cols])
        grid.append(np.add.reduceat(k, starts, axis=1) * (scale // n0))
    return np.stack(grid, axis=1).astype(float), scale


def contrasts(grid):
    """Use the same baseline for all terms of each subtraction."""
    out = []
    for _, i, j in SHIFTS:
        f = grid[..., 0]
        control = grid[..., 1+j] - f
        case = grid[..., 3*(1+i)] - f
        joint = grid[..., 3*(1+i)+1+j] - f
        window = grid[..., 9+j] - f
        out.append(np.stack((control, case, control-case, joint, joint-control-case,
                             2*control-joint, window, control-window), axis=-1))
    return np.stack(out, axis=-2)


def weighted_estimates(k, scale, w):
    """Apply integer bootstrap weights to both sides, retaining half-credit ties."""
    n1, m, n0 = k.shape
    a, b = w[:, :n1], w[:, n1:]
    den = (2 * R * a.sum(axis=1) * b.sum(axis=1))[:, None]
    counts = np.einsum("nmk,nk->nm", (a @ k.reshape(n1, -1)).reshape(-1, m, n0), b)
    # A pair contributes at most 2R half-units; the final two columns use an
    # additional integer scale for dividing each control's mass among its visits.
    vals = contrasts(counts)
    for g, (_, _, j) in enumerate(SHIFTS):
        window = counts[:, 9+j] - counts[:, 0] * scale
        vals[:, g, 6] = window / (scale * den[:, 0])
        vals[:, g, 7] = (scale * vals[:, g, 0] - window) / (scale * den[:, 0])
    vals[:, :, :6] /= den[:, :, None]
    return vals


def draws(rng, n1, n0, b):
    # Histograms of U independent uniform participant IDs have the prescribed
    # multinomial law. The point estimate and delete-one rows bracket the draws.
    size = n1 + n0
    blocks, need, dropped = [], b, 0
    while need:
        ids = rng.integers(size, size=(need, size))
        ids += (np.arange(need) * size)[:, None]
        w = np.bincount(ids.ravel(), minlength=size*need).reshape(need, size)
        keep = (w[:, :n1].sum(axis=1) > 0) & (w[:, n1:].sum(axis=1) > 0)
        blocks.append(w[keep])
        need -= int(keep.sum())
        dropped += need
    return np.vstack([np.ones(size), *blocks, 1-np.eye(size)]), dropped


def intervals(values, b):
    """Linear-interpolated percentiles and mid-p BCa with delete-one acceleration."""
    point, boot, jack = values[0], values[1:1+b], values[1+b:]
    delta = jack.mean(axis=0) - jack
    denom = 6 * np.sum(delta**2, axis=0)**1.5
    acc = np.divide(np.sum(delta**3, axis=0), denom, out=np.zeros_like(point), where=denom > 0)
    frac = ((boot < point).sum(axis=0) + 0.5 * (boot == point).sum(axis=0)) / b
    p = np.clip(frac, 0.5/b, 1-0.5/b)
    z0 = np.array([NORMAL.inv_cdf(v) for v in p.flat]).reshape(point.shape)
    q = np.empty((4,) + point.shape)
    for i, prob in enumerate([0.025, 0.975]):
        q[i] = prob
        t = z0 + NORMAL.inv_cdf(prob)
        d = 1 - acc*t
        z = z0 + t / np.where(d <= 1e-12, 1, d)
        adj = np.array([NORMAL.cdf(v) for v in z.flat]).reshape(point.shape)
        q[2+i] = np.where(d <= 1e-12, prob, adj)
    rev = q[2] > q[3]
    q[2][rev], q[3][rev] = 0.025, 0.975
    sorted_boot = np.sort(boot, axis=0)
    x = q * (b-1)
    lo = np.floor(x).astype(int)
    left = np.take_along_axis(sorted_boot, lo, axis=0)
    right = np.take_along_axis(sorted_boot, np.minimum(lo+1, b-1), axis=0)
    return left + (x-lo)*(right-left)


def visit_grid(first, means, visits, counts):
    """First scores, two means and two visit-level distributions."""
    mask = np.arange(visits.shape[-1]) < counts[:, None]
    mass = np.repeat(1/counts, counts)
    return [(a, None) for a in (first, *means)] + [(a[:, mask], mass) for a in visits]


def rank_matrix(cases, controls):
    """Independent reference computation, using weighted ranks, with half ties."""
    out = np.zeros((5, 5))
    for run in range(R):
        for j, (c, wc) in enumerate(controls):
            order = np.argsort(c[run])
            s = c[run][order]
            W = None if wc is None else np.r_[0., np.cumsum(wc[order])]
            for i, (p, wp) in enumerate(cases):
                if (i >= 3 and 1 <= j <= 2) or (j >= 3 and 1 <= i <= 2):
                    continue
                left = np.searchsorted(s, p[run], side="left")
                right = np.searchsorted(s, p[run], side="right")
                h = ((left+right)/(2*len(s)) if wc is None
                     else (W[left]+W[right])/(2*W[-1]))
                out[i, j] += np.average(h, weights=wp) / R
    return out


def analytic_windows(pools):
    """Population AUROCs for all combinations of first or random-visit scores.

    A random visit is uniform within a person. Given the visit counts and the
    first/post-first indicators, the independent case and control logits differ
    by a normal variate with a known variance. Marginalise over empirical counts.
    """
    n1, n0 = pools
    sd = math.sqrt(2 * (0.85**2 + 0.65**2 + 0.25**2))
    out = np.zeros((3, 3))
    for i in range(3):
        for j in range(3):
            for n in n1:
                u = 1-1/n if i == 2 else 0.
                v = 1-np.mean(1/n0) if j == 2 else 0.
                diff = (0.20 if n <= 3 else 1.05) + 0.85
                for a, wa in enumerate((1-u, u)):
                    for b, wb in enumerate((1-v, v)):
                        out[i,j] += wa*wb*NORMAL.cdf((diff+D*(a+b))/sd)/len(n1)
    return out


def reference_grid(data, known):
    """Exact window AUROC plus the MC residual for replacing visits by means."""
    x, y, n0, n1 = data
    auc = rank_matrix(visit_grid(*x, n1), visit_grid(*y, n0))
    idx = np.array([0, 3, 4])
    emp = auc[idx[:, None], idx]
    adjusted = known + (auc[:3,:3] - emp)
    return np.r_[adjusted.ravel(), known[0, 1:]], emp


def run(args):
    pools = visit_counts(args.demo)
    ref_rng, score_rng, boot_rng = (np.random.default_rng(s) for s in np.random.SeedSequence(args.seed).spawn(3))
    known = analytic_windows(pools)
    refs, emp = [], []
    for j in range(args.batches):
        adj, raw = reference_grid(cohort(ref_rng, args.batch_size, pools), known)
        refs.append(adj)
        emp.append(raw)
        if (j+1) % 10 == 0:
            print(f"{j+1}/{args.batches} reference batches", flush=True)
    ref_se = np.std(emp, axis=0, ddof=1)/math.sqrt(args.batches)
    print("Analytical visit AUROC grid:", known, "simulation:", np.mean(emp, axis=0), flush=True)
    if np.any(abs(np.mean(emp, axis=0)-known) > 6*ref_se + 1e-12):
        raise RuntimeError("Failed analytical reference check")
    mc = contrasts(np.array(refs))
    truth = mc.mean(axis=0)
    se = mc.std(axis=0, ddof=1) / math.sqrt(args.batches)
    se[:, 6] = 0.
    stats, endpoints, boot_sd = [], [], []
    rejected = 0
    max_resid = 0.
    for rep in range(args.cohorts):
        k, scale = kernels(cohort(score_rng, U, pools))
        w, rejected_now = draws(boot_rng, k.shape[0], k.shape[2], args.draws)
        rejected += rejected_now
        v = weighted_estimates(k, scale, w)
        max_resid = max(max_resid, np.max(abs(v[..., 0]-v[..., 6]-v[..., 7])),
                        np.max(abs(v[..., 3]-v[..., 0]-v[..., 1]-v[..., 4])))
        stats.append(v[0])
        endpoints.append(intervals(v, args.draws))
        boot_sd.append(v[1:1+args.draws].std(axis=0, ddof=1))
        if (rep+1) % 100 == 0:
            print(f"{rep+1}/{args.cohorts} cohorts", flush=True)
    if max_resid > 1e-12:
        raise RuntimeError("Inconsistent paired contrasts")
    stats = np.array(stats)
    endpoints = np.array(endpoints)
    mean, sd = stats.mean(axis=0), stats.std(axis=0, ddof=1)
    bs = np.mean(boot_sd, axis=0)
    output = []
    for g, (name, i, j) in enumerate(SHIFTS):
        for a, label in enumerate(NAMES):
            row = dict(scenario=name, case_shift=D*i, control_shift=-(D*j) if j else 0.,
                       estimand=label, U=U, runs=R, cohorts=args.cohorts, draws=args.draws,
                       batches=args.batches, batch_size=args.batch_size, seed=args.seed,
                       reference_method="analytic" if a == 6 else "analytic_plus_MC_residual",
                       reference_pp=100*truth[g, a], reference_mcse_pp=100*se[g, a],
                       mean_estimate_pp=100*mean[g, a], bias_pp=100*(mean[g, a]-truth[g, a]),
                       empirical_sd_pp=100*sd[g, a], mean_boot_sd_pp=100*bs[g, a],
                       sd_ratio=bs[g,a]/sd[g,a], rejected_draws=rejected, max_identity_error=max_resid)
            for j0, method in [(0, "percentile"), (2, "bca")]:
                lo, hi = endpoints[:, j0, g, a], endpoints[:, j0+1, g, a]
                coverage = np.mean((lo <= truth[g, a]) & (truth[g, a] <= hi))
                row[f"{method}_coverage_pct"] = 100*coverage
                row[f"{method}_coverage_mcse_pp"] = 100*math.sqrt(coverage*(1-coverage)/args.cohorts)
                row[f"{method}_mean_width_pp"] = 100*np.mean(hi-lo)
            output.append(row)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with Path(args.output).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(output[0]))
        writer.writeheader()
        for row in output:
            writer.writerow({k:format(v, ".12g") if isinstance(v,float) else v for k,v in row.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", type=Path, default=Path("examples/cross_window_demo"))
    parser.add_argument("--output", type=Path, default=Path("group_coverage.csv"))
    parser.add_argument("--cohorts", type=int, default=1000)
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--batches", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=40000)
    parser.add_argument("--seed", type=int, default=731049)
    run(parser.parse_args())
