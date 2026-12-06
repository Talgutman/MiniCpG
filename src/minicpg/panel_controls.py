"""Fixed-panel controls and conditional paired performance comparisons."""
from collections import Counter, defaultdict
from copy import deepcopy
import numpy as np
import pandas as pd
from scipy import sparse

METRICS = ('macro_f1', 'accuracy', 'weighted_f1', 'balanced_accuracy')


def control_plan(original, repeats=10, seed=20261126):
    """Reproduce randomized frequency ties, preserving original probe order."""
    plan = deepcopy(original)
    panels = plan['primary_panels']
    if panels[0]['panel_id'] != 'consensus':
        raise ValueError('The first panel must be consensus')
    k = len(panels[0]['probes'])
    if any(len(r['probes']) != k or len(set(r['probes'])) != k for r in panels):
        raise ValueError('Original panels must contain distinct probes at the same size')
    counts = Counter(p for row in panels[1:] for p in row['probes'])
    ranked = sorted(counts, key=lambda p: (counts[p], p))
    rng = np.random.default_rng(seed)
    nfolds = len(panels) - 1
    for row in panels:
        row['family'] = 'consensus' if row['panel_id'] == 'consensus' else 'single_split'
    for rep in range(repeats):
        probes = sorted(ranked, key=lambda p: (counts[p], rng.random()))[:k]
        panels.append(dict(panel_id=f'least_frequency_{rep:02d}', probes=probes,
                           family='least_frequency'))
    for row in panels:
        row['mean_selection_frequency'] = float(np.mean([counts[p] / nfolds for p in row['probes']]))
    plan.update(control_seed=seed, control_repeats=repeats, selection_folds=nfolds,
                selection_counts=dict(counts))
    return plan


def metric_engine(predictions, truth, nclasses):
    """Weighted metrics on a fixed model axis; recall averages present classes."""
    pred = np.asarray(predictions, dtype=int)
    y = np.asarray(truth, dtype=int)
    if pred.ndim != 2 or pred.shape[1] != len(y) or not len(y):
        raise ValueError('Prediction and truth dimensions do not match')
    if np.any(pred < 0) or np.any(pred >= nclasses) or np.any(y < 0) or np.any(y >= nclasses):
        raise ValueError('Labels outside model class axis')
    m, n = pred.shape
    rows = (np.arange(m)[:, None] * nclasses + pred).ravel()
    cols = np.tile(np.arange(n), m)
    correct = (pred == y[None, :]).ravel()
    pc = sparse.coo_matrix((np.ones(m*n), (rows, cols)), shape=(m*nclasses,n)).tocsr()
    tc = sparse.coo_matrix((np.ones(correct.sum()), (rows[correct], cols[correct])), shape=(m*nclasses,n)).tocsr()
    truth_matrix = sparse.coo_matrix((np.ones(n), (y,np.arange(n))),shape=(nclasses,n)).tocsr()

    def calculate(weights):
        w = np.asarray(weights, dtype=float)
        if w.ndim == 1:
            w = w[:, None]
        if w.shape[0] != n or not np.isfinite(w).all() or np.any(w < 0) or np.any(w.sum(0) <= 0):
            raise ValueError('Invalid evaluation weights')
        b = w.shape[1]
        predicted = (pc @ w).reshape(m,nclasses,b)
        tp = (tc @ w).reshape(m,nclasses,b)
        support = np.asarray(truth_matrix @ w)
        denom = predicted + support[None,:,:]
        f1 = np.divide(2*tp,denom,out=np.zeros_like(tp),where=denom>0)
        recall = np.divide(tp,support[None,:,:],out=np.zeros_like(tp),where=support[None,:,:]>0)
        total = w.sum(0)
        ba = recall.sum(1) / (support>0).sum(0)
        return np.stack([f1.mean(1), tp.sum(1)/total,
                         (f1*support[None,:,:]).sum(1)/total, ba],axis=1)
    return calculate


def paired_comparisons(predictions, truth, nclasses, families, units,
                       replicates=2000, seed=20261105):
    """Resample patient groups jointly, stratified by their truth-class sets.

    Each family must contain the same number of fitted seeds for every panel.
    Panels/models stay fixed: these intervals do not resample panel selection.
    """
    y = np.asarray(truth)
    if len(units) != len(y) or pd.isna(units).any():
        raise ValueError('Every evaluation row requires a resampling unit')
    families = np.asarray(families)
    cons = np.flatnonzero(families == 'consensus')
    other = {name:np.flatnonzero(families == name) for name in ('single_split','least_frequency')}
    if not len(cons) or any(not len(v) for v in other.values()):
        raise ValueError('Consensus, single-split and least-frequency families are required')
    calc = metric_engine(predictions,y,nclasses)
    point = calc(np.ones(len(y)))[:,:,0]
    cl, names = pd.factorize(np.asarray(units),sort=True)
    strata = defaultdict(list)
    for i in range(len(names)):
        strata[tuple(np.unique(y[cl==i]))].append(i)
    rng = np.random.default_rng(seed)
    boot = {name:np.empty((replicates,len(METRICS))) for name in other}
    for start in range(0,replicates,32):
        end = min(start+32,replicates)
        weights = np.zeros((len(y),end-start))
        for b in range(end-start):
            counts = np.zeros(len(names))
            for ids in strata.values():
                counts[ids] = rng.multinomial(len(ids),np.full(len(ids),1/len(ids)))
            weights[:,b] = counts[cl]
        values = calc(weights)
        for name,ix in other.items():
            boot[name][start:end] = (values[cons].mean(0)-values[ix].mean(0)).T
    rows = []
    for name,ix in other.items():
        for j,metric in enumerate(METRICS):
            lo,hi = np.quantile(boot[name][:,j],[.025,.975])
            rows.append(dict(contrast='consensus_minus_'+name,metric=metric,
                             difference=float(point[cons,j].mean()-point[ix,j].mean()),
                             ci_low=float(lo),ci_high=float(hi),replicates=replicates))
    return point,rows,boot
