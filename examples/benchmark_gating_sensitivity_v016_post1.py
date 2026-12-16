# SPDX-FileCopyrightText: 2026 Debmalya Ray
# SPDX-License-Identifier: MIT

"""Exploratory paired Digits sensitivity audit; no parameter selection or accuracy guarantee."""
import argparse
import json
import platform
import statistics as st
import time
from pathlib import Path

import numpy as np
import sklearn
from sklearn.cluster import KMeans
from sklearn.datasets import load_digits
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from threadpoolctl import threadpool_limits
import bargcc
from bargcc import certified_strength, fuse_blocks

SEEDS = (101, 103, 107, 109, 113)
NOISE_LEVELS = (0.0, 0.25, 0.75, 1.5)
FRACTIONS = (0.25, 0.5, 1.0)
RHO = 0.1
PROBABILITY = 0.3


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit('Output already exists; choose another filename.')
    if bargcc.__version__ != '0.1.6.post1':
        raise RuntimeError('Expected BARG-CC 0.1.6.post1')
    X, y = load_digits(return_X_y=True)
    X = np.asarray(X, dtype=np.float64) / 16.0
    mask = np.ones((len(X), 2), dtype=bool)
    cap = float(certified_strength(RHO, 2))
    results = []
    methods = [('concatenation', None), ('uniform_fusion', None)] + [
        (f'gating_{f:g}', f) for f in FRACTIONS]
    with threadpool_limits(limits=1):
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            affected = rng.random(len(X)) < PROBABILITY
            noise = rng.standard_normal((len(X), 32))
            scores = np.ones((len(X), 2))
            scores[affected, 1] = 0.0
            for sigma in NOISE_LEVELS:
                views = [X[:, ::2].copy(), X[:, 1::2].copy()]
                views[1][affected] += sigma * noise[affected]
                shift = seed % len(methods)
                for name, fraction in methods[shift:] + methods[:shift]:
                    start = time.perf_counter()
                    if name == 'concatenation':
                        z = np.concatenate(views, axis=1)
                    else:
                        s = np.ones_like(scores) if fraction is None else scores
                        kappa = cap if fraction is None else cap * fraction
                        z, _, _ = fuse_blocks(views, mask, s, kappa=kappa,
                                              rho=RHO, dimension_balance=True)
                    labels = KMeans(n_clusters=10, n_init=10, random_state=seed,
                                    algorithm='lloyd').fit_predict(z)
                    elapsed = (time.perf_counter() - start) * 1000
                    row = dict(seed=seed, noise_sd=sigma, method=name,
                               gate_fraction=fraction, affected_rows=int(affected.sum()),
                               ari=float(adjusted_rand_score(y, labels)),
                               nmi=float(normalized_mutual_info_score(y, labels)),
                               elapsed_ms=elapsed)
                    results.append(row)
                    print(json.dumps(row), flush=True)
    summary = []
    for sigma in NOISE_LEVELS:
        baseline = {r['seed']: r['ari'] for r in results if
                    r['noise_sd'] == sigma and r['method'] == 'uniform_fusion'}
        for name, _ in methods:
            rows = [r for r in results if r['noise_sd'] == sigma and r['method'] == name]
            delta = [r['ari'] - baseline[r['seed']] for r in rows]
            summary.append(dict(noise_sd=sigma, method=name,
                                mean_ari=st.mean(r['ari'] for r in rows),
                                sd_ari=st.stdev(r['ari'] for r in rows),
                                mean_nmi=st.mean(r['nmi'] for r in rows),
                                mean_paired_ari_delta_vs_uniform=st.mean(delta),
                                paired_ari_deltas_vs_uniform=delta))
    report = dict(bargcc=bargcc.__version__, sklearn=sklearn.__version__,
                  numpy=np.__version__, python=platform.python_version(),
                  platform=platform.platform(), seeds=SEEDS, noise_levels=NOISE_LEVELS,
                  gate_fractions=FRACTIONS, rho=RHO, certified_strength_cap=cap,
                  corruption_probability=PROBABILITY, samples=len(X),
                  scope=('Exploratory transductive Digits sensitivity audit. Oracle flags; '
                         'at sigma=0 flags remain active as a negative control. '
                         'Same paired perturbations and KMeans seed across methods. '
                         'No tuning or selection using labels; all settings reported. '
                         'One timing per fit, not a confirmatory timing benchmark. '
                         'Not an independent dataset or a certification test.'),
                  summary=summary, results=results)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as f:
        json.dump(report, f, indent=2)
    print('Saved', args.output)


if __name__ == '__main__':
    main()
