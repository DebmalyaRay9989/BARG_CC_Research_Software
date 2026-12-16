# SPDX-FileCopyrightText: 2026 Debmalya Ray
# SPDX-License-Identifier: MIT

"""Matched scikit-learn clustering baseline for BARG-CC (synthetic view corruption)."""
import argparse
import json
import platform
import statistics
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit('Output already exists; choose a new filename.')
    if bargcc.__version__ != '0.1.6.post1':
        raise RuntimeError('Expected BARG-CC 0.1.6.post1')
    X, y = load_digits(return_X_y=True)
    X = np.asarray(X, dtype=np.float64) / 16.0
    mask = np.ones((len(X), 2), dtype=bool)
    rho = 0.1
    kappa = certified_strength(rho, 2)
    results = []
    with threadpool_limits(limits=1):
        for seed in (11, 23, 37, 47, 59):
            rng = np.random.default_rng(seed)
            corrupted = rng.random(len(X)) < 0.3
            noise = rng.normal(0, 0.75, size=(len(X), 32))
            for scenario in ('clean', 'corrupted'):
                views = [X[:, ::2].copy(), X[:, 1::2].copy()]
                scores = np.ones((len(X), 2))
                if scenario == 'corrupted':
                    views[1][corrupted] += noise[corrupted]
                    scores[corrupted, 1] = 0.0
                methods = ['concatenation', 'uniform_fusion', 'reliability_fusion']
                # Rotate execution order across seeds; all methods use the same KMeans settings.
                shift = seed % len(methods)
                for method in methods[shift:] + methods[:shift]:
                    elapsed, ari, nmi = [], [], []
                    for _ in range(3):
                        start = time.perf_counter()
                        if method == 'concatenation':
                            z = np.concatenate(views, axis=1)
                        else:
                            s = np.ones_like(scores) if method == 'uniform_fusion' else scores
                            z, _, _ = fuse_blocks(views, mask, s, kappa=kappa,
                                                  rho=rho, dimension_balance=True)
                        labels = KMeans(n_clusters=10, n_init=10, random_state=seed,
                                        algorithm='lloyd').fit_predict(z)
                        elapsed.append((time.perf_counter() - start) * 1000)
                        ari.append(float(adjusted_rand_score(y, labels)))
                        nmi.append(float(normalized_mutual_info_score(y, labels)))
                    record = dict(seed=seed, scenario=scenario, method=method,
                                  corrupted_rows=int(corrupted.sum()) if scenario == 'corrupted' else 0,
                                  ari=statistics.median(ari), nmi=statistics.median(nmi),
                                  median_ms=statistics.median(elapsed), raw_ms=elapsed)
                    results.append(record)
                    print(json.dumps(record), flush=True)
    summary = []
    for scenario in ('clean', 'corrupted'):
        for method in ('concatenation', 'uniform_fusion', 'reliability_fusion'):
            rows = [r for r in results if r['scenario'] == scenario and r['method'] == method]
            summary.append(dict(scenario=scenario, method=method,
                                mean_ari=statistics.mean(r['ari'] for r in rows),
                                sd_ari=statistics.stdev(r['ari'] for r in rows),
                                mean_nmi=statistics.mean(r['nmi'] for r in rows),
                                median_ms=statistics.median(r['median_ms'] for r in rows)))
    report = dict(bargcc=bargcc.__version__, sklearn=sklearn.__version__, numpy=np.__version__,
                  python=platform.python_version(), platform=platform.platform(),
                  rho=rho, kappa=float(kappa), samples=len(X), dimensions_per_view=32,
                  seeds=[11,23,37,47,59], repetitions=3, clusters=10, noise_sd=0.75,
                  corruption_probability=0.3, scope='Transductive synthetic corruption of Digits; oracle corruption flags, not learned reliability; timing includes fusion and KMeans, excludes metrics and input preparation; no certification benchmark.',
                  summary=summary, results=results)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as f:
        json.dump(report, f, indent=2)
    print(json.dumps(summary, indent=2))
    print('Saved', args.output)


if __name__ == '__main__':
    main()
