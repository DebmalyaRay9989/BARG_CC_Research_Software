# SPDX-FileCopyrightText: 2026 Debmalya Ray
# SPDX-License-Identifier: MIT

"""Run multi-seed digits or user-supplied aligned-feature NPZ audits."""
import argparse
import hashlib
import json
import platform
from pathlib import Path
import numpy as np
import sklearn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from bargcc import __version__
from bargcc.audit import audit_partition


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, help='NPZ: view_0,...,mask,scores,train,test; labels optional')
    p.add_argument('--clusters', type=int)
    p.add_argument('--seeds', type=int, nargs='+', default=[11, 23, 42, 47, 59])
    p.add_argument('--radii', type=float, nargs='+', default=[0., .05, .1, .2])
    p.add_argument('--draws', type=int, default=20)
    p.add_argument('--kappa', type=float, default=.7)
    p.add_argument('--rho', type=float, default=.1)
    p.add_argument('--dimension-balance', action='store_true')
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    runs = []
    if a.input:
        with np.load(a.input, allow_pickle=False) as f:
            mask, scores = f['mask'], f['scores']
            views = [f[f'view_{i}'] for i in range(mask.shape[1])]
            train, test = f['train'], f['test']
            labels = f['labels'] if 'labels' in f else None
        if a.clusters is None:
            p.error('--clusters required with external input')
        source = {'kind':'user_supplied_aligned_features', 'filename':a.input.name,
                  'sha256':hashlib.sha256(a.input.read_bytes()).hexdigest()}
    else:
        data = load_digits()
        views = [data.data[:, :24], data.data[:, 24:48], data.data[:, 48:]]
        views = [v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1.) for v in views]
        labels = data.target
        source = {'kind':'constructed_digit_views', 'samples':len(labels), 'widths':[24,24,16],
                  'missingness':'independent simulated 20%, all-missing rows repaired', 'scores':'synthetic uniform [0.1,0.9]'}
    for seed in a.seeds:
        if not a.input:
            rng = np.random.default_rng(seed)
            train, test = train_test_split(np.arange(len(labels)), test_size=.2, random_state=seed, stratify=labels)
            mask = rng.random((len(labels), 3)) > .2
            mask[~mask.any(axis=1), 0] = True
            scores = rng.uniform(.1, .9, size=mask.shape)
        runs.append(audit_partition(views, mask, scores, train, test, n_clusters=a.clusters or 10,
            kappa=a.kappa, rho=a.rho, radii=a.radii, draws=a.draws, seed=seed, labels=labels,
            dimension_balance=a.dimension_balance))
    summary = []
    for i, r in enumerate(sorted(a.radii)):
        rows = [run['audits'][i] for run in runs]
        summary.append({'score_error':r, 'mean_coverage':float(np.mean([x['coverage'] for x in rows])),
            'min_coverage':min(x['coverage'] for x in rows), 'max_coverage':max(x['coverage'] for x in rows),
            **{k:sum(x[k] for x in rows) for k in ['sampled_checks','observed_bound_violations','certified_label_changes']}})
    result = {'source':source, 'software_version':__version__, 'environment':{'python':platform.python_version(), 'numpy':np.__version__, 'sklearn':sklearn.__version__, 'platform':platform.platform()}, 'runs':runs,'summary':summary}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    print(json.dumps(summary, indent=2))
    if any(x['observed_bound_violations'] or x['certified_label_changes'] for x in summary):
        raise SystemExit('Observed audit discrepancy: inspect JSON; no certification success claimed')

if __name__ == '__main__':
    main()
