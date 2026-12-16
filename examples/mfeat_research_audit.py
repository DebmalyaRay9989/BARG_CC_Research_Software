# SPDX-FileCopyrightText: 2026 Debmalya Ray
# SPDX-License-Identifier: MIT

"""MFEAT audit for BARG-CC 0.1.3. Human review required before research use."""
import argparse
import hashlib
import json
import platform
from pathlib import Path
import numpy as np
import sklearn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from bargcc import __version__
from bargcc.audit import audit_partition

FILES = {'mfeat-fou':76, 'mfeat-fac':216, 'mfeat-kar':64,
         'mfeat-pix':240, 'mfeat-zer':47, 'mfeat-mor':6}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--seeds', nargs='+', type=int, default=[11,23,42,47,59])
    p.add_argument('--radii', nargs='+', type=float, default=[0,.05,.1,.2])
    p.add_argument('--draws', type=int, default=20)
    a = p.parse_args()
    if __version__ != '0.1.3':
        p.error('Use BARG-CC v0.1.3 for this protocol')
    raw, hashes = [], {}
    for name, width in FILES.items():
        paths = list(a.data_dir.rglob(name))
        if len(paths) != 1:
            p.error(f'Expected exactly one extracted {name}, found {len(paths)}')
        path = paths[0]
        x = np.loadtxt(path, dtype=np.float64)
        if x.shape != (2000,width) or not np.isfinite(x).all():
            p.error(f'{name}: expected finite shape (2000,{width}), got {x.shape}')
        raw.append(x)
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    # UCI documents class order: 200 observations per numeral in every file.
    labels = np.repeat(np.arange(10),200)
    runs = []
    for seed in a.seeds:
        train,test = train_test_split(np.arange(2000),test_size=.2,
                                      random_state=seed,stratify=labels)
        views = []
        for x in raw:
            z = StandardScaler().fit(x[train]).transform(x)
            z = z / np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1.)
            views.append(z)
        rng = np.random.default_rng(seed)
        mask = rng.random((2000,6)) >= .2
        # Repair all-missing rows by exposing one randomly chosen view.
        empty = np.flatnonzero(~mask.any(axis=1))
        mask[empty,rng.integers(0,6,size=len(empty))] = True
        scores = rng.uniform(.1,.9,size=mask.shape)
        # Six-view floor: kappa <= 0.5 log((1/rho - 1)/5).
        runs.append(audit_partition(views,mask,scores,train,test,n_clusters=10,
                    kappa=.6,rho=.05,radii=a.radii,draws=a.draws,seed=seed,
                    labels=labels,dimension_balance=False))
        print(f'Completed seed {seed}', flush=True)
    summary = []
    for i,r in enumerate(sorted(a.radii)):
        rows = [run['audits'][i] for run in runs]
        summary.append({'score_error':r,'mean_coverage':float(np.mean([x['coverage'] for x in rows])),
            'min_coverage':min(x['coverage'] for x in rows),'max_coverage':max(x['coverage'] for x in rows),
            **{k:sum(x[k] for x in rows) for k in ['sampled_checks','observed_bound_violations','certified_label_changes']}})
    metrics = {method:{metric:float(np.mean([r['metrics'][method][metric] for r in runs]))
               for metric in ['ari','nmi']} for method in ['uniform','gated']}
    result = {'dataset':{'name':'UCI Multiple Features','doi':'10.24432/C5HC70','file_sha256':hashes,'view_widths':FILES},
        'protocol':{'split':'seeded stratified 80/20; scaler fit on training only; labels for stratification and evaluation, not centroid fitting',
          'preprocessing':'train-fitted standardization then per-row per-view norm scaling',
          'missingness':'simulated independent 20%, all-missing rows repaired',
          'scores':'synthetic uniform [0.1,0.9], not measured reliability',
          'kappa':.6,'rho':.05,'draws':a.draws,'seeds':a.seeds,'radii':a.radii},
        'software_version':__version__, 'environment':{'python':platform.python_version(),'numpy':np.__version__,'sklearn':sklearn.__version__,'platform':platform.platform()},
        'metrics':metrics,'summary':summary,'runs':runs}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps({'metrics':metrics,'summary':summary},indent=2))
    if any(x['observed_bound_violations'] or x['certified_label_changes'] for x in summary):
        raise SystemExit('Audit discrepancy: inspect saved JSON; no success claimed')

if __name__ == '__main__':
    main()
