# SPDX-FileCopyrightText: 2026 Debmalya Ray
# SPDX-License-Identifier: MIT

"""MFEAT conditional decision audit; no end-to-end fusion guarantee.
Uses six supplied views and the prior train-only standardization protocol.
"""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import time
import numpy as np
import sklearn
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
import bargcc
from bargcc.core import fuse_blocks, centroid_assignment_certificate
from bargcc.exact import exact_centroid_assignment_certificate
from bargcc.exact_integer import exact_integer_centroid_assignment_certificate
from bargcc.hybrid import hybrid_centroid_assignment_certificate
from bargcc.conservative_bounds import conservative_view_norm, conservative_block_perturbation_bound

FILES = {'mfeat-fou': 76, 'mfeat-fac': 216, 'mfeat-kar': 64,
         'mfeat-pix': 240, 'mfeat-zer': 47, 'mfeat-mor': 6}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare(ref, got):
    a, b = ref
    c, d = got
    return {'decision_disagreements': int(np.sum(a != c)),
            'label_disagreements': int(np.sum(b != d)),
            'false_certificates': int(np.sum(c & (~a | (b != d))))}


def timed(fn, *args, **kwargs):
    start = time.perf_counter()
    result = fn(*args, **kwargs)
    return result, time.perf_counter() - start


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--seeds', nargs='+', type=int, default=[11,23,42,47,59])
    p.add_argument('--radii', nargs='+', type=float, default=[0,.05,.1,.2])
    p.add_argument('--rational-rows', type=int, default=8)
    a = p.parse_args()
    if a.output.exists(): p.error('Output exists; choose a new filename.')
    if len(set(a.seeds)) != len(a.seeds) or len(set(a.radii)) != len(a.radii):
        p.error('Use unique seeds and radii.')
    if not all(np.isfinite(r) and r >= 0 for r in a.radii): p.error('Invalid radii.')
    if not 1 <= a.rational_rows <= 400: p.error('rational-rows must be 1..400')
    raw, hashes = [], {}
    for name, width in FILES.items():
        paths = list(a.data_dir.rglob(name))
        if len(paths) != 1: p.error(f'Expected one {name}; found {len(paths)}')
        path = paths[0]
        x = np.loadtxt(path, dtype=np.float64)
        if x.shape != (2000, width) or not np.isfinite(x).all():
            p.error(f'{name}: expected finite (2000,{width})')
        raw.append(x); hashes[name] = sha(path)
    # Assumes original UCI ordering (200 rows per digit); shape alone cannot authenticate it.
    labels = np.repeat(np.arange(10), 200)
    runs = []
    for seed in a.seeds:
        train, test = train_test_split(np.arange(2000), test_size=.2,
                                       stratify=labels, random_state=seed)
        views = []
        for x in raw:
            z = StandardScaler().fit(x[train]).transform(x)
            views.append(z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1.))
        rng = np.random.default_rng(seed)
        mask = rng.random((2000,6)) >= .2
        empty = np.flatnonzero(~mask.any(axis=1))
        mask[empty, rng.integers(0,6,size=len(empty))] = True
        scores = rng.uniform(.1,.9,size=mask.shape)
        z, _, _ = fuse_blocks(views, mask, scores, kappa=.6, rho=.05)
        c = KMeans(n_clusters=10,n_init=10,random_state=seed).fit(z[train]).cluster_centers_
        norm_start = time.perf_counter()
        norms = [max(conservative_view_norm(v[i]) for v, active in zip(views, mask[i]) if active) for i in test]
        norm_time = time.perf_counter() - norm_start
        subset = np.sort(np.random.default_rng(seed).choice(len(test), size=a.rational_rows, replace=False))
        for radius in a.radii:
            start = time.perf_counter()
            eps = np.array([conservative_block_perturbation_bound(r, int(mask[i].sum()), .6, radius) for i,r in zip(test,norms)])
            bound_time = time.perf_counter() - start
            integer, ti = timed(exact_integer_centroid_assignment_certificate,z[test],c,eps)
            hybrid, th = timed(hybrid_centroid_assignment_certificate,z[test],c,eps,return_diagnostics=True)
            fast, tf = timed(centroid_assignment_certificate,z[test],c,eps)
            rational, tr = timed(exact_centroid_assignment_certificate,z[test][subset],c,eps[subset])
            cert, idx = integer
            record = {'seed':seed, 'radius':radius, 'rows':len(test), 'certified':int(cert.sum()),
                'coverage':float(cert.mean()), 'rational_subset_rows':len(subset),
                'rational_subset_test_indices':test[subset].tolist(),
                'hybrid_diagnostics':hybrid[2], 'hybrid_vs_integer':compare(integer,hybrid[:2]),
                'float_vs_integer':compare(integer,(fast[0],fast[2])),
                'integer_vs_rational_subset':compare(rational,(cert[subset],idx[subset])),
                'runtime_seconds_single_call':{'integer':ti,'hybrid':th,'float':tf,'rational_subset':tr,'conservative_bounds':bound_time},
                'norm_precompute_seconds_shared_per_seed':norm_time,
                'heldout_ari':float(adjusted_rand_score(labels[test],idx)),
                'heldout_nmi':float(normalized_mutual_info_score(labels[test],idx))}
            runs.append(record)
            print(f'Seed {seed}, radius {radius:g}: {record["certified"]}/400 certified; fallback={hybrid[2]["exact_rows"]}; hybrid differences={record["hybrid_vs_integer"]}', flush=True)
    src = Path(bargcc.__file__).parent
    report = {'scope':'Conditional centroid decisions on stored fused binary64 inputs, using conservative ideal-fusion bounds; no fusion-rounding or semantic reliability guarantee. Synthetic scores and masks. Not independent of prior dataset use.',
              'dataset':'UCI Multiple Features (input identity requires source verification)', 'file_sha256':hashes,
              'view_widths':FILES,'seeds':a.seeds,'radii':a.radii,'kappa':.6,'rho':.05,'missingness_probability':.2,
              'protocol':'80/20 stratified split; train-only standardization; per-view row scaling; fixed fitted KMeans; rational check on seeded subset; integer reference on all rows',
              'environment':{'python':platform.python_version(),'numpy':np.__version__,'sklearn':sklearn.__version__,'platform':platform.platform(),'package_version':bargcc.__version__},
              'source_sha256':{n:sha(src/n) for n in ('core.py','exact.py','exact_integer.py','hybrid.py','conservative_bounds.py')},
              'script_sha256':sha(Path(__file__)), 'runs':runs}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x',encoding='utf8') as f: json.dump(report,f,indent=2,allow_nan=False)
    print('Evidence:',a.output)
    if any(any(r[key].values()) for r in runs for key in ('hybrid_vs_integer','integer_vs_rational_subset')):
        raise SystemExit('Exact-path discrepancy: inspect report.')
    print('Exact-path comparisons passed. Floating-point disagreements, if any, are recorded separately.')

if __name__ == '__main__': main()
