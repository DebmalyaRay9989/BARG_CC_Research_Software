# SPDX-FileCopyrightText: 2026 Debmalya Ray
# SPDX-License-Identifier: MIT

"""Compare conditional centroid decisions on a real dataset, not a fusion proof."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import time
import numpy as np
import sklearn
from sklearn.cluster import KMeans
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
import bargcc
from bargcc import fuse_blocks, centroid_assignment_certificate
from bargcc.exact import exact_centroid_assignment_certificate
from bargcc.exact_integer import exact_integer_centroid_assignment_certificate
from bargcc.hybrid import hybrid_centroid_assignment_certificate
from bargcc.conservative_bounds import conservative_view_norm, conservative_block_perturbation_bound


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('evidence/integrated_digits_v015.json'))
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit('Output exists: choose another --output to preserve evidence.')
    data = load_digits()
    rng = np.random.default_rng(42)
    train, test = train_test_split(np.arange(len(data.data)), test_size=.2, random_state=42, stratify=data.target)
    views = [data.data[:, :24], data.data[:, 24:48], data.data[:, 48:]]
    views = [v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1.) for v in views]
    mask = rng.random((len(data.data), 3)) > .2
    mask[~mask.any(axis=1), 0] = True
    scores = rng.uniform(.1, .9, size=mask.shape)
    z, _, _ = fuse_blocks(views, mask, scores, kappa=.7, rho=.1)
    centers = KMeans(n_clusters=10, n_init=10, random_state=42).fit(z[train]).cluster_centers_
    # Conservative norms of actual stored input blocks, not of unstored ideal preprocessing.
    norms = [max(conservative_view_norm(v[i]) for v, available in zip(views, mask[i]) if available) for i in test]
    results = []
    for delta in (0., .05, .1, .2):
        eps = np.array([conservative_block_perturbation_bound(r, int(mask[i].sum()), .7, delta) for i, r in zip(test, norms)])
        methods = [('rational', exact_centroid_assignment_certificate), ('integer', exact_integer_centroid_assignment_certificate), ('hybrid', lambda x,c,e: hybrid_centroid_assignment_certificate(x,c,e,return_diagnostics=True)), ('legacy_float', centroid_assignment_certificate)]
        out, times = {}, {}
        for name, fn in methods:
            start = time.perf_counter()
            out[name] = fn(z[test], centers, eps)
            times[name] = time.perf_counter()-start
        a,b = out['rational']
        row = {'delta':delta, 'rows':len(test), 'certified_rows':int(a.sum()), 'runtime_seconds_single_run':times, 'hybrid_diagnostics':out['hybrid'][2], 'disagreements':{}}
        for name in ('integer','hybrid','legacy_float'):
            cert = out[name][0]; labels = out[name][2 if name=='legacy_float' else 1]
            row['disagreements'][name] = {'decisions':int(np.sum(cert!=a)), 'labels':int(np.sum(labels!=b)), 'false_certificates':int(np.sum(cert & (~a | (labels!=b))))}
        results.append(row)
        print(f"delta={delta:.2f}: {int(a.sum())}/{len(test)} certified; {row['hybrid_diagnostics']}; {row['disagreements']}")
    src = Path(bargcc.__file__).parent
    report = {'scope':'Stored fused binary64 embeddings and supplied ideal-fusion bounds only. No end-to-end floating-point fusion guarantee. Derived pixel views and synthetic scores/masks; one split, not independent research validation.', 'package_version':bargcc.__version__, 'python':platform.python_version(), 'numpy':np.__version__, 'sklearn':sklearn.__version__, 'seed':42, 'train_rows':len(train), 'heldout_rows':len(test), 'source_sha256':{n:hashlib.sha256((src/n).read_bytes()).hexdigest() for n in ('core.py','exact.py','exact_integer.py','hybrid.py','conservative_bounds.py')}, 'results':results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x',encoding='utf8') as f: json.dump(report,f,indent=2)
    if any(r['disagreements'][n]['decisions'] or r['disagreements'][n]['labels'] for r in results for n in ('integer','hybrid')):
        raise SystemExit('Exact path disagreement detected.')

if __name__=='__main__':
    main()
