# SPDX-FileCopyrightText: 2026 Debmalya Ray
# SPDX-License-Identifier: MIT

"""FUNSD entity clustering with BARG-CC 0.1.4; controlled corruption, not measured OCR reliability.
Uses official document split. Review before scientific use. Requires Pillow.
"""
import argparse
import bargcc
import importlib.metadata
import inspect
from bargcc.core import block_perturbation_bound
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import sklearn
from PIL import Image, __version__ as pillow_version
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.preprocessing import StandardScaler
from bargcc import __version__, fuse_blocks
from bargcc.audit import audit_partition

VIEWS = ('text', 'layout', 'visual')
LABELS = ('header', 'question', 'answer', 'other')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def provenance(driver):
    """Record installed Python source bytes and executed driver hashes."""
    pkg = Path(bargcc.__file__).resolve().parent
    return {
        'distribution_version': importlib.metadata.version('bargcc'),
        'package_source_sha256': {
            p.relative_to(pkg).as_posix(): sha(p)
            for p in sorted(pkg.rglob('*.py'))
        },
        'driver_sha256': sha(Path(driver).resolve()),
        'shared_audit_driver_sha256': sha(Path(__file__).resolve()),
        'singleton_bound_probe': block_perturbation_bound(1., 1, .7, .2),
        'bound_source_sha256': hashlib.sha256(inspect.getsource(block_perturbation_bound).encode('utf-8')).hexdigest(),
    }


def require_release(parser):
    if __version__ != '0.1.4' or importlib.metadata.version('bargcc') != '0.1.4':
        parser.error('Requires BARG-CC 0.1.4')
    if block_perturbation_bound(1., 1, .7, .2) != 0.:
        parser.error('Singleton-aware bound is not active')


def read_split(root, split, expected):
    folder = root / split
    annotations = sorted(p for p in (folder / 'annotations').glob('*.json') if not p.name.startswith('._'))
    images = {p.stem: p for p in (folder / 'images').glob('*.png') if not p.name.startswith('._')}
    if len(annotations) != expected or len(images) != expected or set(p.stem for p in annotations) != set(images):
        raise ValueError(f'{split}: expected {expected} matching JSON/PNG pairs')
    records, hashes, skipped = [], {}, 0
    for path in annotations:
        ip = images[path.stem]
        for f in (path, ip):
            hashes[f.relative_to(root).as_posix()] = sha(f)
        with Image.open(ip) as im:
            gray = im.convert('L')
            w, h = gray.size
            for ent in json.loads(path.read_text(encoding='utf-8-sig'))['form']:
                x0, y0, x1, y1 = map(int, ent['box'])
                x0, x1 = max(0, min(w, x0)), max(0, min(w, x1))
                y0, y1 = max(0, min(h, y0)), max(0, min(h, y1))
                if x1 <= x0 or y1 <= y0:
                    skipped += 1
                    continue
                if ent['label'] not in LABELS:
                    raise ValueError(f'Unexpected entity label in {path}')
                layout = [x0/w, y0/h, x1/w, y1/h, (x1-x0)/w, (y1-y0)/h,
                          (x0+x1)/(2*w), (y0+y1)/(2*h), (x1-x0)*(y1-y0)/(w*h)]
                crop = gray.crop((x0, y0, x1, y1)).resize((12, 8), Image.Resampling.BILINEAR)
                visual = np.asarray(crop, dtype=float).ravel()/255.
                records.append((str(ent['text']), layout, visual, LABELS.index(ent['label'])))
    return records, hashes, skipped, set(images)


def normalize(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1.)


def metrics(y, pred):
    return {'ari': float(adjusted_rand_score(y, pred)), 'nmi': float(normalized_mutual_info_score(y, pred))}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', required=True, type=Path)
    p.add_argument('--archive', type=Path, help='Optional original ZIP for SHA-256 provenance')
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--seeds', nargs='+', type=int, default=[11,23,42,47,59])
    p.add_argument('--missing-rates', nargs='+', type=float, default=[0,.2,.4])
    p.add_argument('--radii', nargs='+', type=float, default=[0,.05,.1,.2])
    p.add_argument('--draws', type=int, default=20)
    a = p.parse_args()
    require_release(p)
    if a.output.exists(): p.error('Output exists; choose a new filename')
    if len(set(a.seeds)) != len(a.seeds) or any(s < 0 or s >= 2**32 for s in a.seeds): p.error('Use unique seeds in [0, 2**32)')
    for name, seq in [('missing rates',a.missing_rates),('radii',a.radii)]:
        if len(set(seq)) != len(seq) or any(not np.isfinite(v) or not 0 <= v <= 1 for v in seq): p.error(f'Use unique finite {name} in [0,1]')
    if a.draws < 1: p.error('draws must be positive')
    root = a.data_dir
    if not (root/'training_data').is_dir() and (root/'dataset'/'training_data').is_dir(): root = root/'dataset'
    tr, ht, skiptr, ids_tr = read_split(root, 'training_data',149)
    te, he, skipte, ids_te = read_split(root, 'testing_data',50)
    if ids_tr & ids_te: raise ValueError('Overlapping document IDs')
    if not tr or not te: raise ValueError('Empty split')
    rows = tr + te
    n = len(rows)
    train, test = np.arange(len(tr)), np.arange(len(tr),n)
    texts = [r[0] for r in rows]
    y = np.array([r[3] for r in rows])
    # No class labels or test observations are used to fit preprocessing.
    tfidf = TfidfVectorizer(analyzer='char', ngram_range=(2,4), min_df=2, max_features=10000, sublinear_tf=True)
    tfidf.fit(texts[:len(tr)])
    X = tfidf.transform(texts)
    d = min(64, X.shape[1]-1, len(tr)-1)
    if d < 1: raise ValueError('Insufficient text vocabulary')
    svd = TruncatedSVD(n_components=d, random_state=0).fit(X[train])
    raw = [svd.transform(X), np.array([r[1] for r in rows]), np.array([r[2] for r in rows])]
    clean = [normalize(StandardScaler().fit(v[train]).transform(v)) for v in raw]
    print(f'Loaded {len(tr)} training and {len(te)} held-out entities; skipped invalid boxes: {skiptr}/{skipte}', flush=True)
    runs = []
    start = time.perf_counter()
    for seed in a.seeds:
        rng = np.random.default_rng(seed)
        severity = rng.choice([0.,.25,.5,.75], size=(n,3))
        # Known intervention intensity, not naturally measured quality or OCR confidence.
        scores = 1.-severity
        degraded = [normalize((1-severity[:,j,None])*v + severity[:,j,None]*normalize(rng.normal(size=v.shape))) for j,v in enumerate(clean)]
        permuted = np.column_stack([np.r_[rng.permutation(scores[train,j]),rng.permutation(scores[test,j])] for j in range(3)])
        uniforms = rng.random((n,3))
        repair = rng.integers(0,3,size=n)
        for rate in sorted(a.missing_rates):
            mask = uniforms >= rate
            empty = np.flatnonzero(~mask.any(axis=1))
            mask[empty,repair[empty]] = True
            run = audit_partition(degraded,mask,scores,train,test,n_clusters=4,kappa=.7,rho=.1,
                                  radii=a.radii,draws=a.draws,seed=seed,labels=y,dimension_balance=False)
            # Negative control: same corruptions, masks and model settings; shuffled scores within each split.
            ztr,_,_ = fuse_blocks([v[train] for v in degraded],mask[train],permuted[train],kappa=.7,rho=.1)
            zte,_,_ = fuse_blocks([v[test] for v in degraded],mask[test],permuted[test],kappa=.7,rho=.1)
            model = KMeans(n_clusters=4,random_state=seed,n_init=10).fit(ztr)
            run['metrics']['shuffled_scores'] = metrics(y[test],model.predict(zte))
            # Single-view comparisons use only rows where that view is available; denominators differ.
            singles = {}
            for j,v in enumerate(degraded):
                tj, ej = train[mask[train,j]], test[mask[test,j]]
                entry = {'train_rows':len(tj),'heldout_rows':len(ej)}
                if len(tj)>=4 and len(ej)>=2:
                    model = KMeans(n_clusters=4,random_state=seed,n_init=10).fit(v[tj])
                    entry.update(metrics(y[ej],model.predict(v[ej])))
                singles[VIEWS[j]]=entry
            run.update(missing_rate=rate, realized_missing_train=float((~mask[train]).mean()),
                       realized_missing_test=float((~mask[test]).mean()), repaired_empty_rows=len(empty),single_view_available_only=singles)
            runs.append(run)
            print(f'Completed seed {seed}, missing rate {rate:.0%}', flush=True)
    summary=[]
    for rate in sorted(a.missing_rates):
        group=[r for r in runs if r['missing_rate']==rate]
        means={m:{k:float(np.mean([r['metrics'][m][k] for r in group])) for k in ('ari','nmi')} for m in ('uniform','gated','shuffled_scores')}
        audits=[]
        for i,delta in enumerate(sorted(a.radii)):
            items=[r['audits'][i] for r in group]
            audits.append({'score_error':delta,'mean_coverage':float(np.mean([x['coverage'] for x in items])),
                          'min_coverage':min(x['coverage'] for x in items),'max_coverage':max(x['coverage'] for x in items),
                          **{k:sum(x[k] for x in items) for k in ('sampled_checks','observed_bound_violations','certified_label_changes')}})
        summary.append({'missing_rate':rate,'metrics':means,'audits':audits})
    totals={k:sum(x[k] for g in summary for x in g['audits']) for k in ('sampled_checks','observed_bound_violations','certified_label_changes')}
    result={'dataset':{'name':'FUNSD','url':'https://guillaumejaume.github.io/FUNSD/','archive_sha256':sha(a.archive) if a.archive else None,
                       'file_sha256':{**ht,**he},'training_documents':149,'testing_documents':50,
                       'training_entities':len(tr),'testing_entities':len(te),'skipped_invalid_boxes':[skiptr,skipte],
                       'view_widths':dict(zip(VIEWS,[v.shape[1] for v in clean]))},
            'protocol':{'split':'official document split; labels only for evaluation; four clusters specified a priori',
                        'features':'char TF-IDF + SVD, normalized bounding-box geometry, resized grayscale crop; training-fitted standardization and row norm cap',
                        'corruption':'independent per entity/view severity in {0,.25,.5,.75}; convex mixing with Gaussian noise capped to unit norm; final row norm cap',
                        'scores':'1 - known synthetic corruption severity; not measured natural reliability',
                        'missingness':'simulated independent missingness, empty rows repaired; nested initial masks across rates',
                        'seeds':a.seeds,'missing_rates':a.missing_rates,'radii':a.radii,'draws':a.draws,'kappa':.7,'rho':.1,
                        'single_views':'available-only subsets, not directly comparable to all-row fusion metrics',
                        'scope':'fixed degraded features, masks and fitted centroids within each audit; singleton-aware bound; no outward rounding'},
            'software_version':__version__,'provenance':provenance(__file__),'environment':{'python':platform.python_version(),'numpy':np.__version__,'sklearn':sklearn.__version__,'pillow':pillow_version,'platform':platform.platform()},
            'audit_wall_seconds':time.perf_counter()-start,'summary':summary,'totals':totals,'runs':runs}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps({'totals':totals,'summary':summary},indent=2))
    if totals['observed_bound_violations'] or totals['certified_label_changes']:
        raise SystemExit('Audit discrepancy: inspect saved JSON; no success claimed.')

if __name__=='__main__':
    main()
