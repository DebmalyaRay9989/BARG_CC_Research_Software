# SPDX-FileCopyrightText: 2026 Debmalya Ray
# SPDX-License-Identifier: MIT

"""FUNSD conditional numerical audit, preserving v0.1.4 preprocessing.
Synthetic corruption and availability; no end-to-end fusion-rounding guarantee.
"""
import argparse, hashlib, json, platform, time
from pathlib import Path
import numpy as np
import sklearn
from PIL import Image, __version__ as pillow_version
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
import bargcc
from bargcc.core import fuse_blocks, centroid_assignment_certificate
from bargcc.exact import exact_centroid_assignment_certificate
from bargcc.exact_integer import exact_integer_centroid_assignment_certificate
from bargcc.hybrid import hybrid_centroid_assignment_certificate
from bargcc.conservative_bounds import conservative_view_norm, conservative_block_perturbation_bound
VIEWS = ('text', 'layout', 'visual')
LABELS = ('header', 'question', 'answer', 'other')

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
    p.add_argument('--data-dir', type=Path, required=True)
    p.add_argument('--archive', type=Path)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--seeds', nargs='+', type=int, default=[11,23,42,47,59])
    p.add_argument('--missing-rates', nargs='+', type=float, default=[0,.2,.4])
    p.add_argument('--radii', nargs='+', type=float, default=[0,.05,.1,.2])
    p.add_argument('--rational-rows', type=int, default=8)
    a = p.parse_args()
    if a.output.exists(): p.error('Output exists; choose a new filename')
    if len(set(a.seeds)) != len(a.seeds) or any(s < 0 or s >= 2**32 for s in a.seeds): p.error('Use unique seeds in [0, 2**32)')
    for name, seq in [('missing rates',a.missing_rates),('radii',a.radii)]:
        if len(set(seq)) != len(seq) or any(not np.isfinite(v) or not 0 <= v <= 1 for v in seq): p.error(f'Use unique finite {name} in [0,1]')
    if a.rational_rows < 1: p.error('rational-rows must be positive')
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
    if a.rational_rows > len(test): p.error('rational-rows exceeds test size')
    runs = []
    for seed in a.seeds:
        rng = np.random.default_rng(seed)
        severity = rng.choice([0.,.25,.5,.75], size=(n,3))
        scores = 1.-severity
        degraded = [normalize((1-severity[:,j,None])*v + severity[:,j,None]*normalize(rng.normal(size=v.shape))) for j,v in enumerate(clean)]
        # Match prior RNG consumption before constructing masks.
        _ = np.column_stack([np.r_[rng.permutation(scores[train,j]),rng.permutation(scores[test,j])] for j in range(3)])
        uniforms = rng.random((n,3))
        repair = rng.integers(0,3,size=n)
        view_norms = np.array([[conservative_view_norm(v[i]) for v in degraded] for i in test])
        subset = np.sort(np.random.default_rng(seed).choice(len(test), a.rational_rows, replace=False))
        for rate in sorted(a.missing_rates):
            mask = uniforms >= rate
            empty = np.flatnonzero(~mask.any(axis=1))
            mask[empty, repair[empty]] = True
            z, _, _ = fuse_blocks(degraded, mask, scores, kappa=.7, rho=.1)
            c = KMeans(n_clusters=4, n_init=10, random_state=seed).fit(z[train]).cluster_centers_
            norms = np.max(np.where(mask[test], view_norms, 0.), axis=1)
            counts = mask[test].sum(axis=1)
            for radius in sorted(a.radii):
                start = time.perf_counter()
                eps = np.array([conservative_block_perturbation_bound(float(r), int(m), .7, radius) for r,m in zip(norms,counts)])
                bound_time = time.perf_counter() - start
                integer, ti = timed(exact_integer_centroid_assignment_certificate,z[test],c,eps)
                hybrid, th = timed(hybrid_centroid_assignment_certificate,z[test],c,eps,return_diagnostics=True)
                fast, tf = timed(centroid_assignment_certificate,z[test],c,eps)
                rational, trt = timed(exact_centroid_assignment_certificate,z[test][subset],c,eps[subset])
                cert, idx = integer
                record = {'seed':seed,'missing_rate':rate,'radius':radius,'rows':len(test),'certified':int(cert.sum()),'coverage':float(cert.mean()),
                          'hybrid_diagnostics':hybrid[2],'hybrid_vs_integer':compare(integer,hybrid[:2]),
                          'float_vs_integer':compare(integer,(fast[0],fast[2])),
                          'integer_vs_rational_subset':compare(rational,(cert[subset],idx[subset])),
                          'rational_subset_rows':len(subset),'rational_subset_test_indices':test[subset].tolist(),
                          'metrics':metrics(y[test],idx),'runtime_seconds_single_call':{'integer':ti,'hybrid':th,'float':tf,'rational_subset':trt,'conservative_bounds':bound_time},
                          'available_view_strata':{str(m):{'rows':int((counts==m).sum()),'certified':int(cert[counts==m].sum())} for m in (1,2,3)}}
                runs.append(record)
                print(f'Seed {seed}, missing {rate:g}, radius {radius:g}: {cert.sum()}/{len(test)} certified; exact fallback {hybrid[2]["exact_rows"]}; hybrid comparisons {record["hybrid_vs_integer"]}', flush=True)
    src = Path(bargcc.__file__).resolve().parent
    report = {'scope':'Conditional decisions for stored binary64 fused features and conservative ideal-fusion displacement bounds; excludes fusion-rounding errors and naturally measured reliability. Prior use of official test split means this is exploratory, not independent validation.',
              'dataset':{'name':'FUNSD','archive_sha256':sha(a.archive) if a.archive else None,'file_sha256':{**ht,**he},'training_documents':149,'testing_documents':50,'training_entities':len(train),'testing_entities':len(test),'skipped_invalid_boxes':[skiptr,skipte],'view_widths':dict(zip(VIEWS,[v.shape[1] for v in clean]))},
              'protocol':{'seeds':a.seeds,'missing_rates':a.missing_rates,'radii':a.radii,'kappa':.7,'rho':.1,'features':'Prior character TF-IDF/SVD, layout, grayscale crop, training-fitted scaling; simulated corruption and missingness, fixed KMeans centroids; no perturbation draws in this audit.'},
              'environment':{'python':platform.python_version(),'numpy':np.__version__,'sklearn':sklearn.__version__,'pillow':pillow_version,'platform':platform.platform(),'package_version':bargcc.__version__},
              'source_sha256':{p.relative_to(src).as_posix():sha(p) for p in sorted(src.rglob('*.py'))},'script_sha256':sha(Path(__file__)), 'runs':runs}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x',encoding='utf8') as f: json.dump(report,f,indent=2,allow_nan=False)
    print('Evidence:',a.output)
    if any(any(r[k].values()) for r in runs for k in ('hybrid_vs_integer','integer_vs_rational_subset')): raise SystemExit('Exact-path discrepancy: inspect report.')
    print('Exact-path comparisons passed; ordinary floating-point discrepancies are recorded separately.')

if __name__ == '__main__': main()
