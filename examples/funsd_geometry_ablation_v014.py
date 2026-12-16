# SPDX-FileCopyrightText: 2026 Debmalya Ray
# SPDX-License-Identifier: MIT

"""Exploratory FUNSD geometry ablation for BARG-CC 0.1.4.
Requires funsd_research_audit_v014.py beside this file, Pillow, and bargcc.
Official document split; no labels in fitting; no test-driven model selection.
Coverage is computed from the existing analytic bound, not a new sampled audit.
"""
import argparse
import json
import platform
from pathlib import Path

import numpy as np
import sklearn
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from bargcc import (__version__, fuse_blocks, block_perturbation_bound,
                    centroid_assignment_certificate)
from funsd_research_audit_v014 import read_split, normalize, metrics, sha, VIEWS, provenance, require_release


def evaluate(views, mask, scores, train, test, y, seed, balanced, strength, radii=()):
    floor = .1 if strength else None
    ztr, _, _ = fuse_blocks([v[train] for v in views], mask[train], scores[train],
                            kappa=strength, rho=floor, dimension_balance=balanced)
    xt = [v[test] for v in views]
    mt = mask[test]
    zte, _, _ = fuse_blocks(xt, mt, scores[test], kappa=strength, rho=floor,
                            dimension_balance=balanced)
    model = KMeans(n_clusters=4, random_state=seed, n_init=10).fit(ztr)
    _, gaps, pred = centroid_assignment_certificate(zte, model.cluster_centers_, 0.)
    out = metrics(y[test], pred)
    out['cluster_counts'] = np.bincount(pred, minlength=4).tolist()
    if radii:
        counts = mt.sum(axis=1)
        norms = np.column_stack([np.linalg.norm(v, axis=1) /
                                 (np.sqrt(v.shape[1]) if balanced else 1.) for v in xt])
        R = np.max(np.where(mt, norms, 0.), axis=1)
        out['coverage'] = []
        for delta in radii:
            eps = np.array([block_perturbation_bound(r, int(m), strength, delta)
                            for r,m in zip(R,counts)])
            ok = gaps > 2*eps
            strata = []
            for m in (1,2,3):
                ix = counts == m
                strata.append({'available_views':m,'rows':int(ix.sum()),
                               'certified_rows':int(ok[ix].sum()),
                               'coverage':float(ok[ix].mean()) if ix.any() else None,
                               'mean_gap':float(gaps[ix].mean()) if ix.any() else None,
                               'mean_bound':float(eps[ix].mean()) if ix.any() else None})
            out['coverage'].append({'radius':delta,'coverage':float(ok.mean()),
                                    'certified_rows':int(ok.sum()),'strata':strata})
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',type=Path,required=True)
    p.add_argument('--archive',type=Path)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seeds',nargs='+',type=int,default=[11,23,42,47,59])
    p.add_argument('--missing-rates',nargs='+',type=float,default=[0,.2,.4])
    p.add_argument('--radii',nargs='+',type=float,default=[0,.05,.1,.2])
    a=p.parse_args()
    require_release(p)
    if a.output.exists(): p.error('Output exists; use a new name to preserve evidence')
    if len(set(a.seeds))!=len(a.seeds) or any(s<0 or s>=2**32 for s in a.seeds): p.error('Use unique nonnegative 32-bit seeds')
    for seq in (a.missing_rates,a.radii):
        if len(set(seq))!=len(seq) or any(not np.isfinite(v) or not 0<=v<=1 for v in seq): p.error('Rates and radii must be unique in [0,1]')
    root=a.data_dir
    if not (root/'training_data').is_dir() and (root/'dataset'/'training_data').is_dir(): root=root/'dataset'
    tr,ht,st,it=read_split(root,'training_data',149)
    te,he,se,ie=read_split(root,'testing_data',50)
    if it&ie or not tr or not te: raise ValueError('Invalid document split')
    rows=tr+te; n=len(rows); train=np.arange(len(tr)); test=np.arange(len(tr),n)
    y=np.array([r[3] for r in rows]); texts=[r[0] for r in rows]
    tf=TfidfVectorizer(analyzer='char',ngram_range=(2,4),min_df=2,max_features=10000,sublinear_tf=True).fit(texts[:len(tr)])
    X=tf.transform(texts); d=min(64,X.shape[1]-1,len(tr)-1)
    if d<1: raise ValueError('Insufficient text vocabulary')
    svd=TruncatedSVD(n_components=d,random_state=0).fit(X[train])
    raw=[svd.transform(X),np.array([r[1] for r in rows]),np.array([r[2] for r in rows])]
    clean=[normalize(StandardScaler().fit(v[train]).transform(v)) for v in raw]
    print(f'Loaded {len(tr)} training and {len(te)} held-out entities',flush=True)
    runs=[]
    for seed in a.seeds:
        rng=np.random.default_rng(seed)
        severity=rng.choice([0.,.25,.5,.75],size=(n,3)); scores=1.-severity
        degraded=[normalize((1-severity[:,j,None])*v+severity[:,j,None]*normalize(rng.normal(size=v.shape))) for j,v in enumerate(clean)]
        shuffled=np.column_stack([np.r_[rng.permutation(scores[train,j]),rng.permutation(scores[test,j])] for j in range(3)])
        uniforms=rng.random((n,3)); repair=rng.integers(0,3,size=n)
        for rate in sorted(a.missing_rates):
            mask=uniforms>=rate; empty=np.flatnonzero(~mask.any(axis=1)); mask[empty,repair[empty]]=True
            for balanced in (False,True):
                for condition,views,quality in [('clean',clean,np.ones_like(scores)),('corrupted',degraded,scores)]:
                    result={'uniform':evaluate(views,mask,quality,train,test,y,seed,balanced,0.)}
                    if condition=='corrupted':
                        result['gated']=evaluate(views,mask,quality,train,test,y,seed,balanced,.7,sorted(a.radii))
                        result['shuffled_scores']=evaluate(views,mask,shuffled,train,test,y,seed,balanced,.7)
                    runs.append({'seed':seed,'missing_rate':rate,'realized_missing_test':float((~mask[test]).mean()),
                                 'dimension_balance':balanced,'condition':condition,'metrics':result})
            print(f'Completed seed {seed}, missing rate {rate:.0%}',flush=True)
    summary=[]
    for rate in sorted(a.missing_rates):
        for balanced in (False,True):
            for condition in ('clean','corrupted'):
                group=[r for r in runs if r['missing_rate']==rate and r['dimension_balance']==balanced and r['condition']==condition]
                means={m:{k:float(np.mean([r['metrics'][m][k] for r in group])) for k in ('ari','nmi')} for m in group[0]['metrics']}
                entry={'missing_rate':rate,'dimension_balance':balanced,'condition':condition,'metrics':means}
                if condition=='corrupted':
                    entry['coverage']=[]
                    for i,delta in enumerate(sorted(a.radii)):
                        audits=[r['metrics']['gated']['coverage'][i] for r in group]
                        strata=[]
                        for m in range(3):
                            items=[r['strata'][m] for r in audits]; count=sum(r['rows'] for r in items); cert=sum(r['certified_rows'] for r in items)
                            strata.append({'available_views':m+1,'row_occurrences':count,'certified_occurrences':cert,'pooled_coverage':cert/count if count else None})
                        entry['coverage'].append({'radius':delta,'mean_coverage':float(np.mean([r['coverage'] for r in audits])),'strata':strata})
                summary.append(entry)
    result={'software_version':__version__,'provenance':provenance(__file__),'environment':{'python':platform.python_version(),'numpy':np.__version__,'sklearn':sklearn.__version__},
            'dataset':{'training_entities':len(tr),'testing_entities':len(te),'invalid_boxes':[st,se],'archive_sha256':sha(a.archive) if a.archive else None,'file_sha256':{**ht,**he},'view_widths':dict(zip(VIEWS,[v.shape[1] for v in clean]))},
            'protocol':{'seeds':a.seeds,'missing_rates':a.missing_rates,'radii':a.radii,'kappa':.7,'rho':.1,'original_driver_sha256':sha(Path(__file__).with_name('funsd_research_audit_v014.py')),'scope':'Exploratory post-result ablation; official document split; clean uniform reference; identical corruption and masks across paired settings; no new perturbation draws; singleton-aware analytic bound; zero for exactly one available view; fixed mask/features/centroids; no outward rounding; no test-driven selection.'},'summary':summary,'runs':runs}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(summary,indent=2))

if __name__=='__main__': main()
