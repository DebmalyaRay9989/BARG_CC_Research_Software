# SPDX-FileCopyrightText: 2026 Debmalya Ray
# SPDX-License-Identifier: MIT

"""Validate manifest, complete case grid, stored row decisions and exact reference."""
import argparse,csv,hashlib,json,math
from pathlib import Path
from collections import defaultdict
import numpy as np
from Benchmark_BARG_CC_V36 import METHODS,RADII,FUSIONS,reference_distances,reference_decisions,sha,summarize
import benchmark_documents_v352 as parent

def require(ok,msg):
    if not ok: raise ValueError(msg)

def validate(root,smoke):
    manifest=json.loads((root/'SHA256SUMS.json').read_text());actual={str(p.relative_to(root)) for p in root.rglob('*') if p.is_file()}-{'SHA256SUMS.json'}
    require(set(manifest)==actual,'Manifest inventory mismatch')
    for p,h in manifest.items():require(sha(root/p)==h,'Hash mismatch: '+p)
    meta=json.loads((root/'metadata.json').read_text());require(meta['smoke']==smoke,'Wrong run type')
    seeds=parent.SEEDS[:1] if smoke else parent.SEEDS;scenarios=[s[0] for s in (parent.SCENARIOS[:2] if smoke else parent.SCENARIOS)];n=4 if smoke else 64
    cases={(s,t,m) for s in seeds for t in scenarios for m in FUSIONS};require(meta['cases']==len(cases) and meta['documents_per_case']==n and meta['row_radius_instances']==len(cases)*n*len(RADII) and meta['method_decisions']==len(cases)*n*len(RADII)*len(METHODS),'Metadata counts mismatch')
    require(meta['dataset']==('SYNTHETIC_SMOKE_ONLY' if smoke else '20newsgroups_all_categories'),'Wrong dataset')
    if not smoke:
        old=json.loads((root/'parent_metadata.json').read_text())
        for k in ('n_train','n_test','n_clusters','train_text_sha256','test_text_sha256','test_label_sha256'):require(meta[k]==old[k],'Parent metadata mismatch: '+k)
        replay=list(csv.DictReader((root/'parent_metric_replay.csv').open()));require(len(replay)==len(cases) and {(int(r['seed']),r['scenario'],r['fusion']) for r in replay}==cases,'Replay incomplete')
        for r in replay:
            for k in ('ari','nmi'): require(math.isclose(float(r[k])-float(r['parent_'+k]),float(r[k+'_difference']),abs_tol=1e-14),'Replay arithmetic mismatch')
    groups=defaultdict(list)
    for r in csv.DictReader((root/'row_decisions.csv').open()):groups[(int(r['seed']),r['scenario'],r['fusion'],r['radius'],r['method'])].append(r)
    expected={(*c,r,m) for c in cases for r in RADII for m in METHODS};require(set(groups)==expected,'Decision case grid mismatch')
    batch={}
    for r in csv.DictReader((root/'batch_comparisons.csv').open()):
        key=(int(r['seed']),r['scenario'],r['fusion'],r['radius'],r['method']);require(key not in batch,'Duplicate batch');batch[key]=r
    require(set(batch)==expected,'Batch grid mismatch')
    require({p.stem for p in (root/'inputs').glob('*.npz')}=={f'{s}_{t}_{m}' for s,t,m in cases},'Input inventory mismatch')
    sample={};checks=0
    for s,t,m in sorted(cases):
        with np.load(root/'inputs'/f'{s}_{t}_{m}.npz',allow_pickle=False) as z:
            x,c,e,ids,sel=z['embeddings'],z['centroids'],z['radii'],z['document_indices'],z['selected'];require(tuple(z['radius_names'])==RADII,'Radius names mismatch')
        require(x.shape==(n,8 if smoke else 128) and c.shape==(meta['n_clusters'],x.shape[1]) and e.shape==(len(RADII),n),'Shape mismatch')
        require(x.dtype==c.dtype==e.dtype==np.float64 and np.isfinite(x).all() and np.isfinite(c).all() and np.isfinite(e).all() and (e>=0).all(),'Invalid binary64 inputs')
        require(ids.shape==sel.shape==(n,) and len(set(ids))==n and np.all((ids>=0)&(ids<meta['n_test'])) and sel.sum()==n//2,'Invalid sample')
        rng=np.random.default_rng(s+10000); affected=np.sort(rng.choice(meta['n_test'],size=max(1,int(.30*meta['n_test'])),replace=False));unaffected=np.setdiff1d(np.arange(meta['n_test']),affected);rng=np.random.default_rng(s+36000);want=np.sort(np.concatenate([rng.choice(affected,n//2,replace=False),rng.choice(unaffected,n//2,replace=False)]))
        require(np.array_equal(ids,want) and np.array_equal(sel,np.isin(ids,affected)),'Sample protocol mismatch')
        require(np.all(e[0]==0) and np.all(e[1]==.02) and np.array_equal(e[2],np.maximum(0,np.nextafter(e[3],-np.inf))) and np.array_equal(e[4],np.nextafter(e[3],np.inf)),'Radius protocol mismatch')
        if (s,m) in sample: require(np.array_equal(sample[s,m],c),'Centroids not fixed across scenarios')
        else:sample[s,m]=c.copy()
        ref=reference_distances(x,c)
        for ri,radius in enumerate(RADII):
            truth,labels=reference_decisions(ref,e[ri])
            for method in METHODS:
                key=(s,t,m,radius,method);rr=groups[key];b=batch[key];require(len(rr)==n,'Row count mismatch')
                require([int(r['document_index']) for r in rr]==ids.tolist() and [int(r['selected']) for r in rr]==sel.astype(int).tolist(),'Row alignment mismatch')
                require(np.array_equal([float(r['epsilon']) for r in rr],e[ri]) and np.array_equal([int(r['reference_certified']) for r in rr],truth) and np.array_equal([int(r['reference_label']) for r in rr],labels),'Reference mismatch')
                raw=np.array([[int(r['valid']),int(r['certified']),int(r['label'])] for r in rr]);require(np.isin(raw[:,:2],[0,1]).all() and ((raw[:,2]>=0)&(raw[:,2]<len(c))).all(),'Invalid row decisions')
                v,p=raw[:,:2].T.astype(bool);j=raw[:,2];vals={'n':n,'reference_certified':truth.sum(),'certified':(v&p).sum(),'abstained':(~v).sum(),'false_certifications':(v&p&(~truth|(j!=labels))).sum(),'missed_certifications':(v&~p&truth).sum(),'label_disagreements':(v&(j!=labels)).sum(),'decision_disagreements':(v&(p!=truth)).sum()}
                require(all(int(b[k])==a for k,a in vals.items()),'Aggregate mismatch');require(math.isfinite(float(b['elapsed_ms'])) and float(b['elapsed_ms'])>=0,'Invalid timing')
                if method in METHODS[4:]:require(not any(vals[k] for k in ('abstained','false_certifications','missed_certifications','label_disagreements','decision_disagreements')),'Exact disagreement')
                if method=='bargcc_hybrid':require(int(b['interval_rows'])>=0 and int(b['exact_rows'])>=0 and int(b['interval_rows'])+int(b['exact_rows'])==n,'Invalid hybrid counts')
                checks+=n
    numerical=('n','reference_certified','certified','abstained','false_certifications','missed_certifications','label_disagreements','decision_disagreements')
    typed=[{**r,**{k:int(r[k]) for k in numerical},'elapsed_ms':float(r['elapsed_ms'])} for r in batch.values()]
    want=summarize(typed);got=list(csv.DictReader((root/'summary.csv').open()));require(len(want)==len(got),'Summary length mismatch')
    for a,b in zip(want,got):
        require(all(math.isclose(float(b[k]),v,rel_tol=1e-12,abs_tol=1e-12) if isinstance(v,(float,int)) else b[k]==v for k,v in a.items()),'Summary mismatch')
    print(f'PASS: {len(cases)} cases; {len(batch)} batches; {checks} method decisions checked; exact reference replayed.')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--smoke',action='store_true');a=p.parse_args();validate(a.root,a.smoke)
