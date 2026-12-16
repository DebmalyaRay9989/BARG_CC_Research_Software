# SPDX-FileCopyrightText: 2026 Debmalya Ray
# SPDX-License-Identifier: MIT

"""Matched fixed-centroid comparison; external-library adapters, not full competitor packages."""
import argparse
import hashlib
import importlib
import importlib.metadata as md
import json
import platform
import statistics
import time
from pathlib import Path
import numpy as np
import scipy
from scipy.spatial.distance import cdist
import sympy
from sympy import Rational

EXPECTED = {'exact':'7f2716c9f850e5b0baa4e1cc3a807b81ea5765a1',
            'exact_integer':'e3ee10bbd0ec5b6d441e4dc4e73e8160aa342999',
            'hybrid':'1c697a9ab5d68417c6b3281d51841b24881270e5'}

def exact_reference(x, c, e):
    # Convert the stored binary64 values exactly, not their printed decimals.
    def q(v):
        return Rational(*float(v).as_integer_ratio())
    cq = [[q(v) for v in row] for row in c]
    ok, labels = [], []
    for row, radius in zip(x, e):
        p = [q(v) for v in row]
        ds = sorted((sum((a-b)**2 for a,b in zip(p, center)), j)
                    for j,center in enumerate(cq))
        (a,j),(b,_) = ds[:2]
        r = q(radius)
        z = b-a-4*r*r
        # sqrt(b)-sqrt(a)>2r iff z>0 and z^2>16*r^2*a.
        ok.append(bool(z>0 and z*z>16*r*r*a)); labels.append(j)
    return np.array(ok, dtype=bool), np.array(labels, dtype=np.intp)

def scipy_adapter(x,c,e):
    with np.errstate(all='ignore'):
        ds = cdist(x,c,metric='euclidean')
        valid = np.isfinite(ds).all(axis=1) & np.isfinite(2*e)
        idx = np.argmin(ds,axis=1)
        top = np.partition(ds,1,axis=1)[:,:2]
        ok = valid & ((top[:,1]-top[:,0])>2*e)
    return ok,idx,valid

def cases(n,seed):
    rng=np.random.default_rng(seed)
    for d,k in [(4,3),(24,5)]:
        c=rng.normal(size=(k,d)); x=rng.normal(size=(n,d)); e=rng.uniform(0,.6,size=n)
        yield f'ordinary_d{d}_k{k}',x,c,e
        for scale in (1e-200,1e200):
            yield f'scaled_{scale:g}_d{d}_k{k}',x*scale,c*scale,e*scale
    # Exact ties, subnormal displacements, and strict threshold neighbors.
    c=np.array([[-1.],[1.],[4.]])
    x=np.resize([0.,np.nextafter(0.,1.),np.nextafter(0.,-1.),-.75,.75],n).reshape(-1,1)
    yield 'near_ties',x,c,np.zeros(n)
    c=np.array([[0.],[4.],[10.]])
    e=np.resize([np.nextafter(1.,0.),1.,np.nextafter(1.,2.)],n)
    yield 'strict_threshold',np.ones((n,1)),c,e

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--rows',type=int,default=128)
    p.add_argument('--repeats',type=int,default=5)
    p.add_argument('--snapshot',action='store_true',help='Test-only: use tag-verified modules on PYTHONPATH')
    a=p.parse_args()
    if a.rows<3 or a.repeats<1: p.error('rows >=3 and repeats >=1 required')
    if a.output.exists(): p.error('output exists; choose a new filename')
    if not a.snapshot and md.version('bargcc')!='0.1.6.post1': raise RuntimeError('Install bargcc==0.1.6.post1')
    mods={m:importlib.import_module('bargcc.'+m) for m in EXPECTED}
    for m,mod in mods.items():
        raw=Path(mod.__file__).read_bytes(); lf=raw.replace(b'\r\n',b'\n')
        blob=hashlib.sha1(b'blob '+str(len(lf)).encode()+b'\0'+lf).hexdigest()
        if blob!=EXPECTED[m] or raw not in (lf,lf.replace(b'\n',b'\r\n')): raise RuntimeError(f'Source mismatch: {m}')
    fs={'sympy_rational':exact_reference,'scipy_float':scipy_adapter,
        'bargcc_rational':mods['exact'].exact_centroid_assignment_certificate,
        'bargcc_integer':mods['exact_integer'].exact_integer_centroid_assignment_certificate,
        'bargcc_hybrid':mods['hybrid'].hybrid_centroid_assignment_certificate}
    results=[]
    for name,x,c,e in cases(a.rows,20261210):
        ref,lab=exact_reference(x,c,e)
        records={}
        # Warmup each method on the same input, then rotate timing order.
        for fn in fs.values(): fn(x,c,e)
        for rep in range(a.repeats):
            keys=list(fs); keys=keys[rep%len(keys):]+keys[:rep%len(keys)]
            for key in keys:
                start=time.perf_counter_ns(); out=fs[key](x,c,e); elapsed=(time.perf_counter_ns()-start)/1e6
                pred,idx=out[:2]; valid=out[2] if key=='scipy_float' else np.ones(len(x),dtype=bool)
                metrics=dict(abstained=int((~valid).sum()), false_certifications=int((valid&pred&(~ref|(idx!=lab))).sum()),
                             missed_certifications=int((valid&~pred&ref).sum()), label_disagreements=int((valid&(idx!=lab)).sum()),
                             decision_disagreements=int((valid&(pred!=ref)).sum()))
                if key!='scipy_float' and any(metrics.values()): raise AssertionError((name,key,metrics))
                rec=records.setdefault(key,dict(**metrics,raw_ms=[]))
                if any(rec[k]!=v for k,v in metrics.items()): raise AssertionError('Non-deterministic results')
                rec['raw_ms'].append(elapsed)
        for rec in records.values(): rec['median_ms']=statistics.median(rec['raw_ms'])
        diag=mods['hybrid'].hybrid_centroid_assignment_certificate(x,c,e,return_diagnostics=True)[2]
        results.append(dict(case=name,n=len(x),d=x.shape[1],k=len(c),reference_certified=int(ref.sum()),hybrid_diagnostics=diag,methods=records))
        print(f'PASS exact agreement: {name}; SciPy metrics: '+str({k:v for k,v in records['scipy_float'].items() if k not in ('raw_ms','median_ms')}),flush=True)
    report=dict(mode='verified source snapshot' if a.snapshot else 'installed pinned distribution',tag='v0.1.6.post1',module_git_blob_sha1=EXPECTED,seed=20261210,repeats=a.repeats,python=platform.python_version(),platform=platform.platform(),processor=platform.processor(),numpy=np.__version__,scipy=scipy.__version__,sympy=sympy.__version__,scope='Synthetic fixed-centroid task. External library adapters written for this benchmark, not independently published certification algorithms. SciPy uses ordinary floating point, not exact guarantees. Timing host-specific; no end-to-end clustering comparison.',results=results)
    with a.output.open('x',encoding='utf-8') as f: json.dump(report,f,indent=2,allow_nan=False)
    print(f'PASS: {len(results)} configurations, {sum(r["n"] for r in results)} rows, exact methods agree with SymPy reference.')
if __name__=='__main__': main()
