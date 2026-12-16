# SPDX-FileCopyrightText: 2026 Debmalya Ray
# SPDX-License-Identifier: MIT

"""Reproducible stress and fallback-cost audit for BARG-CC exact APIs.
Synthetic cases; not estimates of errors in real datasets. No file overwrite.
Run from a reviewed repository or installed release; hashes identify actual modules.
"""
import argparse
from fractions import Fraction
import hashlib
import importlib
import json
import platform
from pathlib import Path
import statistics
import time
import numpy as np
from bargcc.exact import exact_centroid_assignment_certificate as rational
from bargcc.exact_integer import exact_integer_centroid_assignment_certificate as integer
from bargcc.hybrid import hybrid_centroid_assignment_certificate as hybrid


def direct_1d(x, c, e):
    centers = [Fraction(float(v)) for v in c[:, 0]]
    labels, flags = [], []
    for row, bound in zip(x, e):
        distances = sorted((abs(Fraction(float(row[0]))-v), j)
                           for j, v in enumerate(centers))
        flags.append(distances[1][0]-distances[0][0] > 2*Fraction(float(bound)))
        labels.append(distances[0][1])
    return np.array(flags), np.array(labels)


def compare(x, c, e, name, direct=False):
    r = rational(x, c, e)
    i = integer(x, c, e)
    h = hybrid(x, c, e, return_diagnostics=True)
    f = hybrid(x, c, e, use_filter=False)
    def diff(a, b):
        return dict(certificates=int(np.count_nonzero(a[0]!=b[0])),
                    labels=int(np.count_nonzero(a[1]!=b[1])))
    comparisons = {'integer_vs_rational': diff(i,r), 'hybrid_vs_rational': diff(h,r),
                   'exact_only_vs_rational':diff(f,r)}
    if direct:
        comparisons['rational_vs_direct_1d'] = diff(r,direct_1d(x,c,e))
    return dict(name=name, rows=len(x), certified=int(r[0].sum()),
                comparisons=comparisons, **h[2])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',required=True,type=Path)
    a=p.parse_args()
    if a.output.exists(): p.error('Output exists')
    rng=np.random.default_rng(20261208)
    cases=[]
    for exponent in (-1000,-500,0,500,1000):
        s=2.**exponent
        x0=rng.integers(1,256,100).astype(float)*s/1024
        e0=s/2-x0
        x=np.repeat(x0,3).reshape(-1,1)
        e=np.stack((np.nextafter(e0,0),e0,np.nextafter(e0,np.inf)),axis=1).ravel()
        c=np.array([[0.],[s],[2*s]])
        cases.append(compare(x,c,e,f'1d_boundary_2^{exponent}',True))
    # Duplicate centroids and midpoint ties, including subnormal coordinates.
    for s in (np.nextafter(0.,1.),1.,2.**1000):
        x=np.array([[0.],[s],[s/2]])
        c=np.array([[0.],[0.],[s],[s]])
        cases.append(compare(x,c,np.zeros(len(x)),f'ties_{s.hex()}',True))
    c=np.array([[-np.finfo(float).max],[0.],[np.finfo(float).max]])
    x=np.array([[np.finfo(float).max],[-np.finfo(float).max],[0.]])
    cases.append(compare(x,c,np.full(3,np.finfo(float).max),'overflow_threshold_and_distance',True))
    for d in (2,9,24):
        c=rng.normal(size=(4,d)); points=rng.normal(size=(100,d))
        ds=np.sort(np.hypot.reduce(points[:,None,:]-c[None,:,:],axis=2),axis=1)
        e0=(ds[:,1]-ds[:,0])/2
        e=np.stack((np.nextafter(e0,0),e0,np.nextafter(e0,np.inf)),axis=1).ravel()
        cases.append(compare(np.repeat(points,3,axis=0),c,e,f'{d}d_near_boundary'))
    timings=[]
    c=np.zeros((4,24)); c[:,0]=np.arange(4.)
    x=np.zeros((512,24)); x[:,0]=.125
    for share in (0,.25,1):
        e=np.full(len(x),.03125); e[:int(share*len(x))]=.375
        record=compare(x,c,e,f'controlled_fallback_{share}')
        times={'integer':[],'hybrid':[]}
        for f in (integer,hybrid): f(x,c,e)
        for rep in range(7):
            methods=[('integer',integer),('hybrid',hybrid)]
            if rep%2: methods.reverse()
            for name,fn in methods:
                start=time.perf_counter(); fn(x,c,e)
                times[name].append((time.perf_counter()-start)*1000)
        record.update(raw_ms=times,integer_ms=statistics.median(times['integer']),hybrid_ms=statistics.median(times['hybrid']))
        timings.append(record)
    hashes={m:hashlib.sha256(Path(importlib.import_module(m).__file__).read_bytes()).hexdigest() for m in ['bargcc.exact','bargcc.exact_integer','bargcc.hybrid']}
    report=dict(seed=20261208,python=platform.python_version(),numpy=np.__version__,platform=platform.platform(),source_sha256=hashes,driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),stress_cases=cases,timing_cases=timings,scope='Synthetic stress cases; comparisons use shared predicate except direct 1D rational distances. Not independent dataset trials or a proof.')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x',encoding='utf8') as f:json.dump(report,f,indent=2)
    for r in cases+timings:print(r['name'],r['rows'],r['exact_rows'],r['comparisons'])
    if any(any(v for d in r['comparisons'].values() for v in d.values()) for r in cases+timings):raise SystemExit(1)

if __name__=='__main__':main()
