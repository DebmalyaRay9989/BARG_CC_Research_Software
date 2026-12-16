# SPDX-FileCopyrightText: 2026 Debmalya Ray
# SPDX-License-Identifier: MIT

"""Deterministic synthetic audit; not a real-data benchmark or performance test."""
import argparse
import json
from pathlib import Path
import platform
import numpy as np
from bargcc.voronoi import exact_voronoi_centroid_assignment_certificate as certify
from voronoi_reference import reference


def run():
    rng = np.random.default_rng(20261212)
    cohorts = []
    for d,k in [(1,2),(2,3),(4,5),(8,10),(16,20)]:
        c = rng.integers(-64,65,(k,d))/8
        x = rng.integers(-64,65,(160,d))/8
        e = rng.integers(0,65,160)/16
        cohorts.append((f'd{d}_k{k}',x,c,e))
    x = np.tile([[-.5,10.]],(5,1))
    c = np.array([[-1.,0.],[1.,0.]])
    e = np.array([0.,.1,np.nextafter(.5,0),.5,np.nextafter(.5,1)])
    cohorts.append(('analytic_boundary',x,c,e))
    records = []
    for name,x,c,e in cohorts:
        ok,y = certify(x,c,e)
        ref = [reference(p,c,r) for p,r in zip(x,e)]
        records.append(dict(cohort=name,instances=len(x),gap_certified=sum(v[2] for v in ref),
            voronoi_certified=int(ok.sum()),additional=sum(bool(o) and not v[2] for o,v in zip(ok,ref)),
            lost=sum(not bool(o) and v[2] for o,v in zip(ok,ref)),
            disagreements=sum(bool(o)!=v[0] or int(j)!=v[1] for o,j,v in zip(ok,y,ref))))
    totals = {k:sum(r[k] for r in records) for k in records[0] if k!='cohort'}
    assert totals['disagreements']==totals['lost']==0
    return dict(scope='synthetic demonstration only; legacy predicate evaluated by Fraction, not installed legacy API',
        seed=20261212,python=platform.python_version(),numpy=np.__version__,cohorts=records,totals=totals)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--output',type=Path); args=p.parse_args()
    data=json.dumps(run(),indent=2)
    print(data)
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(data+'\n',encoding='utf-8')
