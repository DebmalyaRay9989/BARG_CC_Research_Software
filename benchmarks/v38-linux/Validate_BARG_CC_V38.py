# SPDX-FileCopyrightText: 2026 Debmalya Ray
# SPDX-License-Identifier: MIT

"""Replay exact reference and validate complete trial coverage, summaries and input bytes."""
import argparse,csv,json,math,random
from pathlib import Path
import numpy as np
import Benchmark_BARG_CC_V38 as v
b=v.b

def read(p):
    with p.open(newline='',encoding='utf-8') as f:return list(csv.DictReader(f))

def validate(out,smoke):
    configs=v.plan(smoke);reps=1 if smoke else v.REPS
    expected={'trials.csv','summary.csv','metadata.json','pip_freeze.txt','Benchmark_BARG_CC_V38.py','Validate_BARG_CC_V38.py','Benchmark_BARG_CC_V37.py','requirements.txt'}|{'inputs/'+v.cid(c)+'.npz' for c in configs}
    manifest=json.loads((out/'SHA256SUMS.json').read_text())
    if set(manifest)!=expected or {p.relative_to(out).as_posix() for p in out.rglob('*') if p.is_file()}!=expected|{'SHA256SUMS.json'}: raise ValueError('Manifest coverage')
    for n,h in manifest.items():
        if b.sha((out/n).read_bytes())!=h:raise ValueError('Output hash mismatch: '+n)
    for p in (Path(v.__file__),Path(__file__),Path(b.__file__),v.REQ):
        if manifest[p.name]!=b.sha(p.read_bytes()):raise ValueError('Source mismatch: '+p.name)
    meta=json.loads((out/'metadata.json').read_text()); env=b.environment()
    want=dict(protocol='V3.8-controlled-dyadic-scalability',smoke=smoke,configs=[list(c) for c in configs],methods=list(v.METHODS),reps=reps,seed=v.SEED,trials=len(configs)*len(v.METHODS)*reps,method_row_evaluations=sum(c[2] for c in configs)*len(v.METHODS)*reps,unique_inputs=sum(c[2] for c in configs))
    for k,val in want.items():
        if meta[k]!=val:raise ValueError('Metadata mismatch: '+k)
    for k in ('bargcc','gmpy2','gmp','numpy','python'):
        if meta['environment'][k]!=env[k]:raise ValueError('Environment mismatch: '+k)
    rows=read(out/'trials.csv');i=0;rng=random.Random(v.SEED)
    if len(rows)!=want['trials']:raise ValueError('Trial count')
    for cfg in configs:
        d,k,n,p=cfg;case=v.cid(cfg);x,c,e,mask=v.inputs(cfg);truth=v.reference(x,c,e,mask)
        with np.load(out/'inputs'/f'{case}.npz',allow_pickle=False) as arr:
            for key,a in zip(('embeddings','centroids','radii','boundary','reference_certified','reference_labels'),(x,c,e,mask,*truth)):
                if arr[key].dtype!=a.dtype or not np.array_equal(arr[key],a):raise ValueError('Input mismatch '+key)
        h=b.digest(*truth);ncert=int(truth[0].sum())
        for rep in range(reps):
            order=list(v.METHODS);rng.shuffle(order)
            for pos,m in enumerate(order):
                r=rows[i];i+=1
                if (r['case'],*(int(r[a]) for a in ('d','k','n','target_boundary_pct','rep','order')),r['method'])!=(case,d,k,n,p,rep,pos,m) or int(r['elapsed_ns'])<=0 or r['decision_sha256']!=h or int(r['reference_certified'])!=ncert:raise ValueError('Trial mismatch')
                if m=='bargcc_hybrid':
                    a,z=int(r['interval_rows']),int(r['exact_rows'])
                    if min(a,z)<0 or a+z!=n:raise ValueError('Hybrid count')
                elif r['interval_rows'] or r['exact_rows']:raise ValueError('Unexpected diagnostics')
    sums=read(out/'summary.csv');computed=v.summarize(rows)
    if len(sums)!=len(computed):raise ValueError('Summary count')
    for a,c in zip(sums,computed):
        for k,val in c.items():
            if isinstance(val,float):
                if not math.isclose(float(a[k]),val,rel_tol=1e-12,abs_tol=1e-12):raise ValueError('Summary value')
            elif a[k]!=str(val):raise ValueError('Summary key')
    print('PASS: validated',want['trials'],'trials;',want['method_row_evaluations'],'method-row evaluations; exact reference replay and input manifest')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);p.add_argument('--smoke',action='store_true');a=p.parse_args();validate(a.output,a.smoke)
