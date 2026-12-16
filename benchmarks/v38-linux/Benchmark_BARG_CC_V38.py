# SPDX-FileCopyrightText: 2026 Debmalya Ray
# SPDX-License-Identifier: MIT

"""Controlled one-factor-at-a-time scalability benchmark; synthetic dyadic geometry."""
import argparse, csv, json, math, random, statistics, subprocess, sys, time
from pathlib import Path
from fractions import Fraction
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'v37-linux'))
import Benchmark_BARG_CC_V37 as b
REQ=HERE.parent/'v37-linux'/'requirements.txt'
if not REQ.exists(): REQ=HERE/'requirements.txt'
METHODS=('gmp_mpq','gmp_mpz','bargcc_integer','bargcc_hybrid')
BASE=(64,20,128,50)
REPS=5
SEED=380126

def plan(smoke=False):
    axes=((16,32,64,128,256),(5,10,20,50,100),(32,64,128,256,512),(0,25,50,75,100))
    configs={BASE}
    for i,values in enumerate(axes):
        for v in values:
            a=list(BASE);a[i]=v;configs.add(tuple(a))
    return [(16,5,32,50)] if smoke else sorted(configs)

def cid(cfg): return 'd%d_k%d_n%d_p%d'%cfg

def inputs(cfg):
    d,k,n,p=cfg
    # Identical seed for all configurations; vary only the specified geometry.
    rng=random.Random(SEED)
    base=np.array([rng.randint(-16,16)/16 for _ in range(d)],dtype=np.float64)
    c=np.tile(base,(k,1));c[1,0]+=2
    for j in range(2,k):
        c[j,0]+=8+j
        c[j,1:]+=np.array([rng.randint(-16,16)/16 for _ in range(d-1)])
    x=np.tile(base,(n,1));e=np.zeros(n);boundary=np.zeros(n,dtype=bool)
    boundary[rng.sample(range(n),n*p//100)]=True
    for i in range(n):
        a=(1+rng.randrange(8))/16
        x[i,0]+=a if i%2==0 else 2-a
        # At boundary, nearest and second distances are a and 2-a;
        # the strict gap test is exactly at equality when epsilon=1-a.
        tail=np.array([rng.randint(-1,1)/16 for _ in range(d-1)])
        if boundary[i]: e[i]=1-a
        else: x[i,1:]+=tail
    return x,c,e,boundary

def reference(x,c,e,boundary):
    truth=b.rational(x,c,e,Fraction)
    if not np.array_equal(truth[0],~boundary) or not np.array_equal(truth[1],np.arange(len(x))%2):
        raise AssertionError('Constructed analytic reference disagrees with exact reference')
    return truth

def summarize(rows):
    groups={}
    for r in rows: groups.setdefault((r['case'],r['method']),[]).append(r)
    out=[]
    for (case,m),rr in sorted(groups.items()):
        med=statistics.median(int(r['elapsed_ns']) for r in rr)
        h=statistics.median(int(r['elapsed_ns']) for r in groups[(case,'bargcc_hybrid')]);a=rr[0]
        fallback='' if m!='bargcc_hybrid' else statistics.median(int(r['exact_rows']) for r in rr)/int(a['n'])
        out.append(dict(case=case,method=m,d=a['d'],k=a['k'],n=a['n'],target_boundary_pct=a['target_boundary_pct'],median_ms=med/1e6,rows_per_second=int(a['n'])*1e9/med,method_over_hybrid=med/h,observed_fallback_fraction=fallback))
    return out

def run(out,smoke):
    env=b.environment();b.self_test();out.mkdir(parents=True,exist_ok=False);(out/'inputs').mkdir()
    configs=plan(smoke);reps=1 if smoke else REPS;order_rng=random.Random(SEED);rows=[]
    x,c,e,mask=inputs(configs[0]);truth=reference(x,c,e,mask)
    for m in METHODS: b.checked(m,x,c,e,truth)
    for cfg in configs:
        d,k,n,p=cfg;case=cid(cfg);x,c,e,mask=inputs(cfg);truth=reference(x,c,e,mask)
        np.savez_compressed(out/'inputs'/f'{case}.npz',embeddings=x,centroids=c,radii=e,boundary=mask,reference_certified=truth[0],reference_labels=truth[1])
        for rep in range(reps):
            order=list(METHODS);order_rng.shuffle(order)
            for pos,m in enumerate(order):
                start=time.perf_counter_ns();res=b.method(m,x,c,e);elapsed=time.perf_counter_ns()-start
                ok,lab=res[:2]
                if ok.dtype!=np.bool_ or not np.issubdtype(lab.dtype,np.integer) or not np.array_equal(ok,truth[0]) or not np.array_equal(lab,truth[1]): raise AssertionError((case,m,'reference disagreement'))
                diag=res[2] if m=='bargcc_hybrid' else {}
                if diag and (min(diag['interval_rows'],diag['exact_rows'])<0 or diag['interval_rows']+diag['exact_rows']!=n): raise ValueError('Hybrid diagnostics')
                rows.append(dict(case=case,d=d,k=k,n=n,target_boundary_pct=p,rep=rep,order=pos,method=m,elapsed_ns=elapsed,decision_sha256=b.digest(ok,lab),reference_certified=int(ok.sum()),interval_rows=diag.get('interval_rows',''),exact_rows=diag.get('exact_rows','')))
        print('PASS',case,'trials',len(rows),flush=True)
    b.write_csv(out/'trials.csv',rows);b.write_csv(out/'summary.csv',summarize(rows))
    b.write_json(out/'metadata.json',dict(protocol='V3.8-controlled-dyadic-scalability',smoke=smoke,environment=env,configs=[list(c) for c in configs],methods=list(METHODS),reps=reps,seed=SEED,trials=len(rows),method_row_evaluations=sum(r['n'] for r in rows),unique_inputs=sum(c[2] for c in configs),scope='Synthetic one-factor-at-a-time; boundary fraction is assigned, fallback fraction measured; only two centers are nearest by construction; five timing repetitions, not independent datasets. No peak memory claim. Timed calls include conversion and computation, not checking or I/O.'))
    (out/'pip_freeze.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True),encoding='utf-8')
    for p in (Path(__file__),HERE/'Validate_BARG_CC_V38.py',Path(b.__file__),REQ):
        (out/p.name).write_bytes(p.read_bytes())
    b.write_json(out/'SHA256SUMS.json',{p.relative_to(out).as_posix():b.sha(p.read_bytes()) for p in sorted(out.rglob('*')) if p.is_file()})
    print('COMPLETE',len(rows),'trials;',sum(r['n'] for r in rows),'method-row evaluations',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True,type=Path);p.add_argument('--smoke',action='store_true');a=p.parse_args();run(a.output,a.smoke)
