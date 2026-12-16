# SPDX-FileCopyrightText: 2026 Debmalya Ray
# SPDX-License-Identifier: MIT

"""Exact backend comparison on immutable V3.6 inputs; Linux execution only.
Timings include input conversion and distance computation, exclude file IO and checks.
"""
import argparse, csv, hashlib, importlib, importlib.metadata as md, io, json, math, os, platform, random, resource, statistics, subprocess, sys, time, zipfile
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
PARENT_SHA='b891f2c4be7b7b134b9bce3ee41319cc428a35141512d0d667bf88be02e2ad89'
EXPECTED={'core':'e2658eaae3b4a5597874c99cb8ebf68d6f827729','exact':'7f2716c9f850e5b0baa4e1cc3a807b81ea5765a1','exact_integer':'e3ee10bbd0ec5b6d441e4dc4e73e8160aa342999','hybrid':'1c697a9ab5d68417c6b3281d51841b24881270e5'}
METHODS=('python_fraction','gmp_mpq','gmp_mpz','bargcc_rational','bargcc_integer','bargcc_hybrid')
RADII=('zero','fixed_0.02','boundary_below','boundary_rounded','boundary_above')
REPS=3
ORDER_SEED=370126

def sha(b): return hashlib.sha256(b).hexdigest()
def write_json(p,v): p.write_text(json.dumps(v,indent=2,sort_keys=True)+'\n',encoding='utf-8')
def write_csv(p,rows):
    with p.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def environment():
    import gmpy2
    if md.version('bargcc')!='0.1.6.post1' or md.version('gmpy2')!='2.2.1': raise RuntimeError('Incorrect release')
    for name,h in EXPECTED.items():
        mod=importlib.import_module('bargcc.'+name); raw=Path(mod.__file__).read_bytes().replace(b'\r\n',b'\n')
        if hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()!=h: raise RuntimeError('Release source mismatch: '+name)
    return {'bargcc':md.version('bargcc'),'gmpy2':gmpy2.version(),'gmp':gmpy2.mp_version(),'numpy':np.__version__,'python':sys.version,'platform':platform.platform(),'cpu':platform.processor(),'thread_env':{k:os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')}}

def rational(x,c,e,typ):
    # Same Python orchestration for Fraction and mpq; exact binary64 conversion.
    conv=lambda v:typ(*float(v).as_integer_ratio())
    centers=[tuple(map(conv,q)) for q in c]; ok=[]; labels=[]
    for row,r in zip(x,e):
        p=tuple(map(conv,row));ds=sorted((sum(((a-b)**2 for a,b in zip(p,q)),typ(0)),j) for j,q in enumerate(centers))
        (a,j),(b,_)=ds[:2]; t=2*conv(r); u=b-a-t*t
        ok.append(u>0 and u*u>4*t*t*a);labels.append(j)
    return np.array(ok,dtype=bool),np.array(labels,dtype=np.intp)

def integer(x,c,e,typ):
    def dy(v):
        a,b=float(v).as_integer_ratio();return typ(a),b.bit_length()-1
    pairs=[tuple(map(dy,q)) for q in c];base=max(s for q in pairs for _,s in q)
    centers=[tuple(a<<(base-s) for a,s in q) for q in pairs];ok=[];labels=[]
    for row,r in zip(x,e):
        p=tuple(map(dy,row));rn,rs=dy(r);s=max(base,rs,max(v for _,v in p));shift=s-base
        pt=tuple(a<<(s-v) for a,v in p)
        ds=sorted((sum(((a-(b<<shift))**2 for a,b in zip(pt,q)),typ(0)),j) for j,q in enumerate(centers))
        (a,j),(b,_)=ds[:2];t=rn<<(s-rs+1);u=b-a-t*t
        ok.append(u>0 and u*u>4*t*t*a);labels.append(j)
    return np.array(ok,dtype=bool),np.array(labels,dtype=np.intp)

def method(name,x,c,e):
    if name=='python_fraction': return rational(x,c,e,Fraction)
    if name=='gmp_mpq':
        from gmpy2 import mpq
        return rational(x,c,e,mpq)
    if name=='gmp_mpz':
        from gmpy2 import mpz
        return integer(x,c,e,mpz)
    if name=='bargcc_rational':
        from bargcc.exact import exact_centroid_assignment_certificate as f
    elif name=='bargcc_integer':
        from bargcc.exact_integer import exact_integer_centroid_assignment_certificate as f
    elif name=='bargcc_hybrid':
        from bargcc.hybrid import hybrid_centroid_assignment_certificate as f
        return f(x,c,e,return_diagnostics=True)
    else: raise ValueError(name)
    return f(x,c,e)

def digest(ok,lab): return sha(np.asarray(ok,dtype=np.uint8).tobytes()+np.asarray(lab,dtype='<i8').tobytes())

def load_parent(path):
    raw=Path(path).read_bytes()
    if sha(raw)!=PARENT_SHA: raise ValueError('Parent archive SHA256 mismatch')
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        names=z.namelist(); manifest=json.loads(z.read('SHA256SUMS.json'))
        if len(names)!=len(set(names)) or set(names)!=set(manifest)|{'SHA256SUMS.json'}: raise ValueError('Parent manifest coverage')
        for n,h in manifest.items():
            if sha(z.read(n))!=h: raise ValueError('Parent member mismatch: '+n)
        meta=json.loads(z.read('metadata.json'))
        if meta['smoke'] or meta['cases']!=70 or meta['row_radius_instances']!=22400 or meta['method_decisions']!=156800 or meta['release']!='0.1.6.post1' or tuple(meta['radii'])!=RADII: raise ValueError('Parent metadata mismatch')
        refs=defaultdict(dict)
        for r in csv.DictReader(io.StringIO(z.read('row_decisions.csv').decode())):
            if r['method']!='bargcc_rational': continue
            key=(f"{r['seed']}_{r['scenario']}_{r['fusion']}",r['radius']); i=int(r['document_index'])
            if i in refs[key] or r['valid']!='1' or r['certified']!=r['reference_certified'] or r['label']!=r['reference_label']: raise ValueError('Invalid parent exact reference')
            refs[key][i]=(int(r['reference_certified']),int(r['reference_label']),float(r['epsilon']))
        cases={}
        for name in sorted(n for n in names if n.startswith('inputs/') and n.endswith('.npz')):
            case=Path(name).stem
            with np.load(io.BytesIO(z.read(name)),allow_pickle=False) as d:
                x,c,rr,idx=(d[k].copy() for k in ('embeddings','centroids','radii','document_indices'))
                if tuple(d['radius_names'])!=RADII: raise ValueError('Radius order')
            if x.shape!=(64,128) or c.shape!=(20,128) or rr.shape!=(5,64) or idx.shape!=(64,) or len(set(idx))!=64 or any(a.dtype!=np.float64 or not np.isfinite(a).all() for a in (x,c,rr)) or np.any(rr<0): raise ValueError('Invalid archived input '+case)
            truth=[]
            for ri,r in enumerate(RADII):
                v=refs[(case,r)]
                if set(v)!=set(idx): raise ValueError('Parent row coverage')
                ref=[v[i] for i in idx]
                if not np.array_equal(rr[ri],np.array([a[2] for a in ref])): raise ValueError('Radius mismatch')
                y=np.array([a[0] for a in ref],dtype=bool);lab=np.array([a[1] for a in ref],dtype=np.intp)
                if np.any((lab<0)|(lab>=20)): raise ValueError('Invalid reference label')
                truth.append((y,lab))
            cases[case]=(x,c,rr,truth)
        if len(cases)!=70 or set(refs)!={(k,r) for k in cases for r in RADII}: raise ValueError('Incomplete parent cases')
    return cases

def checked(name,x,c,e,truth):
    result=method(name,x,c,e);ok,lab=result[:2]
    if ok.dtype!=np.bool_ or not np.issubdtype(lab.dtype,np.integer) or not np.array_equal(ok,truth[0]) or not np.array_equal(lab,truth[1]): raise AssertionError('Reference disagreement: '+name)
    return result

def self_test():
    # Exact tie, exact equality, adjacent representable radii, subnormal and huge scale.
    for scale in (1.,2.**-1022,2.**500):
        x=np.array([[0.],[scale],[2*scale],[0.]]); c=np.array([[0.],[2*scale]])
        e=np.array([scale,0.,np.nextafter(scale,0.),0.]); truth=(np.array([False,False,True,True]),np.array([0,0,1,0]))
        for m in METHODS: checked(m,x,c,e,truth)

def plan(cases,smoke):
    return sorted(cases)[:1] if smoke else sorted(cases)

def memory_plan(cases):
    # Isolated fresh process per method/radius, fixed case chosen before execution.
    case='101_clean_uniform'
    if case not in cases: raise ValueError('Missing preselected memory case')
    return [(case,r,m) for r in ('zero','boundary_rounded') for m in METHODS]

def worker(args):
    # The main process has verified the entire archive and supplied the expected
    # decision digest. Hash the archive in streaming mode, load only one case.
    h=hashlib.sha256()
    with args.parent.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    if h.hexdigest()!=PARENT_SHA: raise ValueError('Memory parent mismatch')
    with zipfile.ZipFile(args.parent) as z, np.load(io.BytesIO(z.read('inputs/'+args.case+'.npz')),allow_pickle=False) as d:
        x,c,rr=(d[k].copy() for k in ('embeddings','centroids','radii'))
    ri=RADII.index(args.radius)
    environment(); method(args.method,x[:1],c,rr[ri,:1]);before=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result=method(args.method,x,c,rr[ri]);after=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if digest(*result[:2])!=args.expected_digest: raise ValueError('Memory decision mismatch')
    print(json.dumps(dict(case=args.case,radius=args.radius,method=args.method,baseline_peak_kib=before,peak_kib=after,increment_kib=after-before)))

def summarize(rows):
    groups=defaultdict(list)
    for row in rows: groups[(row['case'],row['radius'],row['method'])].append(int(row['elapsed_ns']))
    totals=defaultdict(list)
    for (case,r,m),v in groups.items():
        med=statistics.median(v); hybrid=statistics.median(groups[(case,r,'bargcc_hybrid')]); totals[(r,m)].append((med,med/hybrid))
    return [dict(radius=r,method=m,batches=len(v),sum_batch_median_ms=sum(a for a,b in v)/1e6,median_paired_method_over_hybrid=statistics.median(b for a,b in v)) for (r,m),v in sorted(totals.items())]

def run(args):
    env=environment();self_test();cases=load_parent(args.parent);out=args.output;out.mkdir(parents=True,exist_ok=False)
    keys=plan(cases,args.smoke); reps=1 if args.smoke else REPS; rng=random.Random(ORDER_SEED);rows=[]
    x,c,rr,t=cases[keys[0]]
    for m in METHODS: checked(m,x,c,rr[0],t[0]) # common untimed warm-up
    for case in keys:
        x,c,rr,t=cases[case]
        for ri,r in enumerate(RADII):
            for rep in range(reps):
                order=list(METHODS);rng.shuffle(order)
                for pos,m in enumerate(order):
                    start=time.perf_counter_ns();res=method(m,x,c,rr[ri]);elapsed=time.perf_counter_ns()-start
                    ok,lab=res[:2];truth=t[ri]
                    if ok.dtype!=np.bool_ or not np.issubdtype(lab.dtype,np.integer) or not np.array_equal(ok,truth[0]) or not np.array_equal(lab,truth[1]): raise AssertionError((case,r,rep,m,'reference disagreement'))
                    diag=res[2] if m=='bargcc_hybrid' else {}; n=len(x)
                    if m=='bargcc_hybrid' and diag['interval_rows']+diag['exact_rows']!=n: raise ValueError('Invalid diagnostics')
                    rows.append(dict(case=case,radius=r,rep=rep,order=pos,method=m,n=n,elapsed_ns=elapsed,decision_sha256=digest(ok,lab),reference_certified=int(truth[0].sum()),interval_rows=diag.get('interval_rows',''),exact_rows=diag.get('exact_rows','')))
        print('PASS',case,'trials',len(rows),flush=True)
    write_csv(out/'trials.csv',rows);write_csv(out/'summary.csv',summarize(rows))
    mem=[]
    if not args.smoke:
        for case,r,m in memory_plan(cases):
            cmd=[sys.executable,str(Path(__file__).resolve()),'--parent',str(args.parent.resolve()),'--worker','--case',case,'--radius',r,'--method',m,'--expected-digest',digest(*cases[case][3][RADII.index(r)])]
            mem.append(json.loads(subprocess.check_output(cmd,text=True)))
        write_csv(out/'memory.csv',mem)
    write_json(out/'metadata.json',dict(protocol='V3.7-GMP-fixed-centroid-replay',smoke=args.smoke,parent_sha256=PARENT_SHA,environment=env,cases=len(keys),radii=list(RADII),methods=list(METHODS),repetitions=reps,order_seed=ORDER_SEED,trials=len(rows),method_row_evaluations=sum(r['n'] for r in rows),unique_certification_inputs=len(keys)*5*64,source_sha256=sha(Path(__file__).read_bytes()),memory_probes=len(mem),scope='Repeated calls on boundary-enriched archived V3.6 inputs; no independent observations or general performance guarantee. Timed calls include conversion and computation, exclude checking and I/O. Process RSS includes interpreter, imports and one loaded input case; increment may be zero; not allocation size. GMP kernels are custom Python loops, not optimized external clustering libraries.'))
    (out/'pip_freeze.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True),encoding='utf-8')
    for file in ('Benchmark_BARG_CC_V37.py','Validate_BARG_CC_V37.py','requirements.txt'):
        (out/file).write_bytes((HERE/file).read_bytes())
    write_json(out/'SHA256SUMS.json',{p.name:sha(p.read_bytes()) for p in sorted(out.iterdir()) if p.is_file()})
    print('COMPLETE',len(rows),'trials;',sum(r['n'] for r in rows),'method row evaluations',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--parent',type=Path,default=HERE/'parent_v36.zip');p.add_argument('--output',type=Path);p.add_argument('--smoke',action='store_true');p.add_argument('--worker',action='store_true');p.add_argument('--case');p.add_argument('--radius');p.add_argument('--method');p.add_argument('--expected-digest');a=p.parse_args()
    if a.worker: worker(a)
    elif a.output: run(a)
    else: p.error('--output required')
