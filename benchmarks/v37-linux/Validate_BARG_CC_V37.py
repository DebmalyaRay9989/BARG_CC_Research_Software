# SPDX-FileCopyrightText: 2026 Debmalya Ray
# SPDX-License-Identifier: MIT

"""Independent coverage/integrity check against the immutable V3.6 parent."""
import argparse,csv,json,math,random
from pathlib import Path
import Benchmark_BARG_CC_V37 as b

def read(p):
    with p.open(newline='',encoding='utf-8') as f: return list(csv.DictReader(f))
def validate(out,parent,smoke):
    manifest=json.loads((out/'SHA256SUMS.json').read_text()); expected={'metadata.json','trials.csv','summary.csv','pip_freeze.txt','Benchmark_BARG_CC_V37.py','Validate_BARG_CC_V37.py','requirements.txt'}| (set() if smoke else {'memory.csv'})
    if set(manifest)!=expected or {p.name for p in out.iterdir()}!=expected|{'SHA256SUMS.json'}: raise ValueError('Manifest coverage')
    for n,h in manifest.items():
        if b.sha((out/n).read_bytes())!=h: raise ValueError('Output hash mismatch: '+n)
    meta=json.loads((out/'metadata.json').read_text());cases=b.load_parent(parent);keys=b.plan(cases,smoke);reps=1 if smoke else b.REPS
    want=dict(protocol='V3.7-GMP-fixed-centroid-replay',smoke=smoke,parent_sha256=b.PARENT_SHA,cases=len(keys),radii=list(b.RADII),methods=list(b.METHODS),repetitions=reps,order_seed=b.ORDER_SEED,trials=len(keys)*5*6*reps,method_row_evaluations=len(keys)*5*6*reps*64,unique_certification_inputs=len(keys)*5*64,memory_probes=0 if smoke else 12,source_sha256=manifest['Benchmark_BARG_CC_V37.py'])
    for k,v in want.items():
        if meta[k]!=v: raise ValueError('Metadata mismatch: '+k)
    if meta['environment']['bargcc']!='0.1.6.post1' or meta['environment']['gmpy2']!='2.2.1': raise ValueError('Release metadata')
    rows=read(out/'trials.csv');rng=random.Random(b.ORDER_SEED);i=0
    if len(rows)!=want['trials']: raise ValueError('Trial count')
    for case in keys:
        x,c,rr,truth=cases[case]
        for ri,r in enumerate(b.RADII):
            h=b.digest(*truth[ri]);ncert=int(truth[ri][0].sum())
            for rep in range(reps):
                order=list(b.METHODS);rng.shuffle(order)
                for pos,m in enumerate(order):
                    row=rows[i];i+=1
                    if (row['case'],row['radius'],int(row['rep']),int(row['order']),row['method'])!=(case,r,rep,pos,m) or int(row['n'])!=64 or int(row['elapsed_ns'])<=0 or row['decision_sha256']!=h or int(row['reference_certified'])!=ncert: raise ValueError('Trial mismatch')
                    if m=='bargcc_hybrid':
                        a,z=int(row['interval_rows']),int(row['exact_rows'])
                        if min(a,z)<0 or a+z!=64: raise ValueError('Hybrid count')
                    elif row['interval_rows'] or row['exact_rows']: raise ValueError('Unexpected diagnostics')
    sums=read(out/'summary.csv');recomputed=b.summarize(rows)
    if len(sums)!=len(recomputed): raise ValueError('Summary count')
    for a,c in zip(sums,recomputed):
        for k,v in c.items():
            if isinstance(v,float):
                if not math.isclose(float(a[k]),v,rel_tol=1e-12,abs_tol=1e-12): raise ValueError('Summary value')
            elif a[k]!=str(v): raise ValueError('Summary key')
    if not smoke:
        mem=read(out/'memory.csv');wantmem=b.memory_plan(cases)
        if [(r['case'],r['radius'],r['method']) for r in mem]!=wantmem: raise ValueError('Memory coverage')
        for r in mem:
            a,z,d=(int(r[k]) for k in ('baseline_peak_kib','peak_kib','increment_kib'))
            if a<=0 or z<a or d!=z-a: raise ValueError('RSS mismatch')
    print('PASS: validated',len(rows),'trials;',want['method_row_evaluations'],'method row evaluations; exact reference hashes, coverage, timing summaries, output manifest')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);p.add_argument('--parent',type=Path,default=b.HERE/'parent_v36.zip');p.add_argument('--smoke',action='store_true');a=p.parse_args();validate(a.output,a.parent,a.smoke)
