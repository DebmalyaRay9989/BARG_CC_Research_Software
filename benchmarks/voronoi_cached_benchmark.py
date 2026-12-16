# SPDX-FileCopyrightText: 2026 Debmalya Ray
# SPDX-License-Identifier: MIT

"""Paired timing of cold and prepared geometric APIs on V3.6 inputs.
Requires existing voronoi_document_audit.py and voronoi_efficiency_benchmark.py.
"""
import argparse, hashlib, inspect, json, platform, random, statistics, sys, time, tracemalloc
from pathlib import Path
import numpy as np
from voronoi_document_audit import load_parent, RADII, PARENT_SHA
from voronoi_efficiency_benchmark import read_evidence, write_csv, require, sha


def checked(result,target,labels):
    a,b=result
    require(a.dtype==np.bool_ and np.issubdtype(b.dtype,np.integer) and np.array_equal(a,target) and np.array_equal(b,labels),'Decision disagreement')


def measure_case(case,x,c,rr,expected,gap,geo,prepared,cached,reps,rng):
    prep=[]
    for _ in range(reps):
        t=time.perf_counter_ns(); obj=prepared(c); prep.append(time.perf_counter_ns()-t)
    # Separate allocation probe (not RSS; not used in timed calls).
    tracemalloc.start()
    probe=prepared(c)
    retained,peak=tracemalloc.get_traced_memory();tracemalloc.stop();del probe
    trials=[]; medians=[]
    methods={'gap_integer':gap,'geometric_integer':geo,'cached_cold':cached,'cached_warm':lambda x,c,e:obj.certify(x,e)}
    for ri,radius in enumerate(RADII):
        old,new,labels=expected[(case,radius)]
        for name,fn in methods.items(): checked(fn(x,c,rr[ri]),old if name=='gap_integer' else new,labels)
        records=[]
        for rep in range(reps):
            order=list(methods);rng.shuffle(order)
            for pos,name in enumerate(order):
                start=time.perf_counter_ns(); result=methods[name](x,c,rr[ri]); elapsed=time.perf_counter_ns()-start
                checked(result,old if name=='gap_integer' else new,labels)
                records.append(dict(case=case,radius=radius,method=name,repetition=rep,order=pos,elapsed_ns=elapsed,instances=len(x),certified=int(result[0].sum())))
        trials.extend(records)
        for name in methods:
            rows=[r for r in records if r['method']==name]
            medians.append(dict(case=case,radius=radius,method=name,instances=len(x),certified=rows[0]['certified'],median_ns=statistics.median(r['elapsed_ns'] for r in rows)))
    return trials,medians,dict(case=case,preparation_median_ns=statistics.median(prep),preparation_trials_ns=json.dumps(prep),traced_retained_bytes=retained,traced_peak_bytes=peak)


def run(args):
    import bargcc
    from bargcc.exact_integer import exact_integer_centroid_assignment_certificate as gap
    from bargcc.voronoi import exact_voronoi_centroid_assignment_certificate as geo
    from bargcc.voronoi_cached import PreparedVoronoiCertificate as prepared, exact_cached_voronoi_centroid_assignment_certificate as cached
    require(args.repeats>=3,'At least three repeats')
    cases=load_parent(args.parent);expected,audit=read_evidence(args.audit,cases,gap,geo)
    out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    rng=random.Random(20261212);trials=[];medians=[];preps=[]
    chosen=list(cases.items())[:1] if args.smoke else list(cases.items())
    for case,(x,c,rr,idx,truth) in chosen:
        a,b,p=measure_case(case,x,c,rr,expected,gap,geo,prepared,cached,args.repeats,rng)
        trials.extend(a);medians.extend(b);preps.append(p);print('Timed',case,flush=True)
    methods=('gap_integer','geometric_integer','cached_cold','cached_warm')
    totals={}
    for m in methods:
        rows=[r for r in medians if r['method']==m]
        totals[m]=dict(seconds=sum(r['median_ns'] for r in rows)/1e9,instances=sum(r['instances'] for r in rows),certified=sum(r['certified'] for r in rows))
    prep_seconds=sum(p['preparation_median_ns'] for p in preps)/1e9
    amortized=totals['cached_warm']['seconds']+prep_seconds
    report=dict(scope='Same boundary-enriched archived inputs; warm cache reuses fixed centroids over five radii. Cold includes construction, warm excludes it. Preparation medians reported separately and added once per case. Tracemalloc probes are Python-traced allocations, not process RSS. No population speedup guarantee.',smoke=args.smoke,cases=len(chosen),repeats=args.repeats,timed_calls=len(trials),method_row_evaluations=sum(r['instances'] for r in trials),decision_disagreements=0,parent_sha256=PARENT_SHA,audit_summary_sha256=sha(Path(args.audit)/'summary.json'),audit_decisions_sha256=sha(Path(args.audit)/'decisions.csv'),source_sha256={name:sha(inspect.getfile(fn)) for name,fn in [('gap',gap),('geometric',geo),('cached',cached),('benchmark',run)]},python=sys.version,numpy=np.__version__,bargcc=bargcc.__version__,platform=platform.platform(),processor=platform.processor(),totals=totals,preparation_seconds=prep_seconds,cached_amortized_seconds=amortized,amortized_speedup_vs_geometric=totals['geometric_integer']['seconds']/amortized,amortized_ratio_vs_gap=amortized/totals['gap_integer']['seconds'],median_traced_retained_bytes=statistics.median(p['traced_retained_bytes'] for p in preps),max_traced_peak_bytes=max(p['traced_peak_bytes'] for p in preps))
    write_csv(out/'trials.csv',trials);write_csv(out/'batch_medians.csv',medians);write_csv(out/'preparation.csv',preps)
    (out/'summary.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8');print(json.dumps(report,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--parent',required=True);p.add_argument('--audit',required=True);p.add_argument('--output',required=True);p.add_argument('--repeats',type=int,default=5);p.add_argument('--smoke',action='store_true');run(p.parse_args())
