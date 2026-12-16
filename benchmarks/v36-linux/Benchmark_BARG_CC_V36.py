# SPDX-FileCopyrightText: 2026 Debmalya Ray
# SPDX-License-Identifier: MIT

"""Fixed-centroid certification on reconstructed 20Newsgroups embeddings.
No guarantee is made for text changes, re-fitting centroids or semantic correctness.
"""
import argparse, csv, hashlib, importlib, importlib.metadata, json, math, os
import platform, subprocess, sys, time, zipfile
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits, threadpool_info
import benchmark_documents_v352 as parent

HERE=Path(__file__).resolve().parent
PARENT_SHA='7c1caa2c7e8cf1d68fb23c5695f50125c2ff9d79317cb4aff3308450c34a149e'
EXPECTED={'core':'e2658eaae3b4a5597874c99cb8ebf68d6f827729', 'exact':'7f2716c9f850e5b0baa4e1cc3a807b81ea5765a1', 'exact_integer':'e3ee10bbd0ec5b6d441e4dc4e73e8160aa342999', 'hybrid':'1c697a9ab5d68417c6b3281d51841b24881270e5'}
FUSIONS=('uniform','gated_half')
RADII=('zero','fixed_0.02','boundary_below','boundary_rounded','boundary_above')
METHODS=('scipy_cdist','numpy_hypot','math_dist','bargcc_approx','bargcc_rational','bargcc_integer','bargcc_hybrid')

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def checked_modules():
    if importlib.metadata.version('bargcc')!='0.1.6.post1': raise RuntimeError('Wrong installed release')
    mods={m:importlib.import_module('bargcc.'+m) for m in EXPECTED}
    for m,mod in mods.items():
        raw=Path(mod.__file__).read_bytes().replace(b'\r\n',b'\n')
        if hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()!=EXPECTED[m]: raise RuntimeError('Release source mismatch: '+m)
    return mods

def classify(ds,e):
    valid=np.isfinite(ds).all(axis=1)&np.isfinite(2*e)
    j=np.argmin(ds,axis=1); top=np.sort(ds,axis=1)[:,:2]
    return valid&((top[:,1]-top[:,0])>2*e),j,valid

def reference_distances(x,c):
    # Independent implementation of the exact strict predicate. Convert the stored
    # binary64 numbers to rationals, not the rounded decimal display.
    centers=[[Fraction(float(v)) for v in row] for row in c]
    out=[]
    for row in x:
        p=[Fraction(float(v)) for v in row]
        distances=sorted((sum((a-b)*(a-b) for a,b in zip(p,q)),j) for j,q in enumerate(centers))
        (a,j),(b,_)=distances[:2];out.append((a,b,j))
    return out

def reference_decisions(ref,e):
    ok=[]; lab=[]
    for (a,b,j),v in zip(ref,e):
        # sqrt(b)>sqrt(a)+2r. Isolate the remaining radical before squaring.
        r=Fraction(float(v)); z=b-a-4*r*r
        ok.append(z>0 and z*z>16*r*r*a);lab.append(j)
    return np.array(ok,dtype=bool),np.array(lab,dtype=np.intp)

def radii(x,c):
    # Boundary probes centered on a *floating-point* half-gap, not an exact threshold.
    ds=np.sort(cdist(x,c),axis=1); h=(ds[:,1]-ds[:,0])/2
    return np.stack([np.zeros(len(x)),np.full(len(x),.02),np.maximum(0,np.nextafter(h,-np.inf)),h,np.nextafter(h,np.inf)])

def compare_methods(x,c,e,mods):
    def approx(x,c,e):
        a,g,j=mods['core'].centroid_assignment_certificate(x,c,e)
        return a,j,np.isfinite(g)
    return {
      'scipy_cdist':lambda:classify(cdist(x,c),e),
      'numpy_hypot':lambda:classify(np.hypot.reduce(x[:,None,:]-c[None,:,:],axis=-1),e),
      'math_dist':lambda:classify(np.array([[math.dist(p,q) for q in c] for p in x]),e),
      'bargcc_approx':lambda:approx(x,c,e),
      'bargcc_rational':lambda:mods['exact'].exact_centroid_assignment_certificate(x,c,e),
      'bargcc_integer':lambda:mods['exact_integer'].exact_integer_centroid_assignment_certificate(x,c,e),
      'bargcc_hybrid':lambda:mods['hybrid'].hybrid_centroid_assignment_certificate(x,c,e,return_diagnostics=True)}

def audit(x,c,indices,selected,seed,scenario,fusion,mods,out,rows,decisions):
    x=np.ascontiguousarray(x,dtype=np.float64);c=np.ascontiguousarray(c,dtype=np.float64)
    if not np.isfinite(x).all() or not np.isfinite(c).all(): raise ValueError('Nonfinite input')
    rr=radii(x,c); ref=reference_distances(x,c)
    case=f'{seed}_{scenario}_{fusion}'
    np.savez_compressed(out/'inputs'/f'{case}.npz',embeddings=x,centroids=c,radii=rr,radius_names=np.array(RADII),document_indices=indices,selected=selected)
    for ri,(radius,e) in enumerate(zip(RADII,rr)):
        truth,labels=reference_decisions(ref,e)
        fs=compare_methods(x,c,e,mods); order=list(fs); offset=(seed+ri)%len(order)
        for m in order[offset:]+order[:offset]:
            start=time.perf_counter_ns(); res=fs[m]();elapsed=(time.perf_counter_ns()-start)/1e6
            pred,idx=res[:2]; valid=res[2] if m in METHODS[:4] else np.ones(len(x),dtype=bool)
            pred=np.asarray(pred,dtype=bool);idx=np.asarray(idx);valid=np.asarray(valid,dtype=bool)
            if pred.shape!=truth.shape or idx.shape!=labels.shape or valid.shape!=truth.shape or np.any((idx<0)|(idx>=len(c))): raise ValueError('Invalid method output')
            false=valid&pred&(~truth|(idx!=labels));miss=valid&~pred&truth;labelerr=valid&(idx!=labels);diff=valid&(pred!=truth)
            diag=res[2] if m=='bargcc_hybrid' else {}
            row=dict(seed=seed,scenario=scenario,fusion=fusion,radius=radius,method=m,n=len(x),reference_certified=int(truth.sum()),certified=int((valid&pred).sum()),abstained=int((~valid).sum()),false_certifications=int(false.sum()),missed_certifications=int(miss.sum()),label_disagreements=int(labelerr.sum()),decision_disagreements=int(diff.sum()),interval_rows=diag.get('interval_rows',''),exact_rows=diag.get('exact_rows',''),elapsed_ms=elapsed)
            rows.append(row)
            for i,doc in enumerate(indices):
                decisions.append(dict(seed=seed,scenario=scenario,fusion=fusion,radius=radius,method=m,document_index=int(doc),selected=int(selected[i]),epsilon=float(e[i]),reference_certified=int(truth[i]),reference_label=int(labels[i]),valid=int(valid[i]),certified=int(pred[i]),label=int(idx[i])))
            if m in METHODS[4:] and any(row[k] for k in ('abstained','false_certifications','missed_certifications','label_disagreements','decision_disagreements')): raise AssertionError(('Exact disagreement',row))
            if m=='bargcc_hybrid' and diag['interval_rows']+diag['exact_rows']!=len(x): raise AssertionError('Invalid hybrid diagnostics')
    print('PASS exact agreement:',case,len(x),'documents x',len(RADII),'radii',flush=True)

def write_csv(path,rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def summarize(rows):
    groups=defaultdict(list)
    for r in rows: groups[(r['radius'],r['method'])].append(r)
    keys=('n','reference_certified','certified','abstained','false_certifications','missed_certifications','label_disagreements','decision_disagreements')
    return [dict(radius=k[0],method=k[1],batches=len(v),**{x:sum(r[x] for r in v) for x in keys},interval_rows=sum(int(r['interval_rows'] or 0) for r in v) if k[1]=='bargcc_hybrid' else '',exact_rows=sum(int(r['exact_rows'] or 0) for r in v) if k[1]=='bargcc_hybrid' else '',total_call_ms=sum(r['elapsed_ms'] for r in v)) for k,v in sorted(groups.items())]

def run(a,mods):
    from bargcc import fuse_blocks,certified_strength
    if sha(HERE/'benchmark_documents_v352.py')!=PARENT_SHA: raise RuntimeError('Parent source hash mismatch')
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=False);(out/'inputs').mkdir();scratch=out.parent/(out.name+'_scratch');scratch.mkdir(exist_ok=False)
    if sha(HERE/'parent_metadata.json')!='da0e94bbf66f350996cc2c6aae41ae75d8b0933ca6c0eb20429052466498a597' or sha(HERE/'parent_per_seed.csv')!='54fc1ea664f9586a178ba52e3a4fd61c6b0126f98b503ec9cde64d57395bf6a5': raise RuntimeError('Parent evidence hash mismatch')
    old=json.loads((HERE/'parent_metadata.json').read_text()); old_metrics={(int(r['seed']),r['scenario'],r['method']):r for r in csv.DictReader((HERE/'parent_per_seed.csv').open())}
    tr,te,y,k,ds=parent.dataset(a.smoke,a.data_home)
    fingerprints={'train_text_sha256':parent.fingerprint(tr),'test_text_sha256':parent.fingerprint(te),'test_label_sha256':hashlib.sha256(np.asarray(y,dtype='<i8').tobytes()).hexdigest()}
    if not a.smoke and ((len(tr),len(te),k)!=(11314,7532,20) or any(old[key]!=v for key,v in fingerprints.items())): raise RuntimeError('Dataset mismatch with V3.5.2')
    parent.CHECKPOINT=scratch;parent.MIRROR=None;parent.KEY=hashlib.sha256(json.dumps(fingerprints,sort_keys=True).encode()).hexdigest()
    views=[parent.View(kind,a.smoke,scratch) for kind in ('word','char')]
    train=[v.fit(tr) for v in views];clean=[v.transform(te) for v in views]
    Xtr=[v[0] for v in train];Str=np.column_stack([v[1] for v in train]);cap=certified_strength(parent.RHO,2)
    rows=[];decisions=[];replays=[]
    seeds=parent.SEEDS[:1] if a.smoke else parent.SEEDS
    scenarios=parent.SCENARIOS[:2] if a.smoke else parent.SCENARIOS
    per_group=2 if a.smoke else 32
    for seed in seeds:
        rng=np.random.default_rng(seed+10000);affected=np.sort(rng.choice(len(te),size=max(1,int(.30*len(te))),replace=False));unaffected=np.setdiff1d(np.arange(len(te)),affected)
        rng=np.random.default_rng(seed+36000);indices=np.sort(np.concatenate([rng.choice(affected,per_group,replace=False),rng.choice(unaffected,per_group,replace=False)]));selected=np.isin(indices,affected)
        models={m:KMeans(n_clusters=k,n_init=10,random_state=seed,algorithm='lloyd').fit(parent.fused(m,Xtr,Str,seed+5000,fuse_blocks,cap)) for m in FUSIONS}
        for scenario,view,rate in scenarios:
            rep=list(clean)
            if view is not None:
                j=0 if view=='word' else 1;rep[j]=views[j].transform(parent.degrade(te,affected,rate,seed+20000))
            X=[r[0] for r in rep];S=np.column_stack([r[1] for r in rep])
            for m in FUSIONS:
                z=parent.fused(m,X,S,seed+6000,fuse_blocks,cap);model=models[m];p=model.predict(z);ari,nmi=parent.metric(y,p)
                if not a.smoke:
                    old_row=old_metrics[(seed,scenario,m)]
                    replays.append(dict(seed=seed,scenario=scenario,fusion=m,ari=ari,nmi=nmi,parent_ari=float(old_row['ari']),parent_nmi=float(old_row['nmi']),ari_difference=ari-float(old_row['ari']),nmi_difference=nmi-float(old_row['nmi'])))
                audit(z[indices],model.cluster_centers_,indices,selected,seed,scenario,m,mods,out,rows,decisions)
    cases=len(seeds)*len(scenarios)*len(FUSIONS);n=2*per_group
    if len(rows)!=cases*len(RADII)*len(METHODS) or len(decisions)!=len(rows)*n: raise AssertionError('Incomplete result')
    write_csv(out/'batch_comparisons.csv',rows);write_csv(out/'row_decisions.csv',decisions);write_csv(out/'summary.csv',summarize(rows))
    if replays: write_csv(out/'parent_metric_replay.csv',replays)
    meta=dict(protocol='V3.6-real-document-fixed-centroid-audit',smoke=a.smoke, dataset=ds,n_train=len(tr),n_test=len(te),n_clusters=k,**fingerprints,parent_script_sha256=PARENT_SHA,parent_metadata_sha256=sha(HERE/'parent_metadata.json'),parent_metrics_sha256=sha(HERE/'parent_per_seed.csv'),release='0.1.6.post1',module_git_blob_sha1=EXPECTED,seed_list=list(seeds),scenarios=[s[0] for s in scenarios],fusions=list(FUSIONS),radii=list(RADII),methods=list(METHODS),documents_per_case=n,cases=cases,row_radius_instances=cases*n*len(RADII),method_decisions=len(decisions),platform=platform.platform(),python=sys.version,threadpools=threadpool_info(),scope='Stratified sample of 32 selected and 32 unselected rows per seed; same sample across scenarios and fusions. Not independent observations or a prevalence estimate for the full test set. Radii are hypothetical fixed embedding-space bounds; boundary probes are artificial and not certified text-corruption bounds. Reconstruction, not recovery of original V3.5.2 embeddings. One call per batch for descriptive timing only; no controlled speedup claim. Labels used for replay metrics only. No moving-centroid or semantic guarantee.')
    (out/'metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8');(out/'pip_freeze.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True),encoding='utf-8')
    for name in ('Benchmark_BARG_CC_V36.py','Validate_BARG_CC_V36.py','benchmark_documents_v352.py','parent_metadata.json','parent_per_seed.csv','requirements.txt'):
        (out/name).write_bytes((HERE/name).read_bytes())
    (out/'SHA256SUMS.json').write_text(json.dumps({str(p.relative_to(out)):sha(p) for p in sorted(out.rglob('*')) if p.is_file()},indent=2))
    print('COMPLETE:',cases,'cases;',meta['row_radius_instances'],'row-radius instances;',len(decisions),'method decisions',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True,type=Path);p.add_argument('--data-home',required=True,type=Path);p.add_argument('--smoke',action='store_true');a=p.parse_args()
    with threadpool_limits(limits=1):run(a,checked_modules())
