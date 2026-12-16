# SPDX-FileCopyrightText: 2026 Debmalya Ray
# SPDX-License-Identifier: MIT

"""Replay immutable V3.6 document-derived inputs; no new data generation."""
import argparse
import csv
import hashlib
import io
import json
import platform
import sys
import time
import zipfile
from collections import defaultdict
from fractions import Fraction as F
from pathlib import Path
import numpy as np

PARENT_SHA = 'b891f2c4be7b7b134b9bce3ee41319cc428a35141512d0d667bf88be02e2ad89'
RADII = ('zero','fixed_0.02','boundary_below','boundary_rounded','boundary_above')

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

def require(condition, message):
    if not condition:
        raise ValueError(message)

def load_parent(path):
    raw = Path(path).read_bytes()
    require(sha(raw) == PARENT_SHA, 'Parent SHA-256 mismatch')
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        names = z.namelist()
        manifest = json.loads(z.read('SHA256SUMS.json'))
        require(len(names)==len(set(names)) and set(names)==set(manifest)|{'SHA256SUMS.json'}, 'Manifest coverage')
        for name, digest in manifest.items():
            require(sha(z.read(name))==digest, 'Member checksum: '+name)
        meta = json.loads(z.read('metadata.json'))
        require(not meta['smoke'] and meta['cases']==70 and meta['row_radius_instances']==22400 and meta['method_decisions']==156800 and meta['release']=='0.1.6.post1' and tuple(meta['radii'])==RADII, 'Parent metadata mismatch')
        refs = defaultdict(dict)
        for r in csv.DictReader(io.StringIO(z.read('row_decisions.csv').decode())):
            if r['method']!='bargcc_rational': continue
            key=(f"{r['seed']}_{r['scenario']}_{r['fusion']}",r['radius'])
            i=int(r['document_index'])
            require(i not in refs[key] and r['valid']=='1' and r['certified']==r['reference_certified'] and r['label']==r['reference_label'], 'Invalid archived reference')
            refs[key][i]=(int(r['reference_certified']),int(r['reference_label']),float(r['epsilon']))
        cases={}
        for name in sorted(n for n in names if n.startswith('inputs/') and n.endswith('.npz')):
            case=Path(name).stem
            with np.load(io.BytesIO(z.read(name)),allow_pickle=False) as d:
                x,c,rr,idx=(d[k].copy() for k in ('embeddings','centroids','radii','document_indices'))
                require(tuple(d['radius_names'])==RADII,'Radius order')
            require(x.shape==(64,128) and c.shape==(20,128) and rr.shape==(5,64) and idx.shape==(64,) and len(set(idx))==64 and all(a.dtype==np.float64 and np.isfinite(a).all() for a in (x,c,rr)) and np.all(rr>=0),'Invalid inputs: '+case)
            truth=[]
            for ri,r in enumerate(RADII):
                v=refs[(case,r)]
                require(set(v)==set(idx),'Reference coverage')
                values=[v[i] for i in idx]
                require(np.array_equal(rr[ri],np.array([a[2] for a in values])),'Radius mismatch')
                flags=np.array([a[0] for a in values],dtype=bool)
                labels=np.array([a[1] for a in values],dtype=np.intp)
                require(np.all((labels>=0)&(labels<20)),'Reference labels')
                truth.append((flags,labels))
            cases[case]=(x,c,rr,idx,truth)
        require(len(cases)==70 and set(refs)=={(k,r) for k in cases for r in RADII},'Incomplete archive')
    return cases

def geometric_reference(x,c,rr):
    """Separate exact midpoint-normal formulation; reuse across radii."""
    cs=[tuple(F(float(v)) for v in row) for row in c]
    flags=np.zeros(rr.shape,dtype=bool)
    labels=np.empty(len(x),dtype=np.intp)
    for i,row in enumerate(x):
        z=tuple(F(float(v)) for v in row)
        ds=[sum((a-b)**2 for a,b in zip(z,center)) for center in cs]
        y=min(range(len(cs)),key=ds.__getitem__)
        labels[i]=y
        limits=[]
        for j,center in enumerate(cs):
            if j==y: continue
            n=tuple(b-a for a,b in zip(cs[y],center))
            signed=sum(((a+b)/2-v)*w for a,b,v,w in zip(cs[y],center,z,n))
            if signed<=0: break
            limits.append(signed*signed/sum(w*w for w in n))
        else:
            limit=min(limits)
            flags[:,i]=[F(float(e))**2<limit for e in rr[:,i]]
    return flags,labels

def run(parent, output, smoke=False):
    import bargcc
    from bargcc.exact_integer import exact_integer_centroid_assignment_certificate as gap
    from bargcc.voronoi import exact_voronoi_centroid_assignment_certificate as geo
    cases=load_parent(parent)
    output=Path(output)
    output.mkdir(parents=True,exist_ok=False)
    rows=[]; batches=[]
    for case,(x,c,rr,idx,truth) in list(cases.items())[:1 if smoke else len(cases)]:
        ref,ref_labels=geometric_reference(x,c,rr)
        for ri,radius in enumerate(RADII):
            old,old_labels=gap(x,c,rr[ri]); new,new_labels=geo(x,c,rr[ri])
            require(np.array_equal(old,truth[ri][0]) and np.array_equal(old_labels,truth[ri][1]),'Legacy replay disagrees: '+case)
            require(np.array_equal(new,ref[ri]) and np.array_equal(new_labels,ref_labels) and np.array_equal(new_labels,old_labels),'Geometric oracle disagreement: '+case)
            require(not np.any(old&~new),'Lost legacy certificate: '+case)
            require(ri!=0 or np.array_equal(new,old),'Zero-radius disagreement: '+case)
            for i in range(len(x)):
                rows.append(dict(case=case,radius=radius,document_index=int(idx[i]),epsilon=float(rr[ri,i]),label=int(new_labels[i]),gap_certified=int(old[i]),geometric_certified=int(new[i]),additional=int(new[i] and not old[i]),lost=int(old[i] and not new[i]),oracle_certified=int(ref[ri,i])))
            batches.append(dict(case=case,radius=radius,instances=len(x),gap_certified=int(old.sum()),geometric_certified=int(new.sum()),additional=int((new&~old).sum())))
        print(f'Checked {case}: {len(rows)} instances',flush=True)
    expected=320 if smoke else 22400
    require(len(rows)==expected,'Unexpected row count')
    totals={k:sum(r[k] for r in rows) for k in ('gap_certified','geometric_certified','additional','lost')}
    totals.update(instances=len(rows),oracle_disagreements=0,legacy_archive_disagreements=0)
    if not smoke: require(totals['gap_certified']==11547,'Legacy total mismatch')
    for name,data in [('decisions.csv',rows),('batches.csv',batches)]:
        with (output/name).open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    import inspect
    summary=dict(scope='Archived document-derived, boundary-enriched input-radius instances; not independent documents or clustering accuracy',smoke=smoke,parent_sha256=PARENT_SHA,python=sys.version,numpy=np.__version__,platform=platform.platform(),bargcc_version=bargcc.__version__,gap_source_sha256=sha(Path(inspect.getfile(gap)).read_bytes()),geometric_source_sha256=sha(Path(inspect.getfile(geo)).read_bytes()),audit_source_sha256=sha(Path(__file__).read_bytes()),totals=totals,by_radius={r:{k:sum(a[k] for a in batches if a['radius']==r) for k in ('instances','gap_certified','geometric_certified','additional')} for r in RADII})
    (output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(summary,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--parent',required=True);p.add_argument('--output',required=True);p.add_argument('--smoke',action='store_true');args=p.parse_args();run(args.parent,args.output,args.smoke)
