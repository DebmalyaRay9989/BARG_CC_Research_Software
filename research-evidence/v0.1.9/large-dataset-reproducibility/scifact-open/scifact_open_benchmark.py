# SPDX-License-Identifier: MIT
"""Batched SciFact-Open 50K fixed-centroid audit. No raw text in outputs."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import argparse,csv,hashlib,json,platform,shutil,time
from pathlib import Path
from importlib.metadata import version
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from bargcc import CentroidAuditor
from threadpoolctl import threadpool_limits
from scifact_benchmark import (SEEDS,KS,BITS,DIM,require,digest,prepare,limbs,geom,scores,exact_ball,write_pack)

CORPUS_HASH='ae660232b2a566ae9ef839b1ad67e1c8f86a8de80c3b63fdaa8d136a4fa98e46'
SPLIT_HASH='fe2a96c1dd2491843074834b1ccbd2362db7b1cca9bacd9a798877163b5f8ce2'
FULL_HASH='ae01ebc375974110b7e672ce1a1866ba56ec15e450f4aededfd2f263aa1b640a'
PREVIOUS_SPLIT_HASH='65c8a402b41abb64ced2be09e1600112b32b064660e517bfaa883b148bdf8161'
ARCHIVE_HASH='8f4dc238b2eff422bab5c7918fcbddb6996b29d37cb887942ef6ee1a16fb3415'
COUNT_KEYS=['n','scale','measured','box','changed','simple','simple_false','bisector','bisector_false']
TIME_KEYS=['package_seconds','oracle_seconds','baseline_combined_seconds']
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def dump(p,d):
    p.write_text(json.dumps(d,indent=2)+'\n',encoding='utf-8')
def read_split(p):
    with p.open('r',encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    require(all(set(r)=={'doc_id','partition','normalized_text_hash'} for r in rows),'split schema mismatch')
    return rows
def load_inputs(subset,previous):
    for path,expected in [(subset/'corpus.jsonl',CORPUS_HASH),(subset/'split.csv',SPLIT_HASH),(previous,PREVIOUS_SPLIT_HASH)]:
        require(sha(path)==expected,f'input SHA256 mismatch: {path}')
        print('[PASS]',path.name,expected,flush=True)
    meta=json.loads((subset/'subset_report.json').read_text(encoding='utf-8-sig'))
    for k,v in {'source_corpus_sha256':FULL_HASH,'subset_corpus_sha256':CORPUS_HASH,'split_sha256':SPLIT_HASH,'previous_split_sha256':PREVIOUS_SPLIT_HASH,'selected_documents':50000,'training_documents':35000,'test_documents':15000,'previous_scifact_text_overlap':0,'train_test_text_overlap':0,'status':'PASSED'}.items():
        require(meta.get(k)==v,f'preparation metadata mismatch: {k}')
    rows=read_split(subset/'split.csv');old=read_split(previous)
    require(len(rows)==50000 and len(old)==5183,'wrong split size')
    lookup={r['doc_id']:r for r in rows}
    oldids={r['doc_id'] for r in old};oldhash={r['normalized_text_hash'] for r in old}
    groups={r['normalized_text_hash'] for r in rows}
    require(len(lookup)==len(groups)==50000 and len(oldids)==len(oldhash)==5183,'duplicate ID/text')
    require(not set(lookup)&oldids and not groups&oldhash,'prior split overlap')
    ordered=sorted(groups);p=np.random.default_rng(20261217).permutation(50000)
    expectedtest={ordered[int(i)] for i in p[:15000]}
    train=[];test=[];ids=set()
    with (subset/'corpus.jsonl').open(encoding='utf-8') as f:
        for line in f:
            d=json.loads(line);docid=str(d['_id']);require(docid not in ids and docid in lookup,'unexpected ID')
            ids.add(docid);text=(d['title']+' '+d['text']).strip()
            key=digest(' '.join(text.split()).casefold().encode())
            row=lookup[docid]
            require(key==row['normalized_text_hash'],'text hash mismatch')
            split='test' if key in expectedtest else 'train'
            require(row['partition']==split,'frozen partition discrepancy')
            (train if split=='train' else test).append(text)
    require(ids==set(lookup) and len(train)==35000 and len(test)==15000,'corpus/split mismatch')
    # Input was exported sorted by ID; ensure it retains canonical ordering
    require([r['doc_id'] for r in rows]==sorted(lookup),'split not canonical order')
    print('[PASS] 50,000 unique documents; train=35,000 test=15,000; no previous ID/text overlap',flush=True)
    return train,test,meta
def represent(train,test):
    print('Fitting train-only TF-IDF...',flush=True)
    tf=TfidfVectorizer(max_features=20000,min_df=2,ngram_range=(1,2),sublinear_tf=True,dtype=np.float32)
    tr=tf.fit_transform(train);te=tf.transform(test)
    print('Fitting 128-component train-only SVD...',flush=True)
    svd=TruncatedSVD(n_components=DIM,n_iter=7,random_state=20261217)
    xtr=normalize(svd.fit_transform(tr)).astype(np.float32);xt=normalize(svd.transform(te)).astype(np.float32)
    require(np.isfinite(xtr).all() and np.isfinite(xt).all(),'nonfinite embeddings')
    info={'encoder':'train-only TF-IDF plus 128-component randomized SVD, L2 normalized','vocabulary':len(tf.vocabulary_),'explained_variance':float(svd.explained_variance_ratio_.sum()),'train':len(xtr),'test':len(xt),'dimension':DIM,'exact_normalized_text_groups':len(xtr)+len(xt),'zero_train':int(np.sum(np.linalg.norm(xtr,axis=1)==0)),'zero_test':int(np.sum(np.linalg.norm(xt,axis=1)==0))}
    print('Representation:',info,flush=True)
    return xtr,xt,info
def certify_batch(zp,c,g,aud,orig,sep):
    q,s,z,r,rb,en,zl=zp
    start=time.perf_counter();f,y=aud.certify(z,rb);mf,my=aud.certify(z,r);elapsed=time.perf_counter()-start
    t=time.perf_counter()
    ry,gap,L,B,i=scores(zl,g)
    ref=exact_ball(gap,L,i,ry,rb);measured=exact_ball(gap,L,i,ry,r)
    bo=(gap>0)&(gap*(1<<53)>en[:,None]*B);bo[i,ry]=True;box=bo.all(axis=1)
    oracle_seconds=time.perf_counter()-t
    require(np.array_equal(y,ry) and np.array_equal(f,ref),'scale API vs oracle discrepancy')
    require(np.array_equal(my,ry) and np.array_equal(mf,measured),'measured API vs oracle discrepancy')
    require((~f|box).all() and (~f|measured).all() and (~(box|measured)|(y==orig)).all(),'certificate soundness')
    t=time.perf_counter()
    ds=cdist(z,c,'sqeuclidean');fy=ds.argmin(1);fg=ds-ds[i,fy,None]
    sd=np.partition(np.sqrt(ds),1,axis=1)[:,:2];simple=sd[:,1]-sd[:,0]>2*rb
    bis=(fg>2*rb[:,None]*np.sqrt(sep[fy]));bis[i,fy]=True;bis=bis.all(1)
    fp_seconds=time.perf_counter()-t
    valid=(fy==ry)&ref
    row=dict(n=len(y),scale=int(f.sum()),measured=int(measured.sum()),box=int(box.sum()),changed=int((y!=orig).sum()),simple=int(simple.sum()),simple_false=int((simple&~valid).sum()),bisector=int(bis.sum()),bisector_false=int((bis&~valid).sum()),package_seconds=elapsed,oracle_seconds=oracle_seconds,baseline_combined_seconds=fp_seconds)
    return np.stack((y,f,mf,box,y!=orig)).astype(np.int32),row
def audit_frozen(x,fits,out,batch_size):
    n=len(x)
    configs={name:(c,geom(c),CentroidAuditor(c),cdist(c,c,'sqeuclidean')) for name,c in fits.items()}
    arrays={f'{name}_b{b}':np.empty((5,n),dtype=np.int32) for name in fits for b in BITS}
    pack_pre={b:(np.empty(x.shape,np.int16),np.empty(n,np.float64)) for b in BITS}
    rows={k:{**dict.fromkeys(COUNT_KEYS,0),**dict.fromkeys(TIME_KEYS,0.)} for k in arrays}
    for j in range(0,n,batch_size):
        k=min(j+batch_size,n); sl=slice(j,k);xb=x[sl];ox=limbs(xb)
        originals={}
        for name,(c,g,aud,sep) in configs.items():
            oy,*_=scores(ox,g);_,orig=aud.certify(xb,0)
            require(np.array_equal(orig,oy),'original label discrepancy')
            originals[name]=orig
        for b in BITS:
            prep=prepare(xb,b);pack_pre[b][0][sl]=prep[0];pack_pre[b][1][sl]=prep[1]
            for name,(c,g,aud,sep) in configs.items():
                key=f'{name}_b{b}'
                block,stat=certify_batch(prep,c,g,aud,originals[name],sep)
                arrays[key][:,sl]=block
                for metric,v in stat.items():rows[key][metric]+=v
        print(f'Audited held-out documents {k:,}/{n:,}; cases {k*len(fits)*len(BITS):,}',flush=True)
    arr=np.stack([np.logical_and.reduce([arrays[f'{name}_b{b}'][1].astype(bool) for name in fits]) for b in BITS])
    chosen=np.where(arr.any(0),arr.argmax(0)+4,0)
    storage={}
    for mode,ch in [('float32',np.zeros(n,dtype=int)),('fixed8',np.where(arr[4],8,0)),('fixed12',np.where(arr[8],12,0)),('adaptive',chosen)]:
        storage[mode]=write_pack(out/(mode+'.bin'),x,ch,pack_pre)
    storage['adaptive']['saving_vs_float32_percent']=100*(1-storage['adaptive']['bytes']/storage['float32']['bytes'])
    storage['adaptive']['saving_vs_fixed12_percent']=100*(1-storage['adaptive']['bytes']/storage['fixed12']['bytes'])
    storage['adaptive']['depth_histogram']={str(i):int((chosen==i).sum()) for i in np.unique(chosen)}
    require(all(r['n']==n for r in rows.values()),'incomplete audit')
    records=[]
    for K in KS:
        for seed in SEEDS:
            name=f'k{K}_s{seed}'
            if name not in fits:continue
            for b in BITS:records.append(dict(K=K,seed=seed,bits=b,**rows[f'{name}_b{b}']))
    summary={str(b):{metric:sum(r[metric] for r in records if r['bits']==b) for metric in COUNT_KEYS} for b in BITS}
    return arrays,chosen,storage,records,summary
def main(a):
    require(version('bargcc')=='0.1.9','wrong bargcc version')
    require(1<=a.batch_size<=2048,'batch size must be 1..2048')
    train,test,meta=load_inputs(a.subset,a.previous_split)
    if a.preflight:
        print('PREFLIGHT PASSED; no fitting or certification executed',flush=True);return
    out=a.output;out.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(a.subset/'split.csv',out/'split.csv')
    shutil.copyfile(a.subset/'subset_report.json',out/'subset_report.json')
    tr,x,info=represent(train,test);del train,test
    fits={}
    for K in KS:
        for seed in SEEDS:
            name=f'k{K}_s{seed}';start=time.perf_counter()
            km=KMeans(n_clusters=K,random_state=seed,n_init=10,max_iter=300).fit(tr)
            fits[name]=km.cluster_centers_.astype(np.float64)
            print(f'Fitted {name} in {time.perf_counter()-start:.2f} s',flush=True)
    # Preserve immutable numeric inputs before certification. Report only on success.
    np.savez_compressed(out/'frozen_inputs.npz',train=tr,test=x,**fits)
    arrays,chosen,storage,rows,summary=audit_frozen(x,fits,out,a.batch_size)
    require(len(rows)==135 and sum(r['n'] for r in rows)==2025000,'case count mismatch')
    with (out/'per_fit.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    np.savez_compressed(out/'numeric_replay.npz',train=tr,test=x,**fits,**arrays,chosen=chosen)
    report={'dataset':'SciFact-Open 50K deterministic additional-document subset','url':'https://github.com/dwadden/scifact-open','source_archive_sha256':ARCHIVE_HASH,'source_corpus_sha256':FULL_HASH,'corpus_sha256':CORPUS_HASH,'split_sha256':SPLIT_HASH,'previous_split_sha256':PREVIOUS_SPLIT_HASH,'representation':info,'seeds':SEEDS,'cluster_counts':KS,'fits':len(fits),'bit_depths':BITS,'batch_size':a.batch_size,'total_document_fit_depth_pairs':len(x)*len(fits)*len(BITS),'ball_policy_comparisons':2*len(x)*len(fits)*len(BITS),'exact_oracle_mismatches':0,'scale_api_positive_original_label_discrepancy':0,'storage':storage,'summary':summary,'environment':{'python':platform.python_version(),'platform':platform.platform(),**{p:version(p) for p in ['numpy','scipy','scikit-learn','bargcc','threadpoolctl']}},'scope':'Author-side evaluation on additional SciFact-Open documents. Fixed-centroid certification, not retrieval relevance, independent adoption, or independent observations across fits/depths. Timings descriptive: package_seconds includes two ball calls, baseline_combined_seconds excludes center-separation preparation, oracle excludes bounds construction; not comparable as a speedup.'}
    dump(out/'report.json',report);print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--subset',type=Path,required=True)
    p.add_argument('--previous-split',type=Path,required=True)
    p.add_argument('--output',type=Path,default=Path('replay50k'))
    p.add_argument('--batch-size',type=int,default=512)
    p.add_argument('--preflight',action='store_true')
    a=p.parse_args()
    with threadpool_limits(limits=1):main(a)
