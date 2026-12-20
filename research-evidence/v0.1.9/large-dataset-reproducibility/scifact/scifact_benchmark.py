# SPDX-License-Identifier: MIT
"""SciFact fixed-centroid certification; train-only TF-IDF/SVD; exact integer oracle.
Run without Python optimization; archive includes only numeric evidence, not texts."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
import argparse, csv, hashlib, json, math, platform, struct, time, urllib.request, zipfile
from fractions import Fraction as F
from importlib.metadata import version
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from bargcc import CentroidAuditor, storage_error_bounds
from threadpoolctl import threadpool_limits

URL='https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip'
SHA='536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165'
SEEDS=[11,23,37,47,59]; KS=[20,50,100]; BITS=list(range(4,13)); DIM=128
U=128
def require(c,msg):
    if not c: raise RuntimeError(msg)
def digest(x): return hashlib.sha256(x).hexdigest()
def sha(p): return digest(p.read_bytes())
def dump(p,d): p.write_text(json.dumps(d,indent=2)+'\n')
def acquisition(p):
    p.parent.mkdir(parents=True,exist_ok=True)
    if not p.exists():
        with urllib.request.urlopen(URL,timeout=180) as src, p.open('wb') as f:
            import shutil
            shutil.copyfileobj(src,f)
    require(sha(p)==SHA,'dataset archive hash mismatch')
    with zipfile.ZipFile(p) as z:
        require(z.testzip() is None,'bad dataset zip')
        raw=z.read('scifact/corpus.jsonl')
    docs=sorted([json.loads(line) for line in raw.splitlines()],key=lambda a:a['_id'])
    require(len(docs)==5183 and len({d['_id'] for d in docs})==5183,'wrong corpus')
    return docs,digest(raw)
def representation(docs,out,encoder):
    # Exact text duplicates are grouped so they cannot cross split; document IDs fixed.
    text=[(d['title']+' '+d['text']).strip() for d in docs]
    keys=[digest(' '.join(t.split()).casefold().encode()) for t in text]
    groups=sorted(set(keys))
    rng=np.random.default_rng(20261217)
    held=set(np.array(groups)[rng.permutation(len(groups))[:math.ceil(.3*len(groups))]])
    train=np.asarray([i for i,k in enumerate(keys) if k not in held])
    test=np.asarray([i for i,k in enumerate(keys) if k in held])
    require(not set(keys[i] for i in train)&set(keys[i] for i in test),'duplicate split leakage')
    if encoder=='tfidf':
        tf=TfidfVectorizer(max_features=20000,min_df=2,ngram_range=(1,2),sublinear_tf=True,dtype=np.float32)
        tr=tf.fit_transform([text[i] for i in train]); te=tf.transform([text[i] for i in test])
        svd=TruncatedSVD(n_components=DIM,n_iter=7,random_state=20261217)
        train_x=normalize(svd.fit_transform(tr)).astype(np.float32)
        test_x=normalize(svd.transform(te)).astype(np.float32)
        info={'encoder':'train-only TF-IDF plus 128-component randomized SVD, L2 normalized','vocabulary':len(tf.vocabulary_),'explained_variance':float(svd.explained_variance_ratio_.sum())}
    else:
        from sentence_transformers import SentenceTransformer
        model=SentenceTransformer('intfloat/e5-base-v2',revision=encoder,device='cpu')
        data=model.encode(['passage: '+t for t in text],batch_size=16,normalize_embeddings=True,convert_to_numpy=True,show_progress_bar=True).astype(np.float32)
        train_x,test_x=data[train],data[test]
        info={'encoder':'intfloat/e5-base-v2','model_revision':encoder,'max_seq_length':model.max_seq_length}
    require(np.isfinite(train_x).all() and np.isfinite(test_x).all(),'nonfinite embedding')
    info.update(train=len(train),test=len(test),dimension=train_x.shape[1],exact_normalized_text_groups=len(groups),zero_train=int(np.sum(np.linalg.norm(train_x,axis=1)==0)),zero_test=int(np.sum(np.linalg.norm(test_x,axis=1)==0)))
    with (out/'split.csv').open('w',newline='') as f:
        wr=csv.writer(f);wr.writerow(['doc_id','partition','normalized_text_hash'])
        for split,ids in [('train',train),('test',test)]:
            wr.writerows((docs[i]['_id'],split,keys[i]) for i in ids)
    return train_x,test_x,info
def units(a):
    v=np.ldexp(np.asarray(a,dtype=np.float64),U)
    require(np.isfinite(v).all() and np.all(v==np.trunc(v)) and np.array_equal(np.ldexp(v,-U),a),'reference unit outside exact range')
    return np.frompyfunc(int,1,1)(v)
def limbs(a):
    # binary64 products of integer limbs bounded by d * 2**40 < 2**53
    require(a.shape[1]<2**12,'dimension too large for exact limb sum')
    v=np.ldexp(np.asarray(a,dtype=np.float64),U);units(a)
    ret=[]
    while np.any(v):
        q=np.trunc(v/(1<<20));ret.append(v-q*(1<<20));v=q
    return ret or [np.zeros_like(v)]
def dot(a,b):
    out=0
    for k in reversed(range(len(a)+len(b)-1)):
        s=sum((x@b[k-i].T).astype(np.int64) for i,x in enumerate(a) if 0<=k-i<len(b))
        out=out*(1<<20)+s.astype(object)
    return out
def radius_up(num,den):
    r=math.sqrt(num/den)
    while F(r)**2<F(num,den):r=math.nextafter(r,math.inf)
    while r and F(math.nextafter(r,0.))**2>=F(num,den):r=math.nextafter(r,0.)
    return r
def prepare(x,b):
    m=(1<<(b-1))-1
    s=np.max(np.abs(x),axis=1).astype(float)/m
    s[s==0]=1.
    q=np.rint(x.astype(float)/s[:,None]).clip(-m,m).astype(np.int16);z=q.astype(float)*s[:,None]
    delta=units(x)-units(z); err=(delta*delta).sum(axis=1)
    su=units(s)
    # 2 epsilon = s*(1+8*m*2^-53), includes scale multiplication rounding.
    e_num=su*((1<<53)+8*m)
    require((np.abs(delta).max(1)*(1<<54)<=e_num).all(),'quantization containment failed')
    bounds=np.asarray([radius_up(int(n),1<<(2*U)) for n in err])
    scale=np.asarray([radius_up(int(n)*int(n)*x.shape[1],1<<(2*U+108)) for n in e_num])
    require((bounds<=scale).all(),'scale ball not enclosing measured ball')
    # Public helper cross-check across all rows at the central depth; reference avoids repeated Fraction loops.
    if b==8:require(np.array_equal(bounds,storage_error_bounds(x,z)),'measured-bound helper disagrees')
    return q,s,z,bounds,scale,e_num,limbs(z)
def geom(c):
    cl=limbs(c);A=dot(cl,cl);h=A.diagonal();L=h[:,None]+h[None,:]-2*A;cu=units(c)
    B=np.stack([np.abs(cu-v).sum(axis=1) for v in cu])
    return cl,h,L,B
def scores(xl,g):
    cl,h,L,B=g
    sc=h-2*dot(xl,cl);y=sc.argmin(axis=1);i=np.arange(len(y))
    gap=sc-sc[i,y,None]
    return y,gap,L[y],B[y],i
def exact_ball(gap,L,i,y,r):
    # Strict inequalities for all rivals; nominal tie makes certificate false.
    ru=units(r)[:,None]
    okay=(gap>0)&(gap*gap>4*ru*ru*L)
    okay[i,y]=True
    return okay.all(axis=1)
def write_pack(path,x,choices,prepared):
    # Record depth plus little-endian binary64 scale and packed unsigned codes; original float32 for depth==0.
    with path.open('wb') as f:
        f.write(struct.pack('<II',len(x),x.shape[1]))
        for i,b in enumerate(choices):
            b=int(b);f.write(bytes([b]))
            if b==0:f.write(np.asarray(x[i],dtype='<f4').tobytes())
            else:
                q,s=prepared[b][:2];u=(q[i].astype(np.int32)+(1<<(b-1))-1).astype(np.uint16)
                f.write(struct.pack('<d',s[i])); f.write(np.packbits(((u[:,None]>>np.arange(b-1,-1,-1))&1).astype(np.uint8).ravel()).tobytes())
    with path.open('rb') as f:
        require(struct.unpack('<II',f.read(8))==x.shape,'header mismatch')
        for i,b in enumerate(choices):
            b=int(b);require(f.read(1)==bytes([b]),'depth mismatch')
            if b==0: require(np.array_equal(np.frombuffer(f.read(4*x.shape[1]),'<f4'),x[i]),'float32 mismatch')
            else:
                q,s=prepared[b][:2];require(struct.unpack('<d',f.read(8))[0]==s[i],'scale mismatch')
                u=np.unpackbits(np.frombuffer(f.read((x.shape[1]*b+7)//8),np.uint8))[:x.shape[1]*b].reshape(x.shape[1],b)
                rr=(u@(1<<np.arange(b-1,-1,-1)) - ((1<<(b-1))-1)).astype(np.int16)
                require(np.array_equal(rr,q[i]),'code mismatch')
        require(not f.read(1),'unexpected data')
    return {'bytes':path.stat().st_size,'sha256':sha(path),'compressed':int(np.count_nonzero(choices)),'fallback':int(np.count_nonzero(choices==0))}
def run(args):
    require(version('bargcc')=='0.1.9','wrong bargcc version')
    out=args.output;out.mkdir(parents=True,exist_ok=True)
    docs,corpus_hash=acquisition(args.archive)
    tr,x,info=representation(docs,out,args.encoder)
    print('Representation:',info,flush=True)
    pre={b:prepare(x,b) for b in BITS}
    ox=limbs(x)
    fits={};flags={b:[] for b in BITS};rows=[]; arrays={}
    for K in KS:
        for seed in SEEDS:
            km=KMeans(n_clusters=K,random_state=seed,n_init=10,max_iter=300).fit(tr)
            c=km.cluster_centers_.astype(np.float64);name=f'k{K}_s{seed}';fits[name]=c
            geometry=geom(c);aud=CentroidAuditor(c)
            o_y,og,ol,ob,oi=scores(ox,geometry)
            _,orig=aud.certify(x,0)
            require(np.array_equal(orig,o_y),'original label discrepancy')
            for b in BITS:
                q,s,z,r,rb,en,zl=pre[b]
                start=time.perf_counter();f,y=aud.certify(z,rb);elapsed=time.perf_counter()-start
                t=time.perf_counter()
                ry,g,L,B,i=scores(zl,geometry)
                ref=exact_ball(g,L,i,ry,rb)
                measured=exact_ball(g,L,i,ry,r)
                # Box evaluated independently on exact scale bound.
                bo=(g>0)&(g*(1<<53)>en[:,None]*B)
                bo[i,ry]=True;box=bo.all(axis=1)
                oracle_seconds=time.perf_counter()-t
                require(np.array_equal(y,ry) and np.array_equal(f,ref),'scale API vs oracle mismatch')
                mf,my=aud.certify(z,r)
                require(np.array_equal(mf,measured) and np.array_equal(my,ry),'measured API vs oracle mismatch')
                require((~f|box).all() and (~f|measured).all() and (~(box|measured)|(y==orig)).all(),'certificate soundness')
                t=time.perf_counter();ds=cdist(z,c,'sqeuclidean');fy=ds.argmin(1);fg=ds-ds[i,fy,None]
                distances=np.sqrt(ds)
                sd=np.partition(distances,1,axis=1)[:,:2]
                simple=sd[:,1]-sd[:,0]>2*rb
                sep=cdist(c,c,'sqeuclidean')
                bis=(fg>2*rb[:,None]*np.sqrt(sep[fy]));bis[i,fy]=True;bis=bis.all(1)
                fp_seconds=time.perf_counter()-t
                valid=(fy==ry)&ref
                flags[b].append(f.copy())
                arrays[name+'_b'+str(b)]=np.stack((y,f,mf,box,y!=orig)).astype(np.int32)
                rows.append(dict(K=K,seed=seed,bits=b,n=len(x),scale=int(f.sum()),measured=int(measured.sum()),box=int(box.sum()),changed=int((y!=orig).sum()),simple=int(simple.sum()),simple_false=int((simple&~valid).sum()),bisector=int(bis.sum()),bisector_false=int((bis&~valid).sum()),package_seconds=elapsed,oracle_seconds=oracle_seconds,baseline_combined_seconds=fp_seconds))
            print(name,'complete',len(rows),'configurations',flush=True)
    with (out/'per_fit.csv').open('w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    arr=np.stack([np.stack(flags[b]).all(axis=0) for b in BITS])
    chosen=np.where(arr.any(axis=0),arr.argmax(axis=0)+4,0)
    storage={}
    for mode,choices in [('float32',np.zeros(len(x),dtype=int)),('fixed8',np.where(arr[4],8,0)),('fixed12',np.where(arr[8],12,0)),('adaptive',chosen)]:
        storage[mode]=write_pack(out/(mode+'.bin'),x,choices,pre)
    storage['adaptive']['saving_vs_float32_percent']=100*(1-storage['adaptive']['bytes']/storage['float32']['bytes'])
    storage['adaptive']['saving_vs_fixed12_percent']=100*(1-storage['adaptive']['bytes']/storage['fixed12']['bytes'])
    storage['adaptive']['depth_histogram']={str(i):int((chosen==i).sum()) for i in np.unique(chosen)}
    # Reconstructed codes were reread and matched exactly. All chosen flag rows
    # have already passed released API and integer oracle on all 15 fitted models.
    for i,b in enumerate(chosen):
        if b:require(arr[b-4,i],'adaptive decision not certified by all fits')
    np.savez_compressed(out/'numeric_replay.npz',train=tr,test=x,**fits,**arrays,chosen=chosen)
    summary={}
    for b in BITS:
        rr=[r for r in rows if r['bits']==b]
        summary[str(b)]={key:sum(r[key] for r in rr) for key in ['n','scale','measured','box','changed','simple','simple_false','bisector','bisector_false']}
    report={'dataset':'BEIR SciFact corpus','url':URL,'archive_sha256':SHA,'corpus_sha256':corpus_hash,'representation':info,'seeds':SEEDS,'cluster_counts':KS,'fits':len(fits),'bit_depths':BITS,'total_document_fit_depth_pairs':len(x)*len(fits)*len(BITS),'exact_oracle_mismatches':0,'scale_api_positive_original_label_discrepancy':0,'storage':storage,'summary':summary,'environment':{'python':platform.python_version(),'platform':platform.platform(),**{p:version(p) for p in ['numpy','scipy','scikit-learn','bargcc','threadpoolctl']}},'scope':'Internal source-independent dataset validation; no external researcher replication, RAG accuracy, refitting guarantee, retrieval latency, or independent samples over fits/depths. Timings exclude preprocessing, bounds, and index overhead; baseline combined timing is descriptive, not a fair speedup.'}
    dump(out/'report.json',report)
    print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--archive',type=Path,default=Path('data/scifact.zip'));ap.add_argument('--output',type=Path,default=Path('results'));ap.add_argument('--encoder',default='tfidf',help='tfidf or exact Hugging Face commit for optional E5 model');a=ap.parse_args()
    with threadpool_limits(limits=1):run(a)
