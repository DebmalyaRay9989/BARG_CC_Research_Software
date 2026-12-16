# SPDX-FileCopyrightText: 2026 Debmalya Ray
# SPDX-License-Identifier: MIT

"""Pre-specified real-document benchmark; labels used only in evaluation.
Requires installed bargcc==0.1.6.post1. --smoke uses synthetic toy documents.
"""
import argparse, csv, hashlib, json, platform, sys, time, sqlite3, tempfile, os, shutil, gc, joblib
from collections import Counter
from pathlib import Path
from importlib.metadata import version
import numpy as np
import scipy
import sklearn
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from threadpoolctl import threadpool_limits

SEEDS = (101,103,107,109,113)
RHO = .1
PROTOCOL = "V3.5.2-checkpointed-disk-vocabulary"
PARENT_SHA = "71320e6677572914df44da77bedf6d31375c6049b42d567e2c63afbf9d5f2124"
MIRROR = None
CHECKPOINT = None
KEY = None
BATCH = 64
METHODS = ('word_only','char_only','uniform','gated_half','gated_full','shuffled_half')
SCENARIOS = [('clean',None,0.)]+[(f'{view}_{p:.2f}',view,p) for view in ('word','char') for p in (.15,.35,.60)]

def dataset(smoke, data_home):
    if smoke:
        groups = ['space rocket orbit satellite','hockey puck goalie rink','computer graphics pixel image']
        def make(n):
            return [groups[i%3]+f' common topic sample extra {i%7} example' for i in range(n)]
        return make(60), make(30), np.arange(30)%3, 3, 'SYNTHETIC_SMOKE_ONLY'
    kw = dict(data_home=str(data_home), remove=('headers','footers','quotes'), shuffle=True,random_state=42)
    tr=fetch_20newsgroups(subset='train',**kw); te=fetch_20newsgroups(subset='test',**kw)
    if tr.target_names != te.target_names: raise RuntimeError('target mapping mismatch')
    return tr.data,te.data,np.asarray(te.target),len(te.target_names),'20newsgroups_all_categories'

def fingerprint(docs):
    h=hashlib.sha256()
    for s in docs:
        b=s.encode('utf-8',errors='surrogatepass'); h.update(len(b).to_bytes(8,'big')); h.update(b)
    return h.hexdigest()

def sha(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def atomic_write(path, data):
    tmp = path.with_name(path.name+'.tmp')
    with tmp.open('wb') as f:
        f.write(data); f.flush(); os.fsync(f.fileno())
    os.replace(tmp,path)

def atomic_copy(src,dst):
    tmp=dst.with_name(dst.name+'.tmp')
    shutil.copyfile(src,tmp)
    os.replace(tmp,dst)

def mirror_file(p):
    if MIRROR is not None:
        atomic_copy(p, MIRROR/p.name)

def restore(p):
    if not p.exists() and MIRROR is not None and (MIRROR/p.name).exists():
        atomic_copy(MIRROR/p.name,p)

def checkpoint_json(p, obj):
    atomic_write(p,json.dumps(obj,allow_nan=False).encode('utf-8')); mirror_file(p)

def load_json(p):
    restore(p)
    return json.loads(p.read_text()) if p.exists() else None

def checkpoint_model(p, obj):
    tmp=p.with_name(p.name+'.tmp')
    joblib.dump(obj,tmp,compress=3); os.replace(tmp,p)
    checkpoint_json(p.with_suffix('.sha.json'), {'sha256':sha(p), 'key':KEY})
    mirror_file(p)

def load_model(p):
    restore(p); info=load_json(p.with_suffix('.sha.json'))
    if not p.exists() or not info or info.get('key')!=KEY or info.get('sha256')!=sha(p):
        return None
    # Only load checkpoints created by this notebook in a trusted private directory.
    return joblib.load(p)

def snapshot_db(db,path):
    if MIRROR is not None:
        snap=path.with_suffix('.snapshot')
        with sqlite3.connect(snap) as dest:
            db.backup(dest)
        # close explicitly: sqlite context manager commits but does not close
        dest.close()
        atomic_copy(snap,MIRROR/path.name); snap.unlink()

def disk_vocabulary(vec, docs, scratch):
    analyzer=vec.build_analyzer()
    kind=vec.analyzer
    path=Path(scratch)/f'vocab_{kind}.sqlite3'
    restore(path)
    db=sqlite3.connect(path)
    try:
        db.execute('PRAGMA cache_size=-16384'); db.execute('PRAGMA temp_store=FILE')
        db.execute('CREATE TABLE IF NOT EXISTS terms(term BLOB PRIMARY KEY, df INTEGER NOT NULL, tf INTEGER NOT NULL) WITHOUT ROWID')
        db.execute('CREATE TABLE IF NOT EXISTS state(id INTEGER PRIMARY KEY CHECK(id=1), key TEXT NOT NULL, done INTEGER NOT NULL)')
        db.execute('INSERT OR IGNORE INTO state VALUES(1,?,0)',(KEY,)); db.commit()
        key,done=db.execute('SELECT key,done FROM state WHERE id=1').fetchone()
        if key!=KEY or not 0<=done<=len(docs): raise ValueError('Incompatible vocabulary checkpoint')
        print(f'  Resume {kind}: {done}/{len(docs)} committed documents',flush=True)
        sql='INSERT INTO terms VALUES (?,1,?) ON CONFLICT(term) DO UPDATE SET df=df+1,tf=tf+excluded.tf'
        for i in range(done,len(docs)):
            counts=Counter(analyzer(docs[i]))
            db.executemany(sql,((term.encode('utf-8','surrogatepass'),n) for term,n in counts.items()))
            del counts
            if (i+1)%64==0 or i+1==len(docs):
                db.execute('UPDATE state SET done=? WHERE id=1',(i+1,)); db.commit()
            if (i+1)%512==0 or i+1==len(docs):
                print(f'  Vocabulary counts: {i+1}/{len(docs)} documents',flush=True)
                snapshot_db(db,path)
        # same lexical ordering, floating count dtype and argsort tie rule as V3.5.1
        query='SELECT term,tf FROM terms WHERE df>=? ORDER BY term'
        n=db.execute('SELECT count(*) FROM terms WHERE df>=?',(vec.min_df,)).fetchone()[0]
        if n==0: raise ValueError('No features after min_df')
        freq=np.fromiter((tf for _,tf in db.execute(query,(vec.min_df,))),dtype=np.float64,count=n)
        keep=np.ones(n,dtype=bool)
        if n>vec.max_features:
            keep[:]=False; keep[(-freq).argsort()[:vec.max_features]]=True
        vocab={}
        for i,(term,_) in enumerate(db.execute(query,(vec.min_df,))):
            if keep[i]: vocab[term.decode('utf-8','surrogatepass')]=len(vocab)
        print(f'  Eligible terms: {n}; retained: {len(vocab)}',flush=True)
        return vocab
    finally: db.close()

class View:
    def __init__(self, kind, smoke, scratch=None):
        self.kind=kind
        self.scratch=scratch
        self.vec=TfidfVectorizer(analyzer='word' if kind=='word' else 'char',ngram_range=(1,2) if kind=='word' else (3,5),min_df=2,max_features=20000 if kind=='word' else 30000,sublinear_tf=True,dtype=np.float64)
        self.dim=4 if smoke else 64
    def fit(self,docs):
        print(f"START {self.kind}: disk-backed vocabulary",flush=True)
        self.vec.set_params(vocabulary=disk_vocabulary(self.vec, docs, self.scratch))
        print(f"START {self.kind}: fixed-vocabulary TF-IDF",flush=True)
        x=self.vec.fit_transform(docs)
        print(f"PASS {self.kind}: TF-IDF {x.shape}; nnz={x.nnz}",flush=True)
        self.svd=TruncatedSVD(n_components=min(self.dim,x.shape[1]-1,x.shape[0]-1),n_iter=7,random_state=42)
        print(f"START {self.kind}: SVD",flush=True)
        a=self.svd.fit_transform(x)
        del x
        self.ref=np.sort(np.linalg.norm(a,axis=1))
        print(f"PASS {self.kind}: SVD {a.shape}",flush=True)
        return self.embed(a)
    def embed(self,a):
        energy=np.linalg.norm(a,axis=1)
        score=np.searchsorted(self.ref,energy,side='right')/len(self.ref)
        score=np.where(energy>0,score,0.)
        return normalize(a),score.astype(float)
    def transform(self,docs):
        print(f"START {self.kind}: batched transform ({len(docs)} documents)",flush=True)
        pieces=[self.embed(self.svd.transform(self.vec.transform(docs[i:i+BATCH]))) for i in range(0,len(docs),BATCH)]
        return np.vstack([z for z,s in pieces]),np.concatenate([s for z,s in pieces])

def degrade(docs, rows, rate, seed):
    # Same selected rows and nested random character substitutions across levels.
    # Only the designated feature extraction stream sees this corrupted text.
    rng=np.random.default_rng(seed); out=list(docs)
    for i in rows:
        s=docs[i]; a=list(s)
        u=rng.random(len(a)); repl=rng.integers(0,26,len(a))
        for j,c in enumerate(a):
            if c.isalnum() and u[j]<rate: a[j]=chr(97+int(repl[j]))
        out[i]=''.join(a)
    return out

def shuffled(s,seed):
    rng=np.random.default_rng(seed)
    return np.column_stack([rng.permutation(s[:,i]) for i in range(s.shape[1])])

def fused(method,blocks,scores,seed, fuse_blocks, cap):
    if method=='word_only': return blocks[0]
    if method=='char_only': return blocks[1]
    if method=='shuffled_half': scores=shuffled(scores,seed)
    k={'uniform':0.,'gated_half':.5*cap,'gated_full':cap,'shuffled_half':.5*cap}[method]
    z,_,_=fuse_blocks(blocks,np.ones(scores.shape,dtype=bool),scores,kappa=k,rho=RHO,dimension_balance=True,row_normalize=False)
    return z

def metric(y,p,idx=None):
    if idx is not None: y,p=y[idx],p[idx]
    return float(adjusted_rand_score(y,p)),float(normalized_mutual_info_score(y,p))

def write_csv(path,rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def run(args):
    import bargcc
    from bargcc import fuse_blocks, certified_strength
    if getattr(bargcc,'__version__',None)!='0.1.6.post1': raise RuntimeError('Install exact bargcc==0.1.6.post1')
    # Require actual installed distribution in real run, not an accidental source checkout.
    if not args.smoke and version('bargcc')!='0.1.6.post1': raise RuntimeError('Wrong installed distribution')
    global CHECKPOINT, MIRROR, KEY
    out=Path(args.output).resolve(); out.mkdir(parents=True,exist_ok=False)
    CHECKPOINT=Path(args.checkpoint).resolve(); CHECKPOINT.mkdir(parents=True,exist_ok=True)
    MIRROR=Path(args.mirror).resolve() if args.mirror else None
    if MIRROR is not None:
        if MIRROR==CHECKPOINT: raise ValueError('Mirror must differ from local checkpoint directory')
        MIRROR.mkdir(parents=True,exist_ok=True)
    tr,te,y,k,ds=dataset(args.smoke,Path(args.data_home).resolve())
    if not args.smoke and (len(tr),len(te),k)!=(11314,7532,20): raise ValueError('Unexpected dataset size')
    identity=dict(protocol=PROTOCOL, script_sha256=sha(Path(__file__)), parent_sha256=PARENT_SHA,
        train_text_sha256=fingerprint(tr),test_text_sha256=fingerprint(te),
        test_label_sha256=hashlib.sha256(np.asarray(y,dtype='<i8').tobytes()).hexdigest(),
        smoke=args.smoke, python=sys.version,numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,
        joblib=joblib.__version__,bargcc=bargcc.__version__,platform=platform.platform(),machine=platform.machine(),
        pip_freeze_sha256=hashlib.sha256(args.freeze.encode()).hexdigest())
    KEY=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    # Separate namespace for each dataset/code/environment combination; never mix incompatible caches.
    CHECKPOINT=CHECKPOINT/KEY; CHECKPOINT.mkdir(exist_ok=True)
    if MIRROR is not None:
        MIRROR=MIRROR/KEY; MIRROR.mkdir(exist_ok=True)
    checkpoint_json(CHECKPOINT/'identity.json',identity)
    views=[View('word',args.smoke,CHECKPOINT),View('char',args.smoke,CHECKPOINT)]
    train=[]; clean=[]
    for v in views:
        p=CHECKPOINT/f'view_{v.kind}.joblib'
        saved=load_model(p)
        if saved is None:
            t=v.fit(tr); c=v.transform(te)
            saved=(v.vec,v.svd,v.ref,t,c)
            checkpoint_model(p,saved)
        else:
            print(f'RESUMED completed {v.kind} feature stage',flush=True)
        v.vec,v.svd,v.ref,t,c=saved
        train.append(t); clean.append(c)
        gc.collect()
    Xtr=[x[0] for x in train]; Str=np.column_stack([x[1] for x in train]); cap=certified_strength(RHO,2)
    seeds=SEEDS[:1] if args.smoke else SEEDS
    rows=[]; diagnostics=[]
    for seed in seeds:
        sp=CHECKPOINT/f'seed_{seed}.json'
        prev=load_json(sp)
        if prev is not None:
            if prev.get('key')!=KEY or prev.get('seed')!=seed or len(prev.get('rows',[]))!=42 or len(prev.get('diagnostics',[]))!=14:
                raise ValueError(f'Invalid seed checkpoint {seed}; remove it from local and mirror before retrying')
            rows.extend(prev['rows']); diagnostics.extend(prev['diagnostics'])
            print(f'RESUMED completed seed {seed}',flush=True)
            continue
        row_start=len(rows); diag_start=len(diagnostics)
        rng=np.random.default_rng(seed+10000)
        affected=np.sort(rng.choice(len(te),size=max(1,int(.30*len(te))),replace=False))
        models={}; train_times={}
        for m in METHODS:
            print(f'{seed} fitting {m}',flush=True)
            t=time.perf_counter(); z=fused(m,Xtr,Str,seed+5000,fuse_blocks,cap)
            models[m]=KMeans(n_clusters=k,n_init=10,random_state=seed,algorithm='lloyd').fit(z)
            train_times[m]=time.perf_counter()-t
        for scenario,view,rate in SCENARIOS:
            rep=list(clean)
            if view is not None:
                j=0 if view=='word' else 1
                rep[j]=views[j].transform(degrade(te,affected,rate,seed+20000))
            X=[x[0] for x in rep]; S=np.column_stack([x[1] for x in rep])
            for j,kind in enumerate(('word','char')):
                diagnostics.append(dict(seed=seed,scenario=scenario,view=kind,mean_score=float(S[:,j].mean()),mean_score_affected=float(S[affected,j].mean()),mean_score_clean_same_rows=float(clean[j][1][affected].mean()),zero_embedding_rows=int(np.sum(np.linalg.norm(X[j],axis=1)==0))))
            for m in METHODS:
                t=time.perf_counter(); z=fused(m,X,S,seed+6000,fuse_blocks,cap); p=models[m].predict(z); elapsed=time.perf_counter()-t
                ari,nmi=metric(y,p); a_ari,a_nmi=metric(y,p,affected)
                rows.append(dict(seed=seed,scenario=scenario,method=m,n_test=len(y),affected_rows=len(affected) if view else 0,ari=ari,nmi=nmi,ari_selected_subset=a_ari,nmi_selected_subset=a_nmi,fit_seconds=train_times[m],fusion_predict_seconds=elapsed))
            print(f'{seed} {scenario}: completed',flush=True)
        checkpoint_json(sp,dict(key=KEY,seed=seed,rows=rows[row_start:],diagnostics=diagnostics[diag_start:]))
        print(f'CHECKPOINT: seed {seed} saved',flush=True)
    summary=[]
    for scenario,_,_ in SCENARIOS:
        base={r['seed']:r for r in rows if r['scenario']==scenario and r['method']=='uniform'}
        for m in METHODS:
            rr=[r for r in rows if r['scenario']==scenario and r['method']==m]
            delta=[r['ari']-base[r['seed']]['ari'] for r in rr]
            summary.append(dict(scenario=scenario,method=m,n_seeds=len(rr),mean_ari=float(np.mean([r['ari'] for r in rr])),mean_nmi=float(np.mean([r['nmi'] for r in rr])),paired_ari_gain_vs_uniform=float(np.mean(delta)),min_paired_gain=float(min(delta)),max_paired_gain=float(max(delta)),mean_fit_seconds=float(np.mean([r['fit_seconds'] for r in rr])),mean_fusion_predict_seconds=float(np.mean([r['fusion_predict_seconds'] for r in rr]))))
    write_csv(out/'per_seed.csv',rows);write_csv(out/'summary.csv',summary);write_csv(out/'score_diagnostics.csv',diagnostics)
    meta=dict(protocol=PROTOCOL,parent_v351_sha256=PARENT_SHA,checkpoint_key=KEY,checkpoint_identity=identity,transform_batch_size=BATCH,original_script_sha256='2039d9a058ee0700fade9a4f92ac553cbf8044c0fc22cddf94dfc4c28c41c735',dataset=ds,n_train=len(tr),n_test=len(te),n_clusters=k,train_text_sha256=fingerprint(tr),test_text_sha256=fingerprint(te),test_label_sha256=hashlib.sha256(np.asarray(y,dtype='<i8').tobytes()).hexdigest(),seeds=list(seeds),rho=RHO,kappa_cap=cap,scenarios=SCENARIOS,methods=METHODS,primary_method='gated_half',primary_comparator='uniform',platform=platform.platform(),python=sys.version,numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,bargcc=bargcc.__version__,bargcc_module=str(bargcc.__file__),script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),scope='Labels used only after prediction for ARI/NMI; cluster count from known benchmark categories. Train-only fitting; fixed clean-trained centroids per method; repeated seeds on same test set, not independent datasets. Corruption artificial; views derived from the same text. Retained projection energy percentile is a heuristic, not calibrated reliability. V3.5.1 uses disk-backed vocabulary counting and batched held-out transformation; floating-point equivalence is not guaranteed. Timings exclude text encoding and score computation; not end-to-end. Checkpointed runs may combine sessions/hosts; do not use as controlled timing evidence. No certification claim for changing feature blocks.',smoke=args.smoke)
    (out/'metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    print(f'COMPLETE: {len(rows)} evaluations, {len(summary)} summary rows; {out}')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--data-home',default='data_cache');p.add_argument('--smoke',action='store_true');p.add_argument('--checkpoint',required=True);p.add_argument('--mirror');a=p.parse_args()
    import subprocess
    a.freeze=subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True)
    with threadpool_limits(limits=1): run(a)
