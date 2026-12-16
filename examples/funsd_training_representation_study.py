# SPDX-FileCopyrightText: 2026 Debmalya Ray
# SPDX-License-Identifier: MIT

"""Exploratory FUNSD representation study; official test files are never read.
Run from any directory. Requires numpy, scikit-learn, Pillow and bargcc==0.1.4.
Validation labels are evaluation/model-selection only, not fitting inputs.
"""
import argparse
import hashlib
import importlib.metadata as md
import json
import platform
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.preprocessing import StandardScaler

LABELS = ('header', 'question', 'answer', 'other')


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read_training(root):
    folder = root / 'training_data'
    if not folder.is_dir():
        folder = root / 'dataset' / 'training_data'
    paths = sorted(p for p in (folder / 'annotations').glob('*.json') if not p.name.startswith('._'))
    images = {p.stem:p for p in (folder / 'images').glob('*.png') if not p.name.startswith('._')}
    if len(paths) != 149 or set(p.stem for p in paths) != set(images):
        raise ValueError('Expected 149 matching training JSON/PNG pairs')
    rows, hashes, skipped = [], {}, 0
    for p in paths:
        ip = images[p.stem]
        hashes['annotations/'+p.name] = digest(p)
        hashes['images/'+ip.name] = digest(ip)
        with Image.open(ip) as im:
            gray = im.convert('L'); w,h = gray.size
            for e in json.loads(p.read_text(encoding='utf-8-sig'))['form']:
                x0,y0,x1,y1 = map(int,e['box'])
                x0,x1 = max(0,min(w,x0)),max(0,min(w,x1))
                y0,y1 = max(0,min(h,y0)),max(0,min(h,y1))
                if x1 <= x0 or y1 <= y0:
                    skipped += 1; continue
                geom = [x0/w,y0/h,x1/w,y1/h,(x1-x0)/w,(y1-y0)/h,(x0+x1)/(2*w),(y0+y1)/(2*h),(x1-x0)*(y1-y0)/(w*h)]
                visual = np.asarray(gray.crop((x0,y0,x1,y1)).resize((12,8),Image.Resampling.BILINEAR), dtype=float).ravel()/255.
                rows.append((p.stem,str(e['text']),geom,visual,LABELS.index(e['label'])))
    if not rows: raise ValueError('No valid entities')
    return rows,hashes,skipped


def scale(x, fit):
    z = StandardScaler().fit(x[fit]).transform(x)
    return z / np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1.)


def text_features(texts,fit,kind):
    options = dict(analyzer='char',ngram_range=(2,4)) if kind=='char' else dict(analyzer='word',ngram_range=(1,2),token_pattern=r'(?u)\b\w+\b')
    tf = TfidfVectorizer(**options,min_df=2,max_features=10000,sublinear_tf=True)
    tf.fit([texts[i] for i in fit]); x = tf.transform(texts)
    d = min(64,x.shape[1]-1,len(fit)-1)
    if d < 1: raise ValueError('Insufficient text vocabulary for '+kind)
    return scale(TruncatedSVD(n_components=d,random_state=0).fit(x[fit]).transform(x),fit)


def study(rows,seeds,fuse):
    docs = np.array([r[0] for r in rows]); ids = np.unique(docs)
    if len(ids)<4: raise ValueError('Too few documents')
    texts=[r[1] for r in rows]; y=np.array([r[4] for r in rows])
    layout=np.array([r[2] for r in rows]); visual=np.array([r[3] for r in rows])
    runs=[]
    for seed in seeds:
        shuffled=np.random.default_rng(seed).permutation(ids)
        nv=max(1,round(.2*len(ids))); vd=shuffled[:nv]; td=shuffled[nv:]
        fit=np.flatnonzero(np.isin(docs,td)); val=np.flatnonzero(np.isin(docs,vd))
        if len(fit)<4 or len(val)<2: raise ValueError('Too few entities')
        assert not set(docs[fit]) & set(docs[val])
        c=text_features(texts,fit,'char'); w=text_features(texts,fit,'word')
        # Equal text-component norm budget; this is not width scaling.
        cw=np.concatenate([c,w],axis=1)/np.sqrt(2.)
        l=scale(layout,fit); v=scale(visual,fit)
        configs={'char_text':[c],'word_text':[w],'combined_text':[cw], 'layout':[l], 'visual':[v],
                 'baseline_char_layout_visual':[c,l,v],'word_layout_visual':[w,l,v],'combined_layout_visual':[cw,l,v]}
        out={}
        for name,views in configs.items():
            mask=np.ones((len(rows),len(views)),dtype=bool)
            z,_,_=fuse(views,mask,kappa=0.)
            model=KMeans(n_clusters=4,n_init=10,random_state=seed).fit(z[fit]); pred=model.predict(z[val])
            out[name]={'ari':float(adjusted_rand_score(y[val],pred)), 'nmi':float(normalized_mutual_info_score(y[val],pred)),
                       'cluster_counts':np.bincount(pred,minlength=4).tolist(),'view_widths':[a.shape[1] for a in views]}
        runs.append({'seed':seed,'fit_documents':sorted(td.tolist()),'validation_documents':sorted(vd.tolist()),'fit_entities':len(fit),'validation_entities':len(val),'metrics':out})
        print(f'Seed {seed}: {len(td)} fit documents, {len(vd)} validation documents',flush=True)
    summary={}
    for name in runs[0]['metrics']:
        summary[name]={m:{'mean':float(np.mean([r['metrics'][name][m] for r in runs])), 'min':min(r['metrics'][name][m] for r in runs),'max':max(r['metrics'][name][m] for r in runs)} for m in ('ari','nmi')}
    return runs,summary


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--data-dir',type=Path,required=True); p.add_argument('--output',type=Path,required=True); p.add_argument('--seeds',nargs='+',type=int,default=[11,23,42,47,59]); a=p.parse_args()
    if a.output.exists(): p.error('Output exists; choose a new filename')
    if len(set(a.seeds))!=len(a.seeds) or any(s<0 or s>=2**32 for s in a.seeds): p.error('Use unique 32-bit nonnegative seeds')
    import bargcc
    if bargcc.__version__!='0.1.4' or md.version('bargcc')!='0.1.4': p.error('Requires bargcc 0.1.4')
    rows,hashes,skipped=read_training(a.data_dir)
    runs,summary=study(rows,a.seeds,bargcc.fuse_blocks)
    package=Path(bargcc.__file__).resolve().parent
    result={'protocol':{'scope':'Exploratory, clean complete-view uniform fusion only; official testing partition not accessed; preprocessing and KMeans fit only on fit documents; validation labels used only to score/select representations; repeated splits overlap; no independent significance claim','seeds':a.seeds,'validation_document_fraction':.2,'clusters':4,'selection_metric':'mean validation ARI; NMI secondary; prefer baseline if tied'},'dataset':{'training_documents':149,'valid_entities':len(rows),'skipped_boxes':skipped,'training_file_sha256':hashes},'provenance':{'script_sha256':digest(Path(__file__)),'package_source_sha256':{f.relative_to(package).as_posix():digest(f) for f in sorted(package.rglob('*.py'))},'environment':{'python':platform.python_version(),**{x:md.version(x) for x in ('bargcc','numpy','scikit-learn','Pillow')}}},'runs':runs,'summary':summary}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x',encoding='utf-8') as f: json.dump(result,f,indent=2,allow_nan=False); f.write('\n')
    print('\nConfiguration                         Mean ARI      Mean NMI')
    for name,s in sorted(summary.items(),key=lambda item:-item[1]['ari']['mean']): print(f'{name:36s} {s["ari"]["mean"]:11.6f} {s["nmi"]["mean"]:13.6f}')
    print('TRAINING-DOCUMENT VALIDATION COMPLETE; no official test results generated')


if __name__=='__main__': main()
