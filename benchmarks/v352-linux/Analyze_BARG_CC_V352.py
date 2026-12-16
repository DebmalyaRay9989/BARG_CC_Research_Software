# SPDX-FileCopyrightText: 2026 Debmalya Ray
# SPDX-License-Identifier: MIT

"""BARG-CC V3.5.2 descriptive analysis. Python 3.11+, standard library only.
Usage: python Analyze_BARG_CC_V352.py RESULTS.zip [--output NEW_DIRECTORY]
Validates original protocol and archive manifest before any analysis.
No execution of code from the input ZIP, no significance or certification claims.
"""
import argparse, csv, io, itertools, json, math, re, statistics, sys, zipfile
from pathlib import Path

SEEDS = (101, 103, 107, 109, 113)
METHODS = ('word_only','char_only','uniform','gated_half','gated_full','shuffled_half')
SCENARIOS = [('clean',None,0.0)] + [(f'{v}_{p:.2f}',v,p) for v in ('word','char') for p in (.15,.35,.60)]
SCRIPT_SHA = '7c1caa2c7e8cf1d68fb23c5695f50125c2ff9d79317cb4aff3308450c34a149e'
FILES = ('metadata.json','per_seed.csv','summary.csv','score_diagnostics.csv','pip_freeze.txt')


def read_bundle(path):
    if path.is_dir():
        return {f:(path/f).read_text(encoding='utf-8-sig') for f in FILES}
    with zipfile.ZipFile(path) as z:
        if z.testzip() is not None:
            raise ValueError('ZIP CRC check failed')
        data={}
        for f in FILES:
            candidates=[i for i in z.infolist() if not i.is_dir() and Path(i.filename).name==f]
            if len(candidates)!=1: raise ValueError(f'Expected exactly one {f}, got {len(candidates)}')
            data[f]=z.read(candidates[0]).decode('utf-8-sig')
        return data


def audit(path):
    d=read_bundle(path); meta=json.loads(d['metadata.json']); count=0
    def ck(ok,msg):
        nonlocal count
        if not ok: raise ValueError(msg)
        count+=1
    def number(row,k,lo=-math.inf,hi=math.inf):
        x=float(row[k]);ck(math.isfinite(x) and lo<=x<=hi,f'Invalid {k}: {x}');return x
    def equal(a,b,msg):ck(math.isclose(a,b,rel_tol=1e-9,abs_tol=1e-10),msg)
    def table(name):return list(csv.DictReader(io.StringIO(d[name])))
    def index(rows,key,expected,name):
        out={}
        for r in rows:
            k=key(r);ck(k not in out,f'Duplicate {name} key {k}');out[k]=r
        ck(set(out)==set(expected),f'{name} missing/unexpected keys: {set(expected)-set(out)} / {set(out)-set(expected)}');return out
    for k,v in dict(protocol='V3.5.2-checkpointed-disk-vocabulary',parent_v351_sha256='71320e6677572914df44da77bedf6d31375c6049b42d567e2c63afbf9d5f2124',transform_batch_size=64,original_script_sha256='2039d9a058ee0700fade9a4f92ac553cbf8044c0fc22cddf94dfc4c28c41c735',dataset='20newsgroups_all_categories',n_train=11314,n_test=7532,n_clusters=20,bargcc='0.1.6.post1',smoke=False,seeds=list(SEEDS),methods=list(METHODS),scenarios=[list(s) for s in SCENARIOS],primary_method='gated_half',primary_comparator='uniform',script_sha256=SCRIPT_SHA).items():
        ck(meta.get(k)==v,f'Unexpected metadata {k}: {meta.get(k)!r}')
    equal(float(meta['rho']),.1,'rho mismatch');equal(float(meta['kappa_cap']),.5*math.log(9),'cap mismatch')
    for k in ('train_text_sha256','test_text_sha256','test_label_sha256'):ck(bool(re.fullmatch('[0-9a-f]{64}',meta[k])),f'Invalid hash format: {k}')
    ck(bool(d['pip_freeze.txt'].strip()),'Empty environment record')
    import hashlib
    ident=meta['checkpoint_identity']
    ck(hashlib.sha256(json.dumps(ident,sort_keys=True).encode()).hexdigest()==meta['checkpoint_key'],'Checkpoint identity mismatch')
    for k in ('protocol','script_sha256','train_text_sha256','test_text_sha256','test_label_sha256','python','numpy','scipy','sklearn','bargcc','platform','smoke'):
        ck(ident[k]==meta[k],f'Checkpoint provenance mismatch: {k}')
    ck(ident['parent_sha256']==meta['parent_v351_sha256'],'Parent hash mismatch')
    ck(hashlib.sha256(d['pip_freeze.txt'].encode()).hexdigest()==ident['pip_freeze_sha256'],'Environment freeze mismatch')
    if path.is_dir():
        ck(hashlib.sha256((path/'benchmark_documents_v352.py').read_bytes()).hexdigest()==SCRIPT_SHA,'Bundled source mismatch')
    else:
        with zipfile.ZipFile(path) as z:
            names=[i for i in z.infolist() if not i.is_dir() and Path(i.filename).name=='benchmark_documents_v352.py']
            ck(len(names)==1 and hashlib.sha256(z.read(names[0])).hexdigest()==SCRIPT_SHA,'Bundled source mismatch')
    names=[s[0] for s in SCENARIOS]
    raw=index(table('per_seed.csv'),lambda r:(int(r['seed']),r['scenario'],r['method']),itertools.product(SEEDS,names,METHODS),'raw')
    for (seed,s,m),r in raw.items():
        ck(int(r['n_test'])==7532,'Unexpected test count');ck(int(r['affected_rows'])==(0 if s=='clean' else int(.3*7532)),'Unexpected affected count')
        for k in ('ari','ari_selected_subset'):number(r,k,-1,1)
        for k in ('nmi','nmi_selected_subset'):number(r,k,0,1+1e-12)
        for k in ('fit_seconds','fusion_predict_seconds'):number(r,k,0)
        equal(float(r['fit_seconds']),float(raw[seed,'clean',m]['fit_seconds']),'Inconsistent reused fit time')
    summary=index(table('summary.csv'),lambda r:(r['scenario'],r['method']),itertools.product(names,METHODS),'summary')
    for (s,m),r in summary.items():
        ck(int(r['n_seeds'])==len(SEEDS),'Wrong summary seed count')
        rr=[raw[seed,s,m] for seed in SEEDS]
        gains=[float(a['ari'])-float(raw[seed,s,'uniform']['ari']) for seed,a in zip(SEEDS,rr)]
        expected={'mean_ari':statistics.mean(float(a['ari']) for a in rr),'mean_nmi':statistics.mean(float(a['nmi']) for a in rr),'paired_ari_gain_vs_uniform':statistics.mean(gains),'min_paired_gain':min(gains),'max_paired_gain':max(gains),'mean_fit_seconds':statistics.mean(float(a['fit_seconds']) for a in rr),'mean_fusion_predict_seconds':statistics.mean(float(a['fusion_predict_seconds']) for a in rr)}
        for k,v in expected.items():equal(float(r[k]),v,f'Summary mismatch {s}/{m}/{k}')
    diag=index(table('score_diagnostics.csv'),lambda r:(int(r['seed']),r['scenario'],r['view']),itertools.product(SEEDS,names,('word','char')),'diagnostics')
    for (seed,s,v),r in diag.items():
        for k in ('mean_score','mean_score_affected','mean_score_clean_same_rows'):number(r,k,0,1)
        ck(0<=int(r['zero_embedding_rows'])<=7532,'Invalid zero count')
        equal(float(r['mean_score_clean_same_rows']),float(diag[seed,'clean',v]['mean_score_affected']),'Clean score reference mismatch')
        if s=='clean' or not s.startswith(v+'_'):
            for k in ('mean_score','mean_score_affected'):equal(float(r[k]),float(diag[seed,'clean',v][k]),'Unchanged-view diagnostic mismatch')
            ck(r['zero_embedding_rows']==diag[seed,'clean',v]['zero_embedding_rows'],'Unchanged-view zero count mismatch')
    print(f'PASS: {count} consistency checks; {len(raw)} evaluations; {len(summary)} summary rows; {len(diag)} diagnostics.')
    print('Scenario      Uniform ARI   Half ARI     Gain      Half vs shuffled    Positive seeds   Score change*')
    for s,v,_ in SCENARIOS:
        u=float(summary[s,'uniform']['mean_ari']);h=float(summary[s,'gated_half']['mean_ari']);sh=float(summary[s,'shuffled_half']['mean_ari'])
        pos=sum(float(raw[seed,s,'gated_half']['ari'])>float(raw[seed,s,'uniform']['ari']) for seed in SEEDS)
        change='--' if v is None else f'{statistics.mean(float(diag[seed,s,v]["mean_score_affected"])-float(diag[seed,s,v]["mean_score_clean_same_rows"]) for seed in SEEDS):+.5f}'
        print(f'{s:12} {u:11.5f} {h:11.5f} {h-u:+10.5f} {h-sh:+17.5f} {pos:>8}/5       {change}')
    print('* Mean corrupted-view score change on selected rows versus their clean counterparts.')
    print('PASS establishes internal consistency only; it does not prove authentic execution, independent adoption, or statistically significant improvement.')


import hashlib
from datetime import datetime


def verify_manifest(path):
    with zipfile.ZipFile(path) as z:
        names=z.namelist()
        if len(names)!=len(set(names)) or any('/' in n or chr(92) in n for n in names):
            raise ValueError('Expected unique flat archive members')
        if z.testzip() is not None: raise ValueError('ZIP CRC check failed')
        manifest=json.loads(z.read('SHA256SUMS.json'))
        if set(names)!=set(manifest)|{'SHA256SUMS.json'} or 'SHA256SUMS.json' in manifest:
            raise ValueError('Manifest member mismatch')
        for name,sha in manifest.items():
            if hashlib.sha256(z.read(name)).hexdigest()!=sha:
                raise ValueError('Manifest hash mismatch: '+name)


def write_table(path, records):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)


def analyze(path, output):
    if not path.is_file(): raise ValueError('Provide a completed V3.5.2 results ZIP, not a checkpoint or smoke directory.')
    verify_manifest(path)
    audit(path)
    data=read_bundle(path)
    meta=json.loads(data['metadata.json'])
    raw={(int(r['seed']),r['scenario'],r['method']):r for r in csv.DictReader(io.StringIO(data['per_seed.csv']))}
    diag={(int(r['seed']),r['scenario'],r['view']):r for r in csv.DictReader(io.StringIO(data['score_diagnostics.csv']))}
    comparisons=[]; pairs=[]; overview=[]; scores=[]
    for scenario,view,rate in SCENARIOS:
        for method in METHODS:
            rr=[raw[s,scenario,method] for s in SEEDS]
            overview.append(dict(scenario=scenario,method=method,n_seeds=len(rr),**{f'mean_{metric}':statistics.mean(float(r[metric]) for r in rr) for metric in ('ari','nmi','ari_selected_subset','nmi_selected_subset')}))
        for method,base,role in [('gated_half','uniform','primary'),('gated_half','shuffled_half','negative_control'),('gated_full','uniform','sensitivity')]:
            for metric in ('ari','nmi','ari_selected_subset','nmi_selected_subset'):
                a=[float(raw[s,scenario,method][metric]) for s in SEEDS]
                b=[float(raw[s,scenario,base][metric]) for s in SEEDS]
                delta=[x-y for x,y in zip(a,b)]
                comparisons.append(dict(scenario=scenario,role=role,method=method,comparator=base,metric=metric,n_seeds=len(delta),method_mean=statistics.mean(a),comparator_mean=statistics.mean(b),mean_gain=statistics.mean(delta),median_gain=statistics.median(delta),min_gain=min(delta),max_gain=max(delta),sample_sd=statistics.stdev(delta),positive_seeds=sum(x>0 for x in delta),zero_seeds=sum(x==0 for x in delta),negative_seeds=sum(x<0 for x in delta)))
                pairs.extend(dict(scenario=scenario,role=role,method=method,comparator=base,metric=metric,seed=s,method_value=x,comparator_value=y,gain=d) for s,x,y,d in zip(SEEDS,a,b,delta))
        if view:
            d=[float(diag[s,scenario,view]['mean_score_affected'])-float(diag[s,scenario,view]['mean_score_clean_same_rows']) for s in SEEDS]
            scores.append(dict(scenario=scenario,corrupted_view=view,deletion_rate=rate,mean_score_change=statistics.mean(d),min_change=min(d),max_change=max(d),decreased_seeds=sum(x<0 for x in d)))
    primary=[r for r in comparisons if r['role']=='primary' and r['metric']=='ari']
    lines=['# BARG-CC V3.5.2 — descriptive scientific analysis','',f'Input: `{path.name}`',f'Archive SHA-256: `{hashlib.sha256(path.read_bytes()).hexdigest()}`','', 'Original consistency validator and archive manifest: PASS. This is not independent reproduction.', '', f"Dataset: {meta['dataset']}; {meta['n_train']} train, {meta['n_test']} test; {len(SEEDS)} seeds; {len(raw)} evaluations.", '', '## Prespecified primary comparison — half gating versus uniform fusion','', '| Scenario | Uniform ARI | Half-gated ARI | Mean paired gain | Min | Max | Positive seeds |','|---|---:|---:|---:|---:|---:|---:|']
    for r in primary:
        lines.append(f"| {r['scenario']} | {r['comparator_mean']:.5f} | {r['method_mean']:.5f} | {r['mean_gain']:+.5f} | {r['min_gain']:+.5f} | {r['max_gain']:+.5f} | {r['positive_seeds']}/5 |")
    lines.extend(['','## Interpretation limits','', '- All seven conditions are retained, including negative and zero gains. No best-test-method selection.', '- The five seeds reuse a single held-out partition. Seed ranges and standard deviations are descriptive, not confidence intervals or independent-dataset evidence.', '- Full gating is sensitivity analysis; shuffled half gating is the negative control.', '- Clean selected-subset metrics refer to the same sampled rows before corruption.', '- Reliability scores are heuristic; corruption is artificial; both views derive from the same text.', '- ARI/NMI do not establish assignment certification or semantic superiority. Predictions are not archived here, so scores cannot be independently recomputed from raw labels.', '- Checkpointed runtimes are excluded from controlled speed comparisons.', ''])
    output.mkdir(parents=True,exist_ok=False)
    for name,table in [('all_methods.csv',overview),('paired_comparisons.csv',comparisons),('paired_seed_deltas.csv',pairs),('reliability_score_changes.csv',scores)]:
        write_table(output/name,table)
    (output/'scientific_report.md').write_text('\n'.join(lines),encoding='utf-8')
    (output/'analysis_provenance.json').write_text(json.dumps({'input_archive_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'analysis_script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'checkpoint_key':meta['checkpoint_key'],'validation':'manifest and original internal consistency audit passed','n_evaluations':len(raw),'n_comparisons':len(comparisons)},indent=2),encoding='utf-8')
    print('ANALYSIS COMPLETE:',output)
    print('Primary ARI comparison:')
    for r in primary: print(f"{r['scenario']:12} {r['mean_gain']:+.5f} ({r['positive_seeds']}/5 positive seeds)")


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('results',type=Path)
    p.add_argument('--output',type=Path)
    a=p.parse_args()
    try:
        output=a.output or a.results.parent/('analysis_v352_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
        analyze(a.results.resolve(),output.resolve())
    except (OSError,ValueError,KeyError,TypeError,zipfile.BadZipFile) as exc:
        print('FAIL:',exc,file=sys.stderr);sys.exit(1)
