# SPDX-FileCopyrightText: 2026 Debmalya Ray
# SPDX-License-Identifier: MIT

"""Compare saved FUNSD v0.1.3 and singleton-aware candidate JSON records.
Run from repository root. This checks records, not independent experiment provenance.
"""
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path('evidence')
FILES = {k: ROOT / f'funsd_{kind}_{version}.json' for k, kind, version in [
    ('g0','geometry_ablation','v013'), ('g1','geometry_ablation','v014_candidate'),
    ('a0','multiseed','v013'), ('a1','multiseed','v014_candidate')]}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def close(a,b):
    return math.isclose(a,b,rel_tol=0,abs_tol=1e-12)


def index(rows, fields, expected):
    result = {tuple(r[k] for k in fields):r for r in rows}
    require(len(rows)==len(result)==expected, f'Unexpected run count or duplicate keys: {fields}')
    return result


def compare():
    missing = [str(p) for p in FILES.values() if not p.is_file()]
    if missing:
        raise ValueError('Missing evidence; complete the candidate experiments first:\n'+'\n'.join(missing))
    d = {k:json.loads(p.read_text(encoding='utf-8-sig')) for k,p in FILES.items()}
    for old,new in [('g0','g1'),('a0','a1')]:
        for field in ['dataset','environment']:
            require(d[old][field]==d[new][field], f'{old}/{new}: {field} mismatch')
        for field in ['seeds','missing_rates','radii','kappa','rho'] + (['draws'] if old=='a0' else []):
            require(d[old]['protocol'][field]==d[new]['protocol'][field], f'{old}/{new}: protocol mismatch: {field}')
        for field, expected in [('seeds',[11,23,42,47,59]),('missing_rates',[0,.2,.4]),('radii',[0,.05,.1,.2])]:
            require(sorted(d[old]['protocol'][field])==expected, f'Unexpected {field}')
        require(d[old]['dataset']['testing_entities']==2332, 'Unexpected test size')
    gfields = ['seed','missing_rate','dimension_balance','condition']
    g0,g1 = [index(d[k]['runs'],gfields,60) for k in ['g0','g1']]
    require(g0.keys()==g1.keys(),'Geometry configurations differ')
    gains={}; singleton_count=0
    for key,a in g0.items():
        b=g1[key]
        require(a['realized_missing_test']==b['realized_missing_test'],f'{key}: missingness differs')
        require(a['metrics'].keys()==b['metrics'].keys(),f'{key}: methods differ')
        for method,x in a['metrics'].items():
            y=b['metrics'][method]
            require(all(close(x[m],y[m]) for m in ['ari','nmi']),f'{key}/{method}: metrics changed')
            require(x['cluster_counts']==y['cluster_counts'],f'{key}/{method}: counts changed')
            if method!='gated': continue
            require(len(x['coverage'])==len(y['coverage'])==4,f'{key}: radius count')
            for u,v in zip(x['coverage'],y['coverage']):
                require(u['radius']==v['radius'],f'{key}: radius mismatch')
                require(len(u['strata'])==len(v['strata'])==3,f'{key}: strata count')
                require(v['certified_rows']>=u['certified_rows'],f'{key}: coverage decreased')
                for s,t in zip(u['strata'],v['strata']):
                    m=s['available_views']
                    require(m==t['available_views'] and s['rows']==t['rows'],f'{key}: strata mismatch')
                    if m==1:
                        require(t['certified_rows']>=s['certified_rows'],f'{key}: singleton coverage decreased')
                        if t['rows']:
                            singleton_count+=t['rows']
                            require(t['mean_bound']==0.,f'{key}: singleton bound not zero')
                    else:
                        require(s['certified_rows']==t['certified_rows'],f'{key}: multiview coverage changed')
                        require(s['mean_bound']==t['mean_bound'],f'{key}: multiview mean bound changed')
                if not key[2]:
                    gains.setdefault((key[1],u['radius']),[]).append((u['coverage'],v['coverage']))
    require(singleton_count>0,'No singleton observations tested')
    a0,a1=[index(d[k]['runs'],['seed','missing_rate'],15) for k in ['a0','a1']]
    require(a0.keys()==a1.keys(),'Audit configurations differ')
    total=0
    for key,a in a0.items():
        b=a1[key]
        require(a['metrics']==b['metrics'],f'{key}: audit metrics changed')
        require(a['heldout_rows']==b['heldout_rows']==2332 and a['draws']==b['draws']==20,f'{key}: sample count mismatch')
        require(len(a['audits'])==len(b['audits'])==4,f'{key}: audit radius count')
        for u,v in zip(a['audits'],b['audits']):
            require(u['score_error']==v['score_error'],f'{key}: audit radius mismatch')
            require(v['certified_rows']>=u['certified_rows'],f'{key}: audit coverage decreased')
            require(v['sampled_checks']==u['sampled_checks']==46640,f'{key}: sampled count mismatch')
            require(v['observed_bound_violations']==v['certified_label_changes']==0,f'{key}: audit discrepancy')
            total+=v['sampled_checks']
    require(total==2798400,'Total sampled count mismatch')
    require(d['a1']['totals']==dict(sampled_checks=total,observed_bound_violations=0,certified_label_changes=0),'Reported totals mismatch')
    print('PASS: 60 geometry runs and 15 audit runs compared')
    print('PASS: unchanged recorded clustering metrics; non-decreasing coverage')
    print('PASS: singleton mean bounds zero; multiview strata unchanged')
    print('PASS: 2,798,400 candidate sampled checks; zero reported discrepancies')
    print('\nOriginal geometry, mean coverage across seeds:')
    for (rate,radius),pairs in sorted(gains.items()):
        x,y=[100*sum(p[i] for p in pairs)/len(pairs) for i in (0,1)]
        print(f'Missing={rate:.0%}, radius={radius:.2f}: {x:.4f}% -> {y:.4f}% ({y-x:+.4f} pp)')
    print('\nEvidence SHA-256:')
    for p in FILES.values(): print(hashlib.sha256(p.read_bytes()).hexdigest(),p.name)
    print('\nRECORD COMPARISON PASSED; source provenance and human review remain required.')

if __name__=='__main__':
    try:
        compare()
    except (ValueError,KeyError,TypeError,OSError) as exc:
        sys.exit(f'NOT PASSED: {exc}')
