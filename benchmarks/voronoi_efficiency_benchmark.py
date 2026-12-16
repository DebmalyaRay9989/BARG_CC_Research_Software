# SPDX-FileCopyrightText: 2026 Debmalya Ray
# SPDX-License-Identifier: MIT

"""Paired timing on immutable V3.6 inputs and verified geometric audit results.
Copy next to voronoi_document_audit.py. No new certification results inferred.
"""
import argparse
import csv
import hashlib
import inspect
import json
import platform
import random
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from voronoi_document_audit import load_parent, RADII, PARENT_SHA


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_evidence(folder, cases, gap, geo):
    folder = Path(folder)
    summary = json.loads((folder / 'summary.json').read_text(encoding='utf-8'))
    require(summary['smoke'] is False and summary['parent_sha256'] == PARENT_SHA,
            'Require the full verified document audit')
    t = summary['totals']
    require(t['instances'] == 22400 and t['gap_certified'] == 11547 and
            all(t[k] == 0 for k in ('lost', 'oracle_disagreements', 'legacy_archive_disagreements')),
            'Audit failed acceptance checks')
    for key, fn in [('gap_source_sha256', gap), ('geometric_source_sha256', geo),
                    ('audit_source_sha256', load_parent)]:
        require(summary[key] == sha(inspect.getfile(fn)), 'Source hash changed: ' + key)
    rows = {}
    with (folder / 'decisions.csv').open(newline='', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            key = (r['case'], r['radius'], int(r['document_index']))
            require(key not in rows, 'Duplicate archived decision')
            old, new, oracle = (int(r[k]) for k in ('gap_certified', 'geometric_certified', 'oracle_certified'))
            require(old in (0, 1) and new in (0, 1) and oracle == new and old <= new,
                    'Invalid decision record')
            require(int(r['additional']) == new-old and int(r['lost']) == 0, 'Inconsistent record')
            rows[key] = (old, new, int(r['label']), float(r['epsilon']))
    expected = {}
    for case, (x, c, rr, idx, truth) in cases.items():
        for ri, radius in enumerate(RADII):
            rec = [rows[(case, radius, int(i))] for i in idx]
            old = np.array([r[0] for r in rec], dtype=bool)
            new = np.array([r[1] for r in rec], dtype=bool)
            labels = np.array([r[2] for r in rec], dtype=np.intp)
            require(np.array_equal(old, truth[ri][0]) and np.array_equal(labels, truth[ri][1]) and
                    np.array_equal(rr[ri], np.array([r[3] for r in rec])), 'Parent replay mismatch')
            expected[(case, radius)] = (old, new, labels)
    require(len(rows) == sum(len(v[0]) for v in expected.values()) == 22400, 'Incomplete decision coverage')
    require(sum(int(v[1].sum()) for v in expected.values()) == t['geometric_certified'] and
            t['geometric_certified'] - t['gap_certified'] == t['additional'], 'Audit totals mismatch')
    return expected, summary


def time_batch(methods, x, c, eps, expected, rng, repeats):
    old, new, labels = expected
    times = []
    # Untimed warm-up and validation. Timed calls use identical inputs.
    def check(name, result):
        flags, lab = result
        target = new if name == 'geometric_integer' else old
        require(flags.dtype == np.bool_ and np.issubdtype(lab.dtype, np.integer) and
                np.array_equal(flags, target) and np.array_equal(lab, labels),
                'Timed method disagrees with archived decisions: ' + name)
    for name, fn in methods.items():
        check(name, fn(x, c, eps))
    for rep in range(repeats):
        order = list(methods)
        rng.shuffle(order)
        for pos, name in enumerate(order):
            start = time.perf_counter_ns()
            result = methods[name](x, c, eps)
            elapsed = time.perf_counter_ns() - start
            check(name, result)
            times.append(dict(method=name, repetition=rep, order=pos, elapsed_ns=elapsed,
                              instances=len(x), certified=int(result[0].sum())))
    return times


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def run(args):
    from bargcc.exact_integer import exact_integer_centroid_assignment_certificate as gap
    from bargcc.voronoi import exact_voronoi_centroid_assignment_certificate as geo
    import bargcc
    require(args.repeats >= 3, 'At least three repetitions required')
    cases = load_parent(args.parent)
    expected, audit = read_evidence(args.audit, cases, gap, geo)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    methods = {'gap_integer': gap, 'geometric_integer': geo}
    rng = random.Random(20261212)
    trials = []; batch_medians = []
    chosen = list(cases.items())[:1] if args.smoke else list(cases.items())
    for case, (x,c,rr,idx,truth) in chosen:
        for ri, radius in enumerate(RADII):
            records = time_batch(methods, x, c, rr[ri], expected[(case,radius)], rng, args.repeats)
            trials.extend(dict(case=case, radius=radius, **r) for r in records)
            for m in methods:
                v = [r for r in records if r['method'] == m]
                batch_medians.append(dict(case=case,radius=radius,method=m,instances=len(x),
                    certified=v[0]['certified'],median_ns=statistics.median(r['elapsed_ns'] for r in v)))
        print('Timed',case,flush=True)
    def aggregate(rows):
        out = {}
        for m in methods:
            subset = [r for r in rows if r['method'] == m]
            out[m] = dict(sum_batch_medians_seconds=sum(r['median_ns'] for r in subset)/1e9,
                          instances=sum(r['instances'] for r in subset),
                          certified=sum(r['certified'] for r in subset))
        old, new = out['gap_integer'], out['geometric_integer']
        out['geometric_to_gap_runtime_ratio'] = new['sum_batch_medians_seconds']/old['sum_batch_medians_seconds']
        out['additional_certified'] = new['certified']-old['certified']
        return out
    report = dict(scope='Paired API timing on archived boundary-enriched inputs; methods certify different predicates. Includes input conversion and computation; excludes I/O, warmup and result checking.',
                  smoke=args.smoke, parent_sha256=PARENT_SHA, audit_summary_sha256=sha(Path(args.audit)/'summary.json'),
                  audit_decisions_sha256=sha(Path(args.audit)/'decisions.csv'), benchmark_source_sha256=sha(__file__),
                  python=sys.version, numpy=np.__version__, bargcc=bargcc.__version__, platform=platform.platform(),
                  processor=platform.processor(), repetitions=args.repeats, order_seed=20261212,
                  cases=len(chosen), timed_calls=len(trials), method_row_evaluations=sum(r['instances'] for r in trials),
                  verified_timed_decision_disagreements=0, totals=aggregate(batch_medians),
                  by_radius={radius:aggregate([r for r in batch_medians if r['radius']==radius]) for radius in RADII})
    write_csv(output/'trials.csv',trials)
    write_csv(output/'batch_medians.csv',batch_medians)
    (output/'summary.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2))

if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--parent',required=True)
    p.add_argument('--audit',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--repeats',type=int,default=5)
    p.add_argument('--smoke',action='store_true')
    run(p.parse_args())
