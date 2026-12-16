# SPDX-FileCopyrightText: 2026 Debmalya Ray
# SPDX-License-Identifier: MIT

"""Reproduce rational-versus-integer comparison using synthetic inputs."""
import argparse
import hashlib
import inspect
import json
import platform
import statistics
import time
from pathlib import Path
import numpy as np
from bargcc.exact import exact_centroid_assignment_certificate as rational
from bargcc.exact_integer import exact_integer_centroid_assignment_certificate as integer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('evidence/exact_integer_benchmark_v015.json'))
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit('Output already exists; choose a new --output path.')
    rng = np.random.default_rng(42)
    results = []
    for n,k,d in [(100,4,24),(300,4,64),(1000,4,169)]:
        x,c = rng.normal(size=(n,d)),rng.normal(size=(k,d))
        e = rng.uniform(0,.2,n)
        a,b = rational(x,c,e)
        p,q = integer(x,c,e)
        times = {'rational':[], 'integer':[]}
        for i in range(3):
            methods = [('rational',rational),('integer',integer)]
            if i%2: methods.reverse()
            for name,f in methods:
                start = time.perf_counter()
                f(x,c,e)
                times[name].append(1000*(time.perf_counter()-start))
        r,i = (statistics.median(times[key]) for key in ('rational','integer'))
        record = dict(n=n,k=k,d=d,rational_ms=r,integer_ms=i,speedup=r/i,
                      decision_disagreements=int(np.count_nonzero(a!=p)),
                      label_disagreements=int(np.count_nonzero(b!=q)))
        results.append(record)
        print(json.dumps(record),flush=True)
    report = dict(seed=42,repeats=3,python=platform.python_version(),numpy=np.__version__,platform=platform.platform(),
                  source_sha256={f.__module__:hashlib.sha256(Path(inspect.getfile(f)).read_bytes()).hexdigest() for f in (rational,integer)},results=results)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x',encoding='utf-8') as out: json.dump(report,out,indent=2)
    if any(r['decision_disagreements'] or r['label_disagreements'] for r in results):
        raise SystemExit('Mismatch detected')

if __name__=='__main__': main()
