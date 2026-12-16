# SPDX-FileCopyrightText: 2026 Debmalya Ray
# SPDX-License-Identifier: MIT

"""Reproduce synthetic hybrid vs exact-integer benchmark (not a proof)."""
import argparse
import hashlib
import importlib
import json
import platform
from pathlib import Path
import statistics
import time
import numpy as np
from bargcc.hybrid import hybrid_centroid_assignment_certificate as hybrid
from bargcc.exact_integer import exact_integer_centroid_assignment_certificate as integer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='evidence/hybrid_benchmark_v015.json')
    args = parser.parse_args()
    out = Path(args.output)
    if out.exists():
        raise SystemExit(f'Refusing to overwrite {out}; use --output')
    rng = np.random.default_rng(42)
    results = []
    for n,d in [(100,24),(300,64),(1000,169)]:
        x,c,e = rng.normal(size=(n,d)),rng.normal(size=(4,d)),rng.uniform(0,.2,n)
        a,b = integer(x,c,e)
        p,q,diag = hybrid(x,c,e,return_diagnostics=True)
        cert_diff, label_diff = int(np.count_nonzero(a!=p)),int(np.count_nonzero(b!=q))
        assert not cert_diff and not label_diff
        times = {'integer':[], 'hybrid':[]}
        for rep in range(5):
            methods = [('integer',integer),('hybrid',hybrid)]
            if rep % 2: methods.reverse()
            for name,fn in methods:
                start = time.perf_counter(); fn(x,c,e)
                times[name].append(1000*(time.perf_counter()-start))
        im,hm = map(statistics.median,(times['integer'],times['hybrid']))
        record = dict(samples=n, dimensions=d, centroids=4, integer_ms=im, hybrid_ms=hm,
                      speedup=im/hm, certification_disagreements=cert_diff, label_disagreements=label_diff,
                      **diag, raw_timings_ms=times)
        results.append(record)
        print(json.dumps(record))
    modules = ['bargcc.hybrid','bargcc.exact_integer']
    hashes = {m:hashlib.sha256(Path(importlib.import_module(m).__file__).read_bytes()).hexdigest() for m in modules}
    report = dict(seed=42, repetitions=5, python=platform.python_version(), platform=platform.platform(),
                  numpy=np.__version__, source_sha256=hashes, results=results,
                  scope='synthetic normal-scale data; no guarantee of universal speedup')
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('x',encoding='utf-8') as stream: json.dump(report,stream,indent=2)
    print('Saved',out)


if __name__ == '__main__':
    main()
