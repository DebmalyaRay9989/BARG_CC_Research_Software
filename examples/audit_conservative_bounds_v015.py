# SPDX-FileCopyrightText: 2026 Debmalya Ray
# SPDX-License-Identifier: MIT

"""Compare the original analytical expression with its exact upward rounding."""
import hashlib
import json
import math
import platform
import time
from fractions import Fraction as F
from pathlib import Path
import numpy as np
from bargcc import conservative_bounds as cb


def main():
    rng = np.random.default_rng(42)
    cases = [(float(rng.uniform(.01,10)), int(rng.integers(2,9)),
              float(rng.uniform(0,2)), float(rng.uniform(0,1))) for _ in range(1000)]
    start = time.perf_counter()
    old = [r*math.sqrt(m)*min(k*d, math.sqrt(2.)) for r,m,k,d in cases]
    old_time = time.perf_counter()-start
    start = time.perf_counter()
    new = [cb.conservative_block_perturbation_bound(*a) for a in cases]
    new_time = time.perf_counter()-start
    squares = [F(r)**2*m*min((F(k)*F(d))**2,F(2)) for r,m,k,d in cases]
    report = dict(seed=42, samples=len(cases),
        original_below_analytical_bound=sum(F(v)**2<s for v,s in zip(old,squares)),
        conservative_below_analytical_bound=sum(F(v)**2<s for v,s in zip(new,squares)),
        conservative_minimal_upper_bounds=sum(F(v)**2>=s and (v==0 or F(math.nextafter(v,0.))**2<s) for v,s in zip(new,squares)),
        original_total_ms=old_time*1000, conservative_total_ms=new_time*1000,
        python=platform.python_version(), numpy=np.__version__, platform=platform.platform(),
        source_sha256=hashlib.sha256(Path(cb.__file__).read_bytes()).hexdigest(),
        note='Synthetic scalar inputs; underestimation of analytical bound is not necessarily a false assignment certificate.')
    print(json.dumps(report, indent=2))
    assert report['conservative_below_analytical_bound']==0
    assert report['conservative_minimal_upper_bounds']==len(cases)
    out=Path('evidence/conservative_bounds_audit_v015.json')
    out.parent.mkdir(exist_ok=True)
    with out.open('x',encoding='utf-8') as f: json.dump(report,f,indent=2)

if __name__=='__main__': main()
