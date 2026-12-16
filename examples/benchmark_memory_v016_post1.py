# SPDX-FileCopyrightText: 2026 Debmalya Ray
# SPDX-License-Identifier: MIT

import gc
import json
import sys
import platform
import statistics
import tracemalloc
import numpy as np
import bargcc

from bargcc.exact import (
    exact_centroid_assignment_certificate as rational
)
from bargcc.exact_integer import (
    exact_integer_centroid_assignment_certificate as integer
)
from bargcc.hybrid import (
    hybrid_centroid_assignment_certificate as hybrid
)

assert bargcc.__version__ == "0.1.6.post1"

rng = np.random.default_rng(42)

methods = {
    "rational": rational,
    "integer": integer,
    "hybrid": hybrid
}

results = []

for n, d in [(100, 24), (300, 64), (1000, 169)]:

    x = rng.normal(size=(n, d))
    c = rng.normal(size=(4, d))
    e = rng.uniform(0, 0.2, n)

    reference = rational(x, c, e)

    for name, fn in methods.items():

        measurements = []

        for repeat in range(3):

            gc.collect()
            tracemalloc.start()

            try:
                result = fn(x, c, e)
                _, peak = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()

            measurements.append(peak / 1024**2)

            assert np.array_equal(result[0], reference[0])
            assert np.array_equal(result[1], reference[1])

            del result

        record = {
            "method": name,
            "samples": n,
            "dimensions": d,
            "centroids": 4,
            "median_peak_traced_mib":
                statistics.median(measurements),
            "raw_peak_traced_mib": measurements,
            "numerical_agreement": True
        }

        results.append(record)
        print(json.dumps(record), flush=True)

report = {
    "version": bargcc.__version__,
    "python": platform.python_version(),
    "platform": platform.platform(),
    "numpy": np.__version__,
    "seed": 42,
    "repetitions": 3,
    "metric": "Peak Python-traced memory, not total RSS",
    "results": results
}

with open(sys.argv[1], "x", encoding="utf-8") as f:
    json.dump(report, f, indent=2)

print("BENCHMARK COMPLETED")
