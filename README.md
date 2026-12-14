# BARG-CC — Exact Certification of Nearest-Centroid Assignments in Python

BARG-CC provides numerical assurance for Euclidean nearest-centroid assignments under bounded perturbations of feature representations. The enhanced research source combines an exact integer predicate, a conservative interval filter with exact fallback, exact admissible-radius calculations, storage-rounding bounds and conservative certification under moving centroids. The package also retains the earlier reliability-aware multi-view fusion functionality.

## Which source should I install?

**Enhanced research snapshot:** version `0.1.7`, commit [`0cc114e8cbfa73dd0afd83867588337245ccad83`](https://github.com/DebmalyaRay9989/BARG_CC_Research_Software/tree/0cc114e8cbfa73dd0afd83867588337245ccad83). This is the source evaluated in the enhanced experiments. Use a separate virtual environment and install the exact commit:

```bash
python -m pip install "bargcc @ git+https://github.com/DebmalyaRay9989/BARG_CC_Research_Software.git@0cc114e8cbfa73dd0afd83867588337245ccad83"
```

The original [PyPI 0.1.7 distribution](https://pypi.org/project/bargcc/0.1.7/) is a different, earlier snapshot. Installing that distribution alone does not install the enhanced APIs or their lossless-input correction. The original release tag and archive are not replaced. Cite the exact enhanced commit when using these results. An enhanced-source archival DOI has not been established here.

## Quick start

```python
from bargcc import CentroidAuditor

model = CentroidAuditor([[0., 0.], [4., 0.]])
flags, labels = model.certify([[.5, 0.], [2., 0.]], .1)
print(flags, labels)  # [ True False] [0 0]
```

`True` establishes that the unique nearest centroid remains uniquely nearest throughout the supplied closed Euclidean uncertainty ball, for the given fixed centers. `False` means the certificate does not hold (fixed centers) or is not established by the sufficient test (moving centers). Ties use the lowest nominal index and remain uncertified. Neither result establishes semantic clustering quality.

## Research documentation

- [Quick start and API examples](research_docs/QUICKSTART.md)
- [Mathematical guarantees and limitations](research_docs/NUMERICAL_GUARANTEES.md)
- [Benchmark results and evidence scope](research_docs/BENCHMARKS.md)
- [Reproduction and source provenance](research_docs/REPRODUCIBILITY.md)
- [FAISS interoperability](research_docs/FAISS_INTEROPERABILITY.md)

## Validation of the enhanced snapshot

The author-reported regression suite contains 476 tests, all passed on Windows, Linux and macOS with Python 3.10–3.13 (5,712 repeated executions, no failures, errors or skips). See the [cross-platform workflow](https://github.com/DebmalyaRay9989/BARG_CC_Research_Software/actions/runs/49230883027). Local combined statement/branch coverage was reported as 98% (rounded). The quantization experiments and FAISS comparison are author-run evaluations; see the benchmark document for their scope and pending evidence audit. Independent external replication and adoption are not established.

## Earlier research, contribution and license

The [original README at the validated source commit](https://github.com/DebmalyaRay9989/BARG_CC_Research_Software/blob/0cc114e8cbfa73dd0afd83867588337245ccad83/README.md) preserves the earlier multi-view functionality, tutorials, historical release metrics and research links. The [documentation site](https://debmalyaray9989.github.io/BARG_CC_Research_Software/) may describe earlier releases. Please report reproducible issues and both positive and negative evaluations through the [issue tracker](https://github.com/DebmalyaRay9989/BARG_CC_Research_Software/issues), including the exact source commit, environment and minimal example.

Maintainer: Debmalya Ray, IIIT Bangalore, India. MIT license.
