# BARG-CC — Research Impact and Scientific Validation

<!-- SPDX-License-Identifier: MIT -->

## Scientific purpose

BARG-CC is an open-source Python research framework for reliability-aware multi-view clustering, conditional assignment stability and numerical decision assurance. It supports researchers investigating incomplete representations, feature reliability, perturbation bounds and precision-sensitive decisions. Its scientific contribution is conditional certification, not a guarantee of semantic clustering quality.

## Research capabilities

- Reliability-aware feature fusion and bounded reliability gating.
- Exact rational and dyadic integer certification.
- Hybrid interval filtering with exact fallback.
- Conservative displacement bounds and prepared centroid certification.
- Reproducible clustering experiments and optional neural reference implementations.

## Version 0.1.9: documented internal evidence

| Workload | Repeated evaluation cases | Reported result |
|---|---:|---|
| BEIR SciFact | 209,925 | 59.046% adaptive storage reduction; zero reported exact-oracle mismatches |
| SciFact-Open | 2,025,000 | See curated evidence collection |
| SROIE2019 | 309,600 | 63.260% adaptive storage reduction |
| Total | 2,544,525 | Repeated document-model-depth evaluations, not independent samples |

SROIE2019 retained 956 documents (612 training and 344 held out). The reported geometric certification coverage was 75.922%, versus 62.817% for gap certification, a gain of 13.105 percentage points. The report records zero observed false certificates, 1.850x aggregate certification API speedup and zero discrepancies in 1,800 sampled separate-arithmetic checks. These are workload-specific author-reported results, not full independent oracle replay.

The curated evidence reports 463 passed tests, 14 skipped tests, zero failed tests, 92.61% statement coverage and 88.31% branch coverage. Optional dependency tests were skipped where dependencies were unavailable. These historical metrics were not rerun for this documentation update.

Sources: [large-dataset evidence](research-evidence/v0.1.9/large-dataset-reproducibility/README.md), [SROIE2019 and SciFact report summary](research-evidence/v0.1.9/sroie2019/README.md).

## Historical validation

The v0.1.6 record reported 270 regression tests, 96.45% statement coverage, 80 archived experimental configurations, 147,920 archived decisions, 86,006 certified decisions (58.14%), 2,412 boundary stress cases and 1,512 direct rational boundary checks with zero reported disagreements. These are historical results, not current coverage figures. The [README](README.md) also documents v0.1.7 geometric certification and cross-platform evidence.

## Scientific ecosystem and reproducibility

The package integrates NumPy and scikit-learn, with optional PyTorch functionality and Jupyter tutorials. See [ecosystem integration](ECOSYSTEM_INTEGRATION.md). Research workflows include MFEAT, Digits, FUNSD, SROIE2019 and SciFact. Dataset redistribution remains subject to upstream terms.

- [PyPI 0.1.9](https://pypi.org/project/bargcc/0.1.9/)
- [Documentation](https://debmalyaray9989.github.io/BARG_CC_Research_Software/)
- [Zenodo record linked in README](https://doi.org/10.5281/zenodo.25125413)
- [Software Heritage package archive](https://archive.softwareheritage.org/browse/origin/directory/?origin_url=https://pypi.org/project/bargcc/&path=bargcc-0.1.9&visit_type=pypi)

## Limitations and independent impact

Certification depends on the documented numerical contract, fixed reference centroids where applicable, stored representations and valid perturbation bounds. Strict ties remain uncertified in the geometric certificate. Neither numerical agreement nor storage savings establishes downstream accuracy or universal superiority. Historical archive consistency and wheel identity are not independent replication.

External researchers are invited to use the [evaluation protocol](community_adoption_v2/EXTERNAL_EVALUATION_PROTOCOL.md) and submit positive, negative or inconclusive results. Record verified independent activity in the [adoption register](community_adoption_v2/ADOPTION_EVIDENCE.csv) under the [evidence policy](community_adoption_v2/COMMUNITY_EVIDENCE_POLICY.md). Independent adoption is not established by the current register.

## Maintenance

Debmalya Ray — International Institute of Information Technology Bangalore (IIIT Bangalore), India. See the [roadmap](ROADMAP.md) and [NumFOCUS readiness assessment](NUMFOCUS_READINESS.md). No NumFOCUS affiliation is claimed.
