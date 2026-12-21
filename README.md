[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25296508.svg)](https://doi.org/10.5281/zenodo.25296508)
[![Documentation](https://img.shields.io/badge/docs-GitHub%20Pages-blue)](https://debmalyaray9989.github.io/BARG_CC_Research_Software/)
[![PyPI](https://img.shields.io/pypi/v/bargcc)](https://pypi.org/project/bargcc/)
[![Monthly Downloads](https://img.shields.io/pypi/dm/bargcc)](https://pypistats.org/packages/bargcc)
[![Weekly Downloads](https://img.shields.io/pypi/dw/bargcc)](https://pypistats.org/packages/bargcc)
[![Daily Downloads](https://img.shields.io/pypi/dd/bargcc)](https://pypistats.org/packages/bargcc)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![OpenSSF Best Practices](https://www.bestpractices.dev/projects/18434/badge)](https://www.bestpractices.dev/projects/18434)
[![Public PyPI Validation](https://github.com/DebmalyaRay9989/BARG_CC_Research_Software/actions/workflows/public-package.yml/badge.svg)](https://github.com/DebmalyaRay9989/BARG_CC_Research_Software/actions/workflows/public-package.yml)
[![GitHub stars](https://img.shields.io/github/stars/DebmalyaRay9989/BARG_CC_Research_Software?style=social)](https://github.com/DebmalyaRay9989/BARG_CC_Research_Software/stargazers)

# BARG-CC — Reliability-Aware Multi-View Clustering and Numerical Certification

BARG-CC is an open-source Python research framework for reliability-aware multi-view clustering, conditional stability certification, uncertainty quantification and numerically verified decision assurance.

## Key Features

- Reliability-aware multi-view clustering.
- Bounded reliability gating and availability masking.
- Dimension-balanced feature fusion.
- Exact rational arithmetic certification.
- Optimized dyadic integer certification.
- Hybrid interval filtering with exact arithmetic fallback.
- Conservative displacement bounds.
- Optional PyTorch neural reference implementation.
- Reproducible scientific experiments and automated validation.


## Version 0.1.7 - Exact and Cached Geometric Certification

BARG-CC 0.1.7 introduces exact Voronoi-based certification
and reusable prepared centroid certification.

### Scientific Validation

| Validation metric | Result |
|---|---:|
| Regression tests per configuration | 343 |
| Operating systems | 3 |
| Python versions | 4 |
| Cross-platform configurations | 12 |
| Successful regression test executions | 4,116 |
| Failed, errored or skipped tests | 0 |
| Synthetic instances per configuration | 805 |
| Synthetic original certifications | 252 |
| Synthetic geometric certifications | 439 |
| Synthetic additional certifications | 187 |
| Document-derived input-radius instances | 22,400 |
| Original certified instances | 11,547 |
| Geometrically certified instances | 19,487 |
| Additional certifications | 7,940 |
| Original certification coverage | 51.55% |
| Geometric certification coverage | 87.00% |
| Previously certified instances lost | 0 |
| Observed geometric oracle disagreements | 0 |
| Repeated optimization evaluations | 448,000 |
| Amortized geometric speedup | 1.72x |
| Amortized overhead versus distance-gap | 1.14% |

### Python API

    import numpy as np
    from bargcc.voronoi_cached import PreparedVoronoiCertificate

    centroids = np.array([[0., 0.], [2., 0.]])
    embeddings = np.array([[0., 0.], [.5, 0.], [1., 0.]])
    radii = np.array([.2, .2, 0.])

    prepared = PreparedVoronoiCertificate(centroids)
    certified, labels = prepared.certify(embeddings, radii)

    print(certified)

Expected certification decisions: True, True, False.

### Public Scientific Evidence

- [Complete scientific evidence](https://github.com/DebmalyaRay9989/BARG_CC_Research_Software/releases/tag/mloss-voronoi-evidence-v1)
- [Cross-platform validation workflow](https://github.com/DebmalyaRay9989/BARG_CC_Research_Software/actions/runs/48975104888)
- [Cross-platform evidence archive](https://github.com/DebmalyaRay9989/BARG_CC_Research_Software/releases/download/mloss-voronoi-evidence-v1/BARG_CC_017_Cross_Platform_Evidence.zip)
- [Executable geometric certification example](examples/geometric_certification.py)
- [Exact geometric implementation](src/bargcc/voronoi.py)
- [Cached geometric implementation](src/bargcc/voronoi_cached.py)

### Scientific Limitations

Certification is exact for the stored binary64 inputs,
conditional on fixed centroids and valid displacement
bounds. Strict ties remain uncertified.

The document-derived experiment uses boundary-enriched
archived inputs. Runtime improvements are specific to
the evaluated workload.

The prepared centroid cache requires O(K^2) pairwise
distance storage and O(K^2 D) preparation.

Improved certification does not imply improved semantic
clustering accuracy.

The cross-platform validation represents 343 tests
repeated across twelve configurations at release
candidate commit aef074b, rather than 4,116 distinct tests.

Independent external reproduction remains outstanding.

## Historical Scientific Validation - v0.1.6

| Validation metric | Result |
|---|---:|
| Regression tests passed | 270 |
| Statement coverage | 96.45% |
| Archived experimental configurations | 80 |
| Archived dataset decisions | 147,920 |
| Certified dataset decisions | 86,006 |
| Numerical boundary stress cases | 2,412 |
| Direct rational boundary checks | 1,512 |
| Observed boundary audit disagreements | 0 |

## Installation

`pip install bargcc`

Optional neural functionality:

`pip install "bargcc[torch]"`

## Research Scope

Certification remains conditional on fixed feature representations, availability masks, reference centroids and valid displacement bounds. Numerical agreement does not establish universal correctness or semantic clustering superiority. Archived dataset summaries have been checked for consistency rather than independently reproduced in full.

## Research Software Repository

https://github.com/DebmalyaRay9989/BARG_CC_Research_Software

## Research Impact and Validation

See [Research Impact and Scientific Validation](RESEARCH_IMPACT.md)
for experimental evidence, reproducibility information,
scientific limitations and research applications.

## Project policies

- [Governance](GOVERNANCE.md), [maintainer duties](MAINTAINERS.md) and [continuity plan](CONTINUITY.md)
- [Roadmap](ROADMAP.md), [contribution guide](CONTRIBUTING.md) and [DCO sign-off](DCO.md)
- [Security requirements](docs/security-requirements.md), [reporting procedure](SECURITY.md) and [accessibility](ACCESSIBILITY.md)

## Author and Maintainer

Debmalya Ray

International Institute of Information Technology Bangalore (IIIT Bangalore), India.

## License

MIT License.




## Interactive Research Tutorial

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DebmalyaRay9989/BARG_CC_Research_Software/blob/main/notebooks/BARG_CC_Interactive_Tutorial.ipynb)

Explore reliability-aware multi-view clustering,
missing-view simulation and numerical certification
without local installation.


## Scientific Benchmark and Reproducibility

### Digits Multi-View Clustering Benchmark

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DebmalyaRay9989/BARG_CC_Research_Software/blob/main/notebooks/BARG_CC_Digits_Benchmark.ipynb)

- 1,797 real handwritten digit images
- Three constructed complementary views
- Five random seeds
- Three simulated missing-view probabilities
- 30 experimental configurations
- Uniform and reliability-gated comparisons
- ARI and NMI evaluation
- Participation-floor verification
- Reproducible CSV results



<!-- BARGCC-COMMUNITY-V2-START -->

## Independent Research Evaluation and Community Adoption

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DebmalyaRay9989/BARG_CC_Research_Software/blob/main/community_adoption_v2/Independent_Evaluation.ipynb)

[![Community Validation](https://github.com/DebmalyaRay9989/BARG_CC_Research_Software/actions/workflows/community-validation-v2.yml/badge.svg?branch=main)](https://github.com/DebmalyaRay9989/BARG_CC_Research_Software/actions/workflows/community-validation-v2.yml)

BARG-CC welcomes independent scientific evaluation,
reproducibility studies and external dataset applications.

### Research resources

- [Interactive Google Colab notebook](https://colab.research.google.com/github/DebmalyaRay9989/BARG_CC_Research_Software/blob/main/community_adoption_v2/Independent_Evaluation.ipynb)
- [Community evaluation toolkit](community_adoption_v2/README.md)
- [Independent evaluation protocol](community_adoption_v2/EXTERNAL_EVALUATION_PROTOCOL.md)
- [Numerical smoke test](community_adoption_v2/numerical_smoke_test.py)
- [External evaluation report](community_adoption_v2/EXTERNAL_EVALUATION_REPORT.md)
- [Adoption evidence register](community_adoption_v2/ADOPTION_EVIDENCE.csv)
- [Community evidence policy](community_adoption_v2/COMMUNITY_EVIDENCE_POLICY.md)
- [Automated community validation](https://github.com/DebmalyaRay9989/BARG_CC_Research_Software/actions/workflows/community-validation-v2.yml)
- [Submit feedback](https://github.com/DebmalyaRay9989/BARG_CC_Research_Software/issues)

### Scientific integrity

The toolkit installs the exact reviewed BARG-CC source
and evaluates a documented numerical certification example.

Positive, negative and inconclusive findings are equally welcome.

Automated tests and repository engagement metrics are
distinguished from independent scientific adoption.

<!-- BARGCC-COMMUNITY-V2-END -->

## SROIE2019 research supplement for v0.1.9

See the [SROIE2019 research tutorial and evidence](notebooks/SROIE2019/v0.1.9/README.md) for the historical receipt benchmark and separate executable synthetic demonstration, or download the assets from the [existing v0.1.9 release](https://github.com/DebmalyaRay9989/BARG_CC_Research_Software/releases/tag/v0.1.9). BARG-CC package version and core software are unchanged. Historical results are not independently replicated.


## BARG-CC 0.1.9: Extended Research Validation

Internal experiments on SROIE2019 and BEIR SciFact comprise
519,525 dependent document-model-depth evaluation cases.

- SROIE2019: 309,600 evaluations; 63.260% reported storage reduction.
- SciFact: 209,925 evaluations; 59.046% reported storage reduction.

These evaluations are not independent document samples.
Results concern fixed-centroid certification under the
evaluated protocols. Independent replication remains outstanding.

[Research reports and scientific scope](research-evidence/v0.1.9/sroie2019/README.md)

<!-- BARGCC-019-LARGE-DATASET-EVIDENCE -->

## Large-dataset research evidence — BARG-CC 0.1.9

The curated research evidence collection documents
author-reported numerical validation across BEIR SciFact,
SciFact-Open and SROIE2019.

| Research workload | Repeated evaluation cases |
|---|---:|
| BEIR SciFact | 209,925 |
| SciFact-Open | 2,025,000 |
| SROIE2019 | 309,600 |
| Total | 2,544,525 |

The collection includes:

- Six research and reproducibility Python scripts.
- Scientific benchmark reports and per-fit results.
- SciFact repeatability evidence.
- Software testing and coverage evidence.
- File-level licensing and SHA256 provenance.
- Portable execution instructions.
- Scientific limitations and redistribution conditions.

[Explore the research evidence](research-evidence/v0.1.9/large-dataset-reproducibility/README.md)

The reported evaluation counts include repeated fits
and precision levels, not independent observations.

Independent external researcher replication is not established.
Some original research materials remain private pending
redistribution and privacy clearance.

This documentation and evidence update does not modify
the existing BARG-CC 0.1.9 PyPI distributions.
