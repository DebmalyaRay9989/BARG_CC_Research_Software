---
title: 'BARG-CC: Python software for reliability-aware multi-view clustering and numerically verified conditional stability audits'
tags:
  - Python
  - multi-view clustering
  - numerical verification
  - robustness certification
  - reproducible research
authors:
  - name: Debmalya Ray
    affiliation: '1'
  - name: Prodipto Das
    affiliation: '2'
affiliations:
  - name: International Institute of Information Technology Bangalore, Bengaluru, India
    index: 1
  - name: Assam University, Silchar, Assam, India
    index: 2
date: 8 December 2026
bibliography: paper.bib
---

# Summary

Scientific observations may have several representations, such as document text, layout and visual appearance. BARG-CC is a Python library for investigating how incomplete or differently weighted representations affect clustering. Researchers supply quality scores, combine available feature blocks, fit reference centroids and audit whether assignments remain unchanged under specified disturbances. Numerical verification distinguishes a stability decision justified by stored inputs from a potentially rounded decision. Stability is not semantic correctness; the software does not calibrate supplied reliability scores.

# Statement of need

Multi-view clustering combines complementary descriptions of aligned observations [@chao2021]. Researchers using incomplete measurements need to distinguish three questions: whether available views retain a meaningful contribution, whether the resulting groups agree with external reference labels, and whether assignments are stable under uncertainty in the supplied quality scores. A single clustering metric cannot answer all three. Moreover, a theoretically sufficient stability inequality can be evaluated incorrectly in finite precision, particularly near its strict decision boundary.

BARG-CC targets researchers working with aligned feature matrices. It compares uniform and reliability-aware representations with a common downstream estimator. Explicit masks distinguish absent measurements from legitimate zero-valued features. Participation constraints, conditional displacement bounds and exact decision references support controlled stability investigations without replacing general clustering algorithms.

# State of the field

Scikit-learn [@pedregosa2011] provides general preprocessing, clustering and evaluation tools, including the K-means estimator reused by BARG-CC. The mvlearn library [@perry2021] provides broader multi-view learning algorithms. BARG-CC complements these packages by organizing a specific sequence of bounded reliability weighting, masked block concatenation, conditional score-perturbation analysis and numerical verification. Maintaining these components separately permits changes in the certification engine without changing the fitted estimator. Reusing scikit-learn avoids duplicating general-purpose clustering machinery.

General numerical libraries offer building blocks: mpmath provides arbitrary-precision and experimental interval arithmetic [@mpmath], while CGAL's filtered predicates combine interval tests with exact fallback for geometric decisions [@cgal]. Filtered exact arithmetic is therefore established practice, not itself a novelty of BARG-CC. The contribution is a Python composition specific to reliability-weighted, fixed-centroid audits, with a rational reference, dyadic integer engine and interval filter sharing a decision interface. General-purpose libraries could reproduce these operations, but do not supply this particular experimental workflow out of the box. No comparative speed claim against CGAL or mpmath is made. BARG-CC does not address general missing-view imputation or unrestricted robustness.

# Software design

The design separates representation construction, centroid fitting and conditional stability assessment (Figure 1). Aligned finite feature blocks and binary availability masks define each observation. Researcher-supplied scores in $[0,1]$ enter a masked softmax; a sufficient restriction on its strength $\kappa$ supports a requested minimum participation share without clipping weights after normalization. For an active view $j$, its block is multiplied by $\sqrt{M\alpha_j}$, where $M$ is the number of available views and $\alpha_j$ is its weight. Unavailable blocks are zero. Optional dimension balancing is applied before weighting; unrestricted post-fusion normalization is outside the stated bound.

Let $R$ upper-bound the norms of available blocks after any dimension balancing and $\delta$ upper-bound absolute score changes. With masks and feature blocks fixed, a sufficient ideal-arithmetic displacement bound is zero for one available view and otherwise

$$
\epsilon=R\sqrt M\min(\kappa\delta,\sqrt 2).
$$

For distances $d_1$ and $d_2$ to the nearest and second-nearest fixed centroids, the sufficient stability test is $d_2-d_1>2\epsilon$. Failure of this test does not establish instability. Ties are uncertified. Neither centroid refitting nor changing availability masks is covered.

The v0.1.5 development candidate adds alternative numerical paths. Hypotenuse-based distance evaluation reduces intermediate overflow and underflow in the conventional floating-point calculation, but is not an exact predicate. A rational reference instead evaluates squared distances exactly for stored binary64 inputs. With $A=d_1^2$, $B=d_2^2$ and $t=2\epsilon$, the strict decision is equivalent to $q>0$ and $q^2>4t^2A$, where $q=B-A-t^2$. An integer implementation exploits the dyadic representation of finite binary64 values to avoid repeated rational arithmetic. Both retain exact comparisons, including equality cases.

The hybrid implementation constructs outward-rounded distance intervals in batches. A row is resolved by the filter only when both the nearest centroid and the outcome of the strict margin test are established by the interval endpoints. Otherwise it uses the integer implementation. The interval path assumes IEEE-754 binary64 basic arithmetic rounded to nearest, correctly rounded square roots and gradual underflow. An exact-only option avoids reliance on that filter. Separate conservative norm and displacement routines round the analytical upper bound upwards using exact arithmetic; they reject bounds that cannot be represented finitely. These routines do not bound rounding in the original feature-fusion computation, establish the accuracy of supplied scores or certify changing representations.

![BARG-CC software architecture. (A) Training-fitted preprocessing and reliability-aware fusion produce a reference partition, with separate utility diagnostics and conservative displacement bounds. (B) The hybrid interval filter resolves a decision only when the nearest centroid and strict margin outcome are established; otherwise it delegates to exact dyadic integers. The dashed rational path is a separate reference comparison. Arrows show explicit composition of the available APIs, not automatic estimator integration.](figures/architecture.png){#fig:architecture width=100%}

The separate arithmetic paths trade execution cost against numerical assurance while preserving the original floating-point API. NumPy provides the array representation, scikit-learn supplies the reference estimator, and PyTorch is optional for a neural reference component. Tests, examples, a command-line interface and experimental provenance utilities accompany the software. The certification components are available separately rather than silently replacing existing estimator behavior.

A minimal boundary example uses stored binary64 inputs. The exact gap equals twice the supplied bound, so the strict test must reject the certificate:

```python
import numpy as np
from bargcc.hybrid import (
    hybrid_centroid_assignment_certificate as certify,
)
x = np.array([[2.0**-54]])
c = np.array([[0.0], [1.0]])
eps = np.nextafter(0.5, 0.0)
ok, labels = certify(x, c, eps, use_filter=False)
assert not ok[0] and labels[0] == 0
```

# Research impact statement

The research workflow uses training-fitted preprocessing and fixed training-fitted centroids to separate clustering evaluation from stability diagnostics. Earlier v0.1.3 experiments on Digits [@digitsloader] and UCI Multiple Features (MFEAT) [@duin1998] used five seeds and synthetic missingness and quality scores. At a score-error radius of 0.1, their reported mean certification coverage was 61.33% and 73.50%, respectively. Uniform-to-gated mean adjusted Rand index [@hubert1985] changed from 0.1484 to 0.1516 on Digits and from 0.8500 to 0.8756 on MFEAT. These exploratory comparisons do not establish statistical superiority or calibration of real reliability measurements.

The local v0.1.5 validation reported by the developer on 7 December 2026 contains 228 passing regression tests with no failures, errors or skips. MFEAT uses six supplied feature views and five stratified 80/20 splits; FUNSD [@jaume2019] uses text, layout and visual features from its document-level training and test partitions. The MFEAT audit uses simulated 20% missingness, while the FUNSD audit evaluates three missingness rates (0%, 20%, 40%). Both use five seeds and four score-error radii (0, 0.05, 0.1, 0.2), synthetic reliability inputs and fixed fitted centroids.

The local validation summary reports the following comparisons (Table 1). The hybrid, integer and floating-point paths agree on all 147,920 reported decisions and centroid indices. Rational reference checks on seeded subsets report no disagreements.

| Dataset | Configurations | Decisions | Hybrid–integer differences | Fallback rows |
|:--------|---------------:|----------:|--------------------------:|--------------------:|
| MFEAT   | 20             | 8,000     | 0                         | 0                   |
| FUNSD   | 60             | 139,920   | 0                         | 0                   |
| Total   | 80             | 147,920   | 0                         | 0                   |

: Developer-reported local v0.1.5 validation, 7 December 2026. Mismatches include both certificate and centroid-index comparisons.

All dataset cases resolved without fallback. Repeated observations are not independent trials; prior dataset use makes this an exploratory consistency study, not independent external validation.

Archived Linux synthetic benchmarks (four centroids, seed 42, 100–1,000 rows, 24–169 dimensions) measured integer speedups of 11.45–13.80 times over rational arithmetic (three repetitions) and hybrid speedups of 5.06–6.54 times over integers (five repetitions). Source hashes match the archived modules, not a verified release tag. These workloads required no fallback.

A new seeded stress audit of these archived modules evaluated 2,412 boundary, tie and extreme-scale rows, including 1,512 independently checked by direct one-dimensional rational distances. All 2,412 required exact fallback; hybrid, integer and rational outcomes and labels agreed. Multidimensional references share the squared-distance predicate. A separate controlled 512-row, 24-dimensional workload (four centroids; seven alternating repetitions after warm-up) produced the following median times:

| Fallback rows | Integer (ms) | Hybrid (ms) |
|--------------:|-------------:|------------:|
| 0/512         | 7.89 | 2.84 |
| 128/512       | 8.23 | 4.59 |
| 512/512       | 8.66 | 12.09 |

: Controlled synthetic fallback cost on archived modules (Python 3.13.5, NumPy 2.3.5); seed 20261208.

Hybrid execution is not universally faster: all-fallback workloads add interval overhead. The stress cases deliberately target difficult decisions and cannot estimate real-data error prevalence. The source and results accompany the review package. The new audit, `examples/audit_boundary_v015.py`, records module and driver hashes and raw timings; 162 archived integration tests also passed. Reproduction commands and dataset protocols are in `REPRODUCIBILITY_V5.md`. The [source repository](https://github.com/DebmalyaRay9989/BARG_CC_Research_Software) is the intended home for these files; public v0.1.5 release and archival DOI remain unverified. These audits demonstrate a usable research workflow, not external adoption, independent replication or end-to-end floating-point assurance. Sustained public development and human verification remain necessary before submission.

## Release validation for v0.1.6

The v0.1.6 development candidate extends the automated
regression suite from 228 to 270 tests. All 270 tests
passed in the Windows validation environment, with
96.45% statement coverage (516 of 535 statements).

SHA-256 verification confirmed byte-for-byte agreement
of the rational, dyadic integer and hybrid certification
modules and the experimental driver with the sources
recorded in the archived v0.1.5 Windows boundary audit.

The v0.1.6 boundary audit evidence contains 2,412
stress cases, including 1,512 direct one-dimensional
rational reference comparisons. All stress cases
required exact arithmetic fallback.

| Validation metric | Result |
|:---|---:|
| Passing regression tests | 270 |
| Statement coverage | 96.45% |
| Boundary stress cases | 2,412 |
| Certified stress cases | 925 |
| Uncertified stress cases | 1,487 |
| Exact fallback rows | 2,412 |
| Direct rational reference checks | 1,512 |
| Observed numerical disagreements | 0 |

The archived MFEAT and FUNSD experiments contain
147,920 decisions across 80 configurations, including
86,006 certified decisions and 640 rational subset
reference checks.

The archived dataset summaries were checked for
consistency but the complete dataset experiments have
not been independently reproduced for v0.1.6.

These findings establish observed numerical agreement
under the evaluated conditions. They do not establish
universal correctness, semantic clustering superiority
or independent research adoption.

# AI usage disclosure

OpenAI ChatGPT assisted with software organization, code and test development, numerical predicates, interval and integer implementations, conservative-bound routines, experimental drivers, documentation, analysis and manuscript drafting. The developer's local execution reported passing regression tests and automated evidence checks. The draft uses the supplied Windows validation summary and archived sources rather than replaying the full dataset experiments. ChatGPT (GPT-6.2) also prepared the revised figure, API example, new stress audit, timing analysis and reproducibility instructions. The authors must personally verify the mathematics, implementation, evidence, references and licensing, confirm all AI tools and model versions used, and document their substantive human contributions before submission. Completion of independent human verification is not asserted here.

# Acknowledgements

Funding and acknowledgements require author confirmation. Authorship and affiliations are retained provisionally from the preceding draft and must be confirmed against actual software contributions and author consent.

# References
