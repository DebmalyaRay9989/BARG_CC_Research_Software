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

Scientific observations often have several representations, such as the text, layout and visual appearance of a scanned document. Some representations may be unavailable or less reliable than others. BARG-CC is a Python library for investigating how the choice and weighting of these representations affect clustering, the grouping of similar observations. It supports experiments in which researchers specify quality scores, combine available feature blocks, fit a reference partition and investigate whether individual assignments remain unchanged under a specified disturbance. Numerical verification routines allow researchers to distinguish a stability decision justified by the stored inputs from one that may be affected by floating-point rounding. Stability is not equivalent to semantic correctness, and the software does not independently determine whether supplied quality scores measure genuine reliability.

# Statement of need

Multi-view clustering combines complementary descriptions of aligned observations [@chao2021]. Researchers using incomplete measurements need to distinguish three questions: whether available views retain a meaningful contribution, whether the resulting groups agree with external reference labels, and whether assignments are stable under uncertainty in the supplied quality scores. A single clustering metric cannot answer all three. Moreover, a theoretically sufficient stability inequality can be evaluated incorrectly in finite precision, particularly near its strict decision boundary.

BARG-CC targets machine learning researchers and computational scientists working with aligned feature matrices. It provides an auditable experimental workflow for comparing uniform and reliability-aware representations under a common downstream clustering procedure. Explicit masks distinguish absent measurements from legitimate zero-valued features. A participation restriction, a conditional displacement bound and a fixed-centroid assignment test expose different aspects of the experiment. Separate numerical reference implementations support reproducible checks of the final decision without relying exclusively on rounded Euclidean distances. The aim is not to estimate reliability automatically or to replace general clustering algorithms, but to provide reusable components for controlled stability investigations.

# State of the field

Scikit-learn [@pedregosa2011] provides general preprocessing, clustering and evaluation tools, including the K-means estimator reused by BARG-CC. The mvlearn library [@perry2021] provides broader multi-view learning algorithms. BARG-CC complements these packages by organizing a specific sequence of bounded reliability weighting, masked block concatenation, conditional score-perturbation analysis and numerical verification. Maintaining these components separately permits changes in the certification engine without changing the fitted estimator. Reusing scikit-learn avoids duplicating general-purpose clustering machinery.

The separate package is justified by this auditable composition and the availability of alternative arithmetic paths for the same decision predicate. It is not a claim that these operations cannot be implemented with other libraries. BARG-CC does not offer general missing-view imputation, unrestricted robustness verification or a state-of-the-art semantic clustering benchmark suite.

# Software design

The design separates representation construction, centroid fitting and conditional stability assessment. Aligned finite feature blocks and binary availability masks define each observation. Researcher-supplied scores in $[0,1]$ enter a masked softmax; a sufficient restriction on its strength $\kappa$ supports a requested minimum participation share without clipping weights after normalization. For an active view $j$, its block is multiplied by $\sqrt{M\alpha_j}$, where $M$ is the number of available views and $\alpha_j$ is its weight. Unavailable blocks are zero. Optional dimension balancing is applied before weighting; unrestricted post-fusion normalization is outside the stated bound.

Let $R$ upper-bound the available block norms and $\delta$ upper-bound absolute score changes. With masks and feature blocks fixed, a sufficient ideal-arithmetic displacement bound is zero for one available view and otherwise

$$
\epsilon=R\sqrt M\min(\kappa\delta,\sqrt 2).
$$

For distances $d_1$ and $d_2$ to the nearest and second-nearest fixed centroids, the sufficient stability test is $d_2-d_1>2\epsilon$. Failure of this test does not establish instability. Ties are uncertified. Neither centroid refitting nor changing availability masks is covered.

The v0.1.5 development candidate adds alternative numerical paths. Hypotenuse-based distance evaluation reduces intermediate overflow and underflow in the conventional floating-point calculation, but is not an exact predicate. A rational reference instead evaluates squared distances exactly for stored binary64 inputs. With $A=d_1^2$, $B=d_2^2$ and $t=2\epsilon$, the strict decision is equivalent to $q>0$ and $q^2>4t^2A$, where $q=B-A-t^2$. An integer implementation exploits the dyadic representation of finite binary64 values to avoid repeated rational arithmetic. Both retain exact comparisons, including equality cases.

The hybrid implementation constructs outward-rounded distance intervals in batches. A row is resolved by the filter only when both the nearest centroid and the outcome of the strict margin test are established by the interval endpoints. Otherwise it uses the integer implementation. The interval path assumes IEEE-754 binary64 basic arithmetic rounded to nearest, correctly rounded square roots and gradual underflow. An exact-only option avoids reliance on that filter. Separate conservative norm and displacement routines round the analytical upper bound upwards using exact arithmetic; they reject bounds that cannot be represented finitely. These routines do not bound rounding in the original feature-fusion computation, establish the accuracy of supplied scores or certify changing representations.

The separate arithmetic paths trade execution cost against numerical assurance while preserving the original floating-point API. NumPy provides the array representation, scikit-learn supplies the reference estimator, and PyTorch is optional for a neural reference component. Tests, examples, a command-line interface and experimental provenance utilities accompany the software. The certification components are available separately rather than silently replacing existing estimator behavior.

# Research impact statement

The research workflow uses training-fitted preprocessing and fixed training-fitted centroids to separate clustering evaluation from stability diagnostics. Earlier v0.1.3 experiments on Digits [@digitsloader] and UCI Multiple Features (MFEAT) [@duin1998] used five seeds and synthetic missingness and quality scores. At a score-error radius of 0.1, their reported mean certification coverage was 61.33% and 73.50%, respectively. Uniform-to-gated mean adjusted Rand index [@hubert1985] changed from 0.1484 to 0.1516 on Digits and from 0.8500 to 0.8756 on MFEAT. These exploratory comparisons do not establish statistical superiority or calibration of real reliability measurements.

The local v0.1.5 validation reported by the developer on 7 December 2026 contains 228 passing regression tests with no failures, errors or skips. MFEAT uses six supplied feature views and five stratified 80/20 splits; FUNSD [@jaume2019] uses text, layout and visual features from its document-level training and test partitions. The MFEAT audit uses simulated 20% missingness, while the FUNSD audit evaluates three missingness rates (0%, 20%, 40%). Both use five seeds and four score-error radii (0, 0.05, 0.1, 0.2), synthetic reliability inputs and fixed fitted centroids.

The local validation summary reports 8,000 MFEAT decisions across 20 configurations and 139,920 FUNSD decisions across 60 configurations. The hybrid and integer paths agree on all 147,920 reported decisions and centroid indices; the floating-point path also agrees in these comparisons. Rational reference checks on seeded subsets report no disagreements. All these dataset cases were resolved by the interval filter, so the experiments alone do not test fallback behavior; constructed numerical boundary and extreme-scale tests exercise that path separately. Repeated observations across configurations are not independent trials. Prior use of these datasets makes this an exploratory numerical consistency study, rather than independent external validation.

The experiment drivers record configuration, source hashes and dataset provenance, with a separate validation collector. The local build and distribution metadata checks passed for the v0.1.5 candidate. Public release and archival identifiers for this candidate remain to be confirmed. The [source repository](https://github.com/DebmalyaRay9989/BARG_CC_Research_Software) is the intended home of these materials. The evidence demonstrates a concrete research audit workflow, not external adoption or an end-to-end floating-point guarantee. Additional human verification and a sustained public development record remain necessary before submission.

# AI usage disclosure

OpenAI ChatGPT assisted with software organization, code and test development, numerical predicates, interval and integer implementations, conservative-bound routines, experimental drivers, documentation, analysis and manuscript drafting. The developer's local execution reported passing regression tests and automated evidence checks. The present draft uses the supplied validation summary and available source archives, rather than independently replaying the full Windows experiments. The authors must personally verify the mathematics, implementation, evidence, references and licensing, confirm all AI tools and model versions used, and document their substantive human contributions before submission. Completion of independent human verification is not asserted here.

# Acknowledgements

Funding and acknowledgements require author confirmation. Authorship and affiliations are retained provisionally from the preceding draft and must be confirmed against actual software contributions and author consent.

# References
