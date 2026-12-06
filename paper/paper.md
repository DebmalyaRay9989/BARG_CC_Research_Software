---
title: 'BARG-CC: Python software for reliability-aware multi-view clustering and conditional stability audits'
tags:
  - Python
  - multi-view clustering
  - reliability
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
date: 6 December 2026
bibliography: paper.bib
---

# Summary

Researchers often describe the same observation using several kinds of measurements. For example, a document can be represented by its text, its layout and its visual appearance. Some measurements may be unavailable, while others may be less reliable. BARG-CC is a Python library for investigating how such differences affect clustering, the task of grouping observations with similar characteristics. It combines available representations using user-supplied quality scores, supports a reference clustering workflow and provides numerical tools to examine when an assignment remains unchanged under a specified disturbance. Its diagnostics distinguish the contribution of an available representation from the stability of the resulting assignment. The software is designed for reproducible experiments on already extracted features; it does not automatically determine whether an observation is correctly classified or whether a quality score measures genuine reliability.

# Statement of need

Multi-view clustering brings together complementary representations of the same samples [@chao2021]. In applied experiments, researchers must make decisions about missing measurements, the influence of individual views and the comparability of feature spaces. A high clustering score alone does not explain whether a small change in supplied reliability scores could alter individual assignments. Conversely, a stable assignment can still be semantically incorrect. Researchers therefore need tools that expose these questions separately and permit controlled comparisons with uniform weighting.

BARG-CC targets machine learning researchers, computational scientists and research software developers working with aligned feature matrices. Its specific purpose is to support an auditable sequence from availability and quality inputs to weighted embeddings, reference partitions and conditional assignment diagnostics. It allows researchers to specify a minimum participation share for available views under a sufficient gate-strength restriction, instead of imposing a probability floor by ad hoc clipping. It also allows a researcher to propagate a justified score-error bound to a fixed-centroid assignment test. These capabilities are useful when comparing representation strategies while holding other parts of an experiment constant. The library deliberately does not estimate the statistical validity of external quality scores or claim that robustness entails better clustering utility.

# State of the field

Scikit-learn [@pedregosa2011] provides reusable preprocessing, clustering and evaluation routines, including the K-means implementation used in BARG-CC. The mvlearn library [@perry2021] offers a broader collection of multi-view learning algorithms and provides a natural reference for experiments involving multiple feature sets. These projects address important general learning needs; BARG-CC does not attempt to replace their estimators or reproduce their entire algorithm collections.

The separate library is intended to make a particular reliability-gating and conditional stability specification explicit. The bounded masked gate, weighted block representation, perturbation-bound calculation and assignment test can be exercised independently of the clustering estimator. This makes it possible to compare gated and uniform representations using the same downstream estimator and to retain the assumptions behind each diagnostic. Reusing scikit-learn for center fitting avoids maintaining a duplicate clustering implementation. Keeping the experimental certification logic in a small, separate module also avoids coupling these assumptions to a general-purpose estimator's implementation. This is a build-versus-contribute rationale for the present design, not a claim that equivalent compositions are impossible with existing libraries. The package does not offer unrestricted robustness verification, learned missing-view imputation or a new general multi-view clustering benchmark suite.

# Software design

BARG-CC adopts a modular architecture that separates reliability-aware representation construction, clustering decisions and conditional stability assessment. Figure 1 illustrates three interconnected stages: (A) input preparation and reliability-aware fusion, (B) training-only centroid fitting and held-out assignment, and (C) clustering utility evaluation and conditional stability certification. This separation allows researchers to investigate assignment stability without conflating robustness with semantic correctness.

Each view is supplied as a finite two-dimensional feature matrix with aligned rows, accompanied by a binary availability matrix identifying absent views. All-missing rows are rejected, preventing legitimate zero-valued features from being interpreted as missing observations. Bounded, researcher-supplied quality scores in $[0,1]$ determine the contribution of available views through a masked softmax. A sufficient analytic restriction on gate strength guarantees a requested minimum participation share under the stated assumptions, without post-processing or clipping probabilities. The participation certificate records the relevant parameters and assumptions.

Weighted block concatenation preserves individual view coordinates and accommodates unequal feature dimensions. For an available view $j$, its feature block is scaled by $\sqrt{M\alpha_j}$, where $M$ is the number of available views and $\alpha_j$ is its masked-softmax weight. Unavailable blocks remain zero in the fixed-width representation. Uniform fusion provides a reference for controlled comparisons. Optional dimension balancing reduces the influence of unequal block widths. The held-out audit does not apply post-fusion row normalization, which would alter the geometry to which the displacement bound applies.

The reference workflow separates training and held-out observations. Any fitted preprocessing transformations and K-means centroids are estimated using training observations only. Separate centroid sets are fitted for uniform and gated fusion using the same estimator configuration. Held-out representations are assigned to their corresponding fixed centroids; reference labels are used to evaluate adjusted Rand index (ARI) [@hubert1985] and normalized mutual information (NMI), not to fit the centroids.

The conditional stability pathway audits gated assignments under bounded perturbations in the supplied quality scores. For fixed availability masks and frozen feature blocks, let $R$ bound the Euclidean norm of each available block after any dimension balancing but before reliability weighting. Given a nonnegative gate strength $\kappa$ and a score-error radius $\delta$ bounding the absolute change in each score, a sufficient representation displacement bound is

$$
\epsilon = R\sqrt{M}\min(\kappa\delta,\sqrt{2}).
$$

Let $d_1$ and $d_2$ be the Euclidean distances from the original representation to the nearest and second-nearest fitted centroids, respectively. An assignment is certified when

$$
d_2-d_1 > 2\epsilon.
$$

Assignments that do not satisfy this sufficient condition remain uncertified rather than necessarily unstable. Ties are not certified. The audit reports certification coverage, observed displacement-bound violations and changes among certified assignments under sampled perturbations. These diagnostics assume fixed masks, frozen feature blocks and fixed fitted centroids; they do not establish guarantees for changing masks, retrained encoders or refitted centroids. The floating-point implementation is not formally outward-rounded.

![Modular architecture of BARG-CC. Stage A constructs reliability-aware representations from aligned feature blocks, availability masks and supplied quality scores. Stage B separates training-only centroid fitting from held-out assignment. Stage C separates clustering utility from conditional stability diagnostics for gated fusion under fixed masks, frozen feature blocks and fixed fitted centroids.](architecture.png){#fig:architecture width="95%"}

The library uses NumPy arrays and scikit-learn estimators for its core workflow, with PyTorch as an optional dependency for a neural reference component. The neural module is a reusable building block rather than a released trained model. A separate selective-adoption utility accepts externally justified simultaneous lower confidence bounds and returns a fallback when evidence is insufficient or invalid; it does not infer statistical coverage. The modular organization supports lightweight CPU-based execution and component testing. Feature extraction, quality-score calibration, uncertainty specification and protocol design remain the researcher's responsibility. A command-line interface, documented APIs, executable research examples and automated tests accompany the implementation.

# Research impact statement

BARG-CC v0.1.3 is available through [PyPI](https://pypi.org/project/bargcc/0.1.3/) and its [public source release](https://github.com/DebmalyaRay9989/BARG_CC_Research_Software/releases/tag/v0.1.3). Its held-out audit separates participation, clustering utility and conditional stability, accepting aligned features and explicit train/test indices. Two benchmarks illustrate its use: scikit-learn Digits [@digitsloader], with 1,797 samples partitioned into three pixel blocks, and UCI Multiple Features (MFEAT) [@duin1998], with 2,000 samples and six supplied representations (649 features). Both use five seeds (11, 23, 42, 47, 59), stratified 80/20 splits, simulated 20% view missingness (repairing empty masks), synthetic scores in [0.1, 0.9], per-view row norm scaling and training-only K-means fitting. MFEAT also uses training-fitted standardization. Labels inform stratification and evaluation but not centroid fitting. Gate strength and requested floor are (0.7, 0.1) for Digits and (0.6, 0.05) for MFEAT.

The conditional stability certificate described in the Software design section is evaluated at score-error radii 0, 0.05, 0.1 and 0.2, with perturbations clipped to the valid score domain and fitted centroids held fixed. Figure 2 presents mean certification coverage and observed minimum–maximum ranges across five seeds. At radius 0.1, coverage reaches 61.33% on Digits and 73.50% on MFEAT; at radius 0.2, coverage decreases to 12.50% and 26.75%, respectively. Differences in preprocessing and gate configurations preclude a controlled between-dataset comparison.

![Mean certified coverage across five seeds per dataset. Shaded regions are observed min–max ranges, not confidence intervals.](coverage.png){#fig:coverage width="95%"}

The recorded Windows and Linux Digits audits each contain 144,000 sampled checks and agree in every reported assignment count, ARI and NMI; two maximum-drift values differ by less than $10^{-15}$. The Windows MFEAT audit adds 160,000 checks. Across the three executions, 448,000 checks (including 112,000 zero-radius checks and replay of Digits) report no observed displacement-bound violations at the implemented tolerance and no changes among certified assignments. These are diagnostic checks, not independent trials or formal floating-point verification. The recorded local test suites report 21 passing tests on each platform.

Mean ARI and NMI (uniform to gated) are 0.1484 to 0.1516 and 0.3069 to 0.3109 on Digits, and 0.8500 to 0.8756 and 0.8837 to 0.8944 on MFEAT. Exploratory paired tests on five seeds do not establish superiority; overlapping splits limit inference. MFEAT seed 23 accounts for about 76% of the summed ARI improvement. The repository examples and recorded JSON, including dataset hashes for MFEAT, enable replay and inspection; detailed statistics belong in accompanying research evidence rather than a full methods paper.

These benchmarks demonstrate a concrete audit workflow, not independent external adoption or validation of measured quality scores. No FUNSD or RVL-CDIP results are claimed for this release. The separate exact finite-world refit verifier is outside its scope. Evidence of sustained public development and actual research use remains to be established before submission.

# AI usage disclosure

OpenAI ChatGPT (GPT-6.2 in this revision) assisted with software organization, documentation, continuous integration, tests, audit implementation, numerical boundary corrections, MFEAT driver preparation, statistical analysis, figures, manuscript drafting and mathematical consistency corrections. Recorded local tests and user-executed audits provide partial validation; the manuscript analysis recomputes statistics from supplied records rather than rerunning the experiments. The authors must independently review and validate AI-assisted outputs, confirm all tools and model versions used, and verify their substantive intellectual contributions before submission. This draft does not attest completion of human verification.

# Acknowledgements

Funding, acknowledgements, authorship and affiliations require author confirmation. No funding or external contribution is inferred from the supplied materials.

# References
