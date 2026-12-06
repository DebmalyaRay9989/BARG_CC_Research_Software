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

The design separates representation construction from the downstream decision and its stability assessment. Each view is supplied as a finite two-dimensional feature matrix with aligned rows; a binary availability matrix explicitly identifies absent views. All-missing rows are rejected. This avoids conflating a legitimate zero-valued feature with missingness. Quality scores are bounded inputs supplied by the researcher, and the gate uses a masked softmax. A sufficient analytic restriction on its strength bounds the minimum share of available views without post-processing the probabilities. The corresponding certificate records the assumptions and parameters used in the calculation.

Weighted block concatenation preserves individual view coordinates and permits unequal feature dimensions (Figure 1). For an available view $j$, its block is scaled by $\sqrt{M\alpha_j}$, where $M$ is the number of available views and $\alpha_j$ is its masked-softmax weight. An optional dimension-balancing control reduces the influence of block width, while optional row normalization changes the geometry and therefore requires care when applying displacement bounds. The software provides a separate fixed-mask, frozen-feature perturbation calculation: the researcher supplies a maximum view norm and an upper bound on score error. When the perturbation region and preprocessing satisfy the stated assumptions, a nearest-centroid assignment is certified by comparing the gap between the closest two centers with twice the displacement bound. Ties are not certified. Neither the calculation nor its numerical implementation establishes a guarantee for changing masks, newly trained encoders or refitted centroids. The floating-point implementation is not formally outward-rounded.

![Software workflow: aligned features, masks and supplied scores feed gated or uniform fusion; training-only centroid fitting and a held-out fixed-centroid audit produce separate utility and stability diagnostics.](architecture.png){#fig:architecture width="95%"}

The library uses NumPy arrays and scikit-learn estimators for the main workflow, with PyTorch as an optional dependency for a neural reference component. The neural module is a building block rather than a released trained model. The selective-adoption utility accepts externally justified simultaneous lower confidence bounds and returns a fallback when evidence is insufficient or invalid; it does not infer statistical coverage. Separating these components permits lightweight CPU-based usage, keeps the optional neural dependency out of the core installation and makes each assumption easier to test. The trade-off is that feature extraction, quality-model fitting, train/test protocol design and uncertainty calibration remain the researcher's responsibility. A command-line interface, examples, API documentation and automated tests accompany the implementation.

# Research impact statement

BARG-CC v0.1.3 is available through [PyPI](https://pypi.org/project/bargcc/0.1.3/) and its [public source release](https://github.com/DebmalyaRay9989/BARG_CC_Research_Software/releases/tag/v0.1.3). Its held-out audit separates participation, clustering utility and conditional stability, accepting aligned features and explicit train/test indices. Two benchmarks illustrate its use: scikit-learn Digits [@digitsloader], with 1,797 samples partitioned into three pixel blocks, and UCI Multiple Features (MFEAT) [@duin1998], with 2,000 samples and six supplied representations (649 features). Both use five seeds (11, 23, 42, 47, 59), stratified 80/20 splits, simulated 20% view missingness (repairing empty masks), synthetic scores in [0.1, 0.9], per-view row norm scaling and training-only K-means fitting. MFEAT also uses training-fitted standardization. Labels inform stratification and evaluation but not centroid fitting. Gate strength and requested floor are (0.7, 0.1) for Digits and (0.6, 0.05) for MFEAT.

For fixed masks and frozen blocks, with maximum available scaled block norm $R$, the sufficient displacement bound at score-error radius $\delta$ is $\epsilon=R\sqrt{M}\min(\kappa\delta,\sqrt{2})$. An assignment is certified when the nearest-to-runner-up centroid distance gap exceeds $2\epsilon$. Perturbations are clipped to the valid score domain and centroids remain fixed. Figure 2 shows mean certification coverage and seed ranges. At radius 0.1, coverage is 61.33% on Digits and 73.50% on MFEAT; at radius 0.2 it is 12.50% and 26.75%. Different preprocessing and gate settings prevent a controlled between-dataset comparison.

![Mean certified coverage across five seeds per dataset. Shaded regions are observed min–max ranges, not confidence intervals.](coverage.png){#fig:coverage width="95%"}

The recorded Windows and Linux Digits audits each contain 144,000 sampled checks and agree in every reported assignment count, ARI and NMI; two maximum-drift values differ by less than $10^{-15}$. The Windows MFEAT audit adds 160,000 checks. Across the three executions, 448,000 checks (including 112,000 zero-radius checks and replay of Digits) report no observed displacement-bound violations at the implemented tolerance and no changes among certified assignments. These are diagnostic checks, not independent trials or formal floating-point verification. The recorded local test suites report 21 passing tests on each platform.

Mean adjusted Rand index [@hubert1985] and normalized mutual information (uniform to gated) are 0.1484 to 0.1516 and 0.3069 to 0.3109 on Digits, and 0.8500 to 0.8756 and 0.8837 to 0.8944 on MFEAT. Exploratory paired tests on five seeds do not establish superiority; overlapping splits limit inference. MFEAT seed 23 accounts for about 76% of the summed ARI improvement. The repository examples and recorded JSON, including dataset hashes for MFEAT, enable replay and inspection; detailed statistics belong in accompanying research evidence rather than a full methods paper.

These benchmarks demonstrate a concrete audit workflow, not independent external adoption or validation of measured quality scores. No FUNSD or RVL-CDIP results are claimed for this release. The separate exact finite-world refit verifier is outside its scope. Evidence of sustained public development and actual research use remains to be established before submission.

# AI usage disclosure

OpenAI ChatGPT (GPT-6.2 in this revision) assisted with software organization, documentation, continuous integration, tests, audit implementation, numerical boundary corrections, MFEAT driver preparation, statistical analysis, figures and manuscript drafting. Recorded local tests and user-executed audits provide partial validation; the V3 analysis recomputes statistics from supplied records rather than rerunning the experiments. The authors must independently review and validate AI-assisted outputs, confirm all tools and model versions used, and verify their substantive intellectual contributions before submission. This draft does not attest completion of human verification.

# Acknowledgements

Funding, acknowledgements, authorship and affiliations require author confirmation. No funding or external contribution is inferred from the supplied materials.

# References
