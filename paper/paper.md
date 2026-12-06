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

Weighted block concatenation preserves individual view coordinates and permits unequal feature dimensions. An optional dimension-balancing control reduces the influence of block width, while optional row normalization changes the geometry and therefore requires care when applying displacement bounds. The software provides a separate fixed-mask, frozen-feature perturbation calculation: the researcher supplies a maximum view norm and an upper bound on score error. When the perturbation region and preprocessing satisfy the stated assumptions, a nearest-centroid assignment is certified by comparing the gap between the closest two centers with twice the displacement bound. Ties are not certified. Neither the calculation nor its numerical implementation establishes a guarantee for changing masks, newly trained encoders or refitted centroids. The floating-point implementation is not formally outward-rounded.

The library uses NumPy arrays and scikit-learn estimators for the main workflow, with PyTorch as an optional dependency for a neural reference component. The neural module is a building block rather than a released trained model. The selective-adoption utility accepts externally justified simultaneous lower confidence bounds and returns a fallback when evidence is insufficient or invalid; it does not infer statistical coverage. Separating these components permits lightweight CPU-based usage, keeps the optional neural dependency out of the core installation and makes each assumption easier to test. The trade-off is that feature extraction, quality-model fitting, train/test protocol design and uncertainty calibration remain the researcher's responsibility. A command-line interface, examples, API documentation and automated tests accompany the implementation.

# Research impact statement

BARG-CC supports controlled studies of the distinction between participation, stability and clustering utility. The development candidate adds a reusable held-out audit with explicit split validation, uniform and gated K-means comparators, optional label-based evaluation, and multiple score-error radii. The input interface accepts aligned pre-extracted feature matrices; it is dataset-agnostic and does not supply document feature extractors. The [public software repository](https://github.com/DebmalyaRay9989/BARG_CC_Research_Software) and [published predecessor v0.1.2](https://pypi.org/project/bargcc/0.1.2/) are available. The candidate is not yet published or assigned a DOI.

For a reproducible functionality audit, the 1,797 scikit-learn handwritten digit observations [@digitsloader] are split into three nonoverlapping pixel blocks (24, 24 and 16 coordinates). For each of five seeds (11, 23, 42, 47 and 59), 1,437 training and 360 held-out rows are selected using a stratified split; masks simulate 20% missingness with all-missing rows repaired, and quality scores are synthetic. Blocks are norm-scaled per row before fusion. Gate strength is 0.7 and the requested participation floor is 0.1. For a fixed mask with $M$ available views and maximum scaled block norm $R$, the sufficient displacement bound is $\epsilon=R\sqrt{M}\min(\kappa\delta,\sqrt{2})$ at score-error radius $\delta$. A nearest-centroid distance gap greater than $2\epsilon$ certifies the assignment under these assumptions. Centroids are fitted on training rows and held fixed throughout the audit.

Across five runs, mean certified coverage at radii 0, 0.05, 0.1 and 0.2 is 100%, 84.11%, 61.33% and 12.50%, respectively (Figure 1). Each radius contributes 36,000 sampled checks (20 perturbations per held-out row per seed), for 144,000 total checks. No sampled displacement exceeds the calculated bound at the implemented numerical tolerance and no certified assignment changes. The gated and uniform mean ARI [@hubert1985] is 0.152 and 0.148, respectively; mean normalized mutual information is 0.311 and 0.307. These descriptive differences do not establish superiority. All 21 local automated tests pass in the recorded environment, including the optional neural forward test. The experiment driver, JSON results and environment metadata permit replay. The sampled checks complement the sufficient real-arithmetic condition; they do not establish formal floating-point correctness.

![Mean certification coverage and observed range across five constructed-view digit runs. The shaded area is a min–max range, not a confidence interval.](coverage.png){#fig:coverage width="95%"}

The audit illustrates the software's use for controlled experiments, not independent external research uptake. Natural multi-view validation, evidence of actual research use and sustained public development remain outstanding. FUNSD and RVL-CDIP feature inputs are supported through the generic NPZ interface, but no experiments on these datasets are claimed. The separately staged exact finite-world refit verifier is excluded from this package.

# AI usage disclosure

OpenAI ChatGPT (GPT-6.2 in this revision) assisted with software organization, documentation, continuous integration configuration, tests, the multi-seed audit implementation, numerical boundary corrections, figure generation and manuscript drafting. The expanded tests and audit were executed against the development candidate. The authors must independently review, edit and validate all AI-assisted outputs, confirm the full history of tool and model usage, and verify that the primary scientific and architectural decisions are their own before submission. This draft does not attest that the required human review has already been completed.

# Acknowledgements

Funding, acknowledgements, software authorship and affiliations are subject to confirmation by the authors before submission. No funding or external contribution is inferred from the recovered materials.

# References
