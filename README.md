

\# BARG-CC v0.1.5 — Exact and Hybrid Numerical Certification



BARG-CC is an open-source Python research software package for reliability-aware multi-view feature fusion, uncertainty-aware representation learning and numerically verified conditional nearest-centroid stability certification.



\## Major enhancements in v0.1.5



\- Availability-masked reliability gating and dimension-balanced feature fusion.

\- Singleton-aware and multi-view perturbation bounds.

\- Numerically robust Euclidean distance evaluation.

\- Exact rational-arithmetic certification.

\- Optimized dyadic-integer certification.

\- Hybrid interval filtering with exact arithmetic fallback.

\- Conservative upward-rounded perturbation bounds.

\- PyTorch neural reference implementation.

\- Command-line interfaces and reproducible experimental workflows.



\## Scientific validation



The tagged v0.1.5 software release successfully passed all \*\*228 automated regression tests\*\*, with no reported failures, skipped tests or broken dependencies in the Windows validation environment.



Research evaluations cover Digits, UCI Multiple Features (MFEAT) and FUNSD.



The developer-reported MFEAT and FUNSD experiments encompass \*\*147,920 numerical certification decisions across 80 experimental configurations\*\*, with no observed disagreements between hybrid and exact integer certification.



Additional experiments on archived numerical modules evaluated \*\*2,412 numerical stress cases\*\*, with no observed disagreements against the rational reference implementation.



The FUNSD experiments demonstrate that improved conditional stability does not necessarily imply improved semantic clustering accuracy.



\## Scientific limitations



Certification remains conditional on fixed embeddings, availability masks, centroids and valid displacement bounds. End-to-end feature-fusion rounding verification, reliability-score calibration and unrestricted semantic robustness remain outside the current guarantees.



\## Installation



```bash

pip install bargcc==0.1.5

```



Python requirement: Python 3.10 or later.



\## Software availability



\- \*\*PyPI:\*\* https://pypi.org/project/bargcc/0.1.5/

\- \*\*GitHub:\*\* https://github.com/DebmalyaRay9989/BARG\_CC\_Research\_Software

\- \*\*Official release:\*\* https://github.com/DebmalyaRay9989/BARG\_CC\_Research\_Software/releases/tag/v0.1.5

\- \*\*Zenodo archive:\*\* https://doi.org/10.5281/zenodo.24997018

\- \*\*License:\*\* MIT



The Zenodo archive was compared against the tagged GitHub release. All 91 file contents matched after Windows/Unix line-ending normalization, with no missing files, additional files or remaining content differences.



\## Publication status



BARG-CC v0.1.5 is publicly released through GitHub, PyPI and Zenodo.



An accompanying research software manuscript has been prepared using the official Journal of Open Source Software (JOSS) template. JOSS publication and peer-reviewed acceptance have not yet been achieved.




[![PyPI](https://img.shields.io/pypi/v/bargcc)](https://pypi.org/project/bargcc/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![Regression Tests](https://img.shields.io/badge/Regression%20Tests-228%20passed-brightgreen)](https://github.com/DebmalyaRay9989/BARG_CC_Research_Software/actions)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24997018.svg)](https://doi.org/10.5281/zenodo.24997018)
[![Publication](https://img.shields.io/badge/JOSS-Manuscript%20Prepared-orange)](paper/paper.md)










