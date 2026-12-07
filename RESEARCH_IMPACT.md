\# Research Impact of BARG-CC



\## Research problem



BARG-CC supports investigations into the relationship between reliability-aware feature fusion, incomplete multi-view observations, and conditional clustering stability.



\## Demonstrated research applications



The software has been applied to three research benchmarks:



\- Digits: controlled multi-view stability evaluation.

\- UCI Multiple Features: six-view clustering and stability evaluation.

\- FUNSD: document entity clustering, simulated missingness, representation geometry and reliability-score sensitivity.



\## Research-driven software development



The FUNSD geometry investigation identified unnecessary conservatism in the perturbation bound for observations with exactly one available view.



This finding motivated the singleton-aware certification improvement introduced in version 0.1.4.



At 40% simulated missingness and a score-error radius of 0.20, recorded certification coverage increased from 18.59% to 39.26%, without changing recorded ARI or NMI.



\## Scientific limitations



FUNSD semantic clustering performance remains weak. Certification coverage measures conditional assignment stability rather than semantic correctness.



Reliability scores used in the controlled corruption experiments do not constitute empirically calibrated OCR confidence.



The guarantees require fixed availability masks, frozen feature representations and fixed centroids.



\## Reproducibility



Experimental implementations and recorded evidence are available in the examples and evidence directories.



The reported experiments constitute developer-led research use. Independent external adoption has not yet been established.

