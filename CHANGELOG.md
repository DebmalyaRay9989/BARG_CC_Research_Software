# Changelog



\[0.1.4] — Unreleased



## Added



\- Singleton-aware perturbation certification for observations with exactly one available view.

\- Regression tests for singleton invariance, centroid ties, invalid inputs and multi-view backward compatibility.

\- FUNSD document entity clustering research experiments.

\- Controlled feature geometry and dimension-balancing ablation.

\- Automated comparison of previous and candidate experimental results.



## Changed



\- The score-induced displacement bound is exactly zero for singleton-view observations under fixed masks and frozen embeddings.

\- Existing perturbation bounds for observations with two or more available views remain unchanged.

\- Boolean values are explicitly rejected as available-view counts.



## Scientific Findings



\- FUNSD experiments demonstrate a distinction between conditional assignment stability and semantic clustering utility.

\- Dimension balancing improves certification coverage under the evaluated protocol but does not improve semantic clustering ARI.

\- Singleton-aware certification addresses unnecessary conservatism identified during applied research.



## Limitations



\- Guarantees remain conditional on fixed availability masks, frozen feature representations and fixed centroids.

\- Synthetic corruption scores are not equivalent to measured OCR reliability.

\- Semantic clustering superiority is not established.

\- Candidate release verification must be completed before publication.



## 0.1.3 — development candidate (unreleased)

* Added reusable held-out stability audit and multi-seed / multi-radius experiment driver with explicit split validation and optional ARI/NMI.
* Added generic aligned-feature NPZ input and recorded digits results; no external dataset results claimed.
* Corrected runtime version, repository URLs and obsolete installation instructions.
* Reject empty availability arrays and avoid overstating the displayed floor for very large unrestricted gate strengths.
* Added eight test cases, documentation and V2 draft paper. Human review, CI and release authorization remain outstanding.

## 0.1.2 — published predecessor

* Source archive supplied by the author includes Windows test evidence (13 passed), DOI badge and versioned distribution metadata.

## Earlier repository organization

* Original numerical implementation, CI, contribution guidance and CLI integration tests. No reconstructed historical commits or development activity claimed.





