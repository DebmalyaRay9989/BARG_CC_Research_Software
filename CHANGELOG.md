# Changelog

## [0.1.9]

### Licensing and packaging

- Added explicit MIT licensing and copyright identifiers
  to original Python source files.
- Added file-specific repository licensing annotations.
- Separated identified CC BY 4.0 research evidence from
  the MIT Python software distributions.
- Included the Voronoi reference helper required by
  packaged regression tests.
- Preserved historical research evidence and archive checksums.

### Validation

- Verified AST equivalence of all 82 Python files against
  v0.1.8 before updating the current version declaration.
- No numerical algorithm changes are intended.
- Historical benchmark replay and archive redistribution
  permissions remain separate verification matters.


## [0.1.7] - Release candidate

### Added
- Exact Voronoi-based fixed-centroid certification.
- PreparedVoronoiCertificate reusable API.
- Cached exact geometric certification.
- Exact pairwise centroid-distance caching.
- Document-derived certification and runtime benchmarks.

### Validation
- 343 passing local regression tests.
- 805 synthetic certification instances.
- 22,400 archived document-derived instances.
- 7,940 additional geometric certifications.
- Zero observed geometric oracle disagreements.
- 448,000 repeated optimization evaluations.
- 1.72-fold amortized geometric speedup.
- 1.14% amortized overhead versus the legacy
  distance-gap engine on the evaluated workload.

### Limitations
- Certification requires fixed centroids and valid
  displacement bounds.
- Runtime results are workload-specific.
- Improved certification does not imply improved
  semantic clustering accuracy.
- The prepared cache requires O(K^2) distance storage.


## [0.1.6] - Development candidate

### Added
- 42 additional behavioral regression tests.
- Extended validation of statistical selection and neural components.
- Windows regression and statement coverage evidence.

### Changed
- Synchronized package, runtime and citation version metadata.
- Increased regression suite from 228 to 270 tests.
- Increased statement coverage from 90.65% to 96.45%.

### Verified
- All 270 regression tests passed on Windows.
- No broken package dependencies.
- Exact rational, dyadic integer and hybrid certification source
  hashes match the archived v0.1.5 boundary audit.
- Original boundary experiment driver hash verified.

### Limitations
- Certification remains conditional on fixed representations,
  availability masks, centroids and valid displacement bounds.
- Statement coverage does not establish mathematical correctness.
- Final release approval and human verification remain outstanding.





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





