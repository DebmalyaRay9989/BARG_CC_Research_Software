



\# BARG-CC Human Verification and Research Integrity Record



\## 1. Software identification



| Property | Information |

|---|---|

| Software | BARG-CC |

| Software version | 0.1.5 |

| JOSS manuscript version | V5 |

| Release date | 7 December 2026 |

| License | MIT |

| Programming language | Python |

| Python requirement | ≥ 3.10 |

| Reviewed release commit | 167c9d2b77d2e0b7f066057fc06cf0e4c4079577 |

| GitHub | https://github.com/DebmalyaRay9989/BARG\_CC\_Research\_Software |

| PyPI | https://pypi.org/project/bargcc/0.1.5/ |

| Verified Zenodo archive | https://doi.org/10.5281/zenodo.24997018 |



The purpose of this document is to maintain a transparent and auditable record of software validation, scientific verification, reproducibility, human intellectual contributions and publication preparation.



Automated validation is distinguished from human scientific review. Successful automated tests do not establish complete mathematical correctness, scientific validity or publication eligibility.



\---



\## 2. Completed technical validation



The following results are supported by recorded developer-executed validation logs.



| Validation component | Recorded result |

|---|---|

| GitHub v0.1.5 release | Published |

| PyPI v0.1.5 package | Published |

| Tagged-release regression tests | 228 passed |

| Failed regression tests | 0 |

| Skipped regression tests | 0 |

| Regression execution time | 9.45 seconds |

| Validation platform | Windows |

| Validation Python version | 3.11.18 |

| Dependency verification | No broken requirements |

| Repository license | MIT |

| PyPI license expression | MIT |

| Official JOSS draft compilation | Successful |

| Zenodo archive download | Successful |

| Zenodo published MD5 checksum | Matched |

| Archived source files | 91 |

| Byte-identical files | 5 |

| Line-ending-only differences | 86 |

| Remaining content differences | 0 |

| Missing or additional files | 0 |



The Zenodo archive matches the tagged GitHub source after CRLF/LF normalization. The ZIP archives are not byte-for-byte identical.



The validation was performed by the developer. Independent third-party replication has not yet been established.



\---



\## 3. Mathematical verification



\### 3.1 Reliability-aware representation fusion



\- \[ ] Availability-masked reliability gating derivation independently reviewed.

\- \[ ] Participation-floor derivation independently reviewed.

\- \[ ] Dimension-balanced feature representation assumptions reviewed.

\- \[ ] Reliability-score perturbation assumptions verified.

\- \[ ] Multi-view perturbation bound independently derived.

\- \[ ] Singleton-view invariance independently verified.

\- \[ ] Saturation behavior of the perturbation bound reviewed.



\### 3.2 Conditional stability certification



\- \[ ] Strict nearest-centroid assignment criterion independently derived.

\- \[ ] Treatment of equal-distance centroid ties verified.

\- \[ ] Fixed-centroid assumptions reviewed.

\- \[ ] Fixed-feature and fixed-availability assumptions reviewed.

\- \[ ] Supplied displacement-bound requirements reviewed.

\- \[ ] Sufficient certification conditions distinguished from necessary conditions.



\### 3.3 Exact numerical verification



\- \[ ] Exact rational-arithmetic predicate independently derived.

\- \[ ] Squared-distance transformation verified.

\- \[ ] Strict polynomial inequality equivalence reviewed.

\- \[ ] Dyadic-integer conversion and scaling independently reviewed.

\- \[ ] Exact centroid ordering and tie handling verified.

\- \[ ] Extreme-scale numerical behavior reviewed.



\### 3.4 Hybrid interval verification



\- \[ ] Interval-enclosure correctness independently reviewed.

\- \[ ] Outward-rounding assumptions verified.

\- \[ ] Floating-point error propagation reviewed.

\- \[ ] Exact fallback decision conditions verified.

\- \[ ] IEEE 754 binary64 arithmetic assumptions reviewed.

\- \[ ] Subnormal-number handling reviewed.

\- \[ ] Overflow and underflow behavior reviewed.

\- \[ ] Hybrid and exact-only execution paths reviewed.



\### 3.5 Conservative perturbation bounds



\- \[ ] Conservative norm calculation reviewed.

\- \[ ] Upward-rounded displacement-bound calculation reviewed.

\- \[ ] Singleton-specific zero displacement bound verified.

\- \[ ] Minimal representable upper-bound calculation reviewed.

\- \[ ] Rejection of nonrepresentable finite bounds verified.



\---



\## 4. Software implementation verification



\### Core implementation



\- \[ ] `src/bargcc/core.py` reviewed.

\- \[ ] `src/bargcc/estimators.py` reviewed.

\- \[ ] `src/bargcc/audit.py` reviewed.

\- \[ ] `src/bargcc/selection.py` reviewed.

\- \[ ] `src/bargcc/cli.py` reviewed.



\### Numerical implementation



\- \[ ] `src/bargcc/exact.py` reviewed.

\- \[ ] `src/bargcc/exact\_integer.py` reviewed.

\- \[ ] `src/bargcc/hybrid.py` reviewed.

\- \[ ] `src/bargcc/conservative\_bounds.py` reviewed.



\### Neural reference implementation



\- \[ ] `src/bargcc/neural.py` reviewed.

\- \[ ] Neural architecture and tensor dimensions verified.

\- \[ ] Training and inference behavior reviewed.

\- \[ ] Optional dependency requirements reviewed.

\- \[ ] Neural reference implementation distinguished from state-of-the-art performance claims.



\### Software engineering



\- \[ ] Public API and documentation consistency checked.

\- \[ ] Input validation and exception handling reviewed.

\- \[ ] Fail-closed decision behavior reviewed.

\- \[ ] Automated test assertions independently examined.

\- \[ ] Dependency compatibility reviewed.

\- \[ ] Security and privacy implications evaluated.



\---



\## 5. Release and distribution verification



\- \[x] GitHub v0.1.5 release availability confirmed.

\- \[x] PyPI v0.1.5 publication confirmed.

\- \[x] GitHub release tag identified.

\- \[x] Tagged-release regression suite executed successfully.

\- \[x] MIT repository license verified.

\- \[x] PyPI MIT license expression verified.

\- \[x] Zenodo archive downloaded and checksum verified.

\- \[x] Archived contents compared against the tagged source.

\- \[ ] Clean PyPI installation results recorded.

\- \[ ] Published wheel and source distribution contents independently inspected.

\- \[ ] Public-package numerical certification example reproduced.

\- \[ ] CITATION.cff schema validation confirmed.

\- \[ ] Final README and DOI metadata synchronized.

\- \[ ] Authoritative Zenodo record selected.

\- \[ ] Zenodo version metadata confirmed.

\- \[ ] Possible duplicate Zenodo records resolved.



\---



\## 6. Experimental verification



\### 6.1 Digits dataset



\- \[ ] Dataset provenance verified.

\- \[ ] Derived-view construction reviewed.

\- \[ ] Train/test separation verified.

\- \[ ] Missing-view simulation reviewed.

\- \[ ] Random-seed configuration verified.

\- \[ ] Clustering and stability results reproduced.



\### 6.2 UCI Multiple Features (MFEAT)



\- \[ ] Dataset provenance and usage rights reviewed.

\- \[ ] Six-view representation alignment verified.

\- \[ ] Feature preprocessing and scaling reviewed.

\- \[ ] Train/test protocol independently examined.

\- \[ ] Reported numerical decisions checked.

\- \[ ] Experimental results reproduced against the released software.



\### 6.3 FUNSD dataset



\- \[ ] Dataset provenance and usage rights reviewed.

\- \[ ] Document-level train/test separation verified.

\- \[ ] Text, layout and visual representation construction reviewed.

\- \[ ] Missing-view simulation independently examined.

\- \[ ] Reliability-score construction reviewed.

\- \[ ] Experimental provenance and source checksums verified.

\- \[ ] Negative semantic clustering results accurately reported.

\- \[ ] Stability improvements distinguished from semantic accuracy improvements.



\---



\## 7. Numerical stress-test verification



The enhanced JOSS V5 manuscript reports:



| Experimental component | Reported result |

|---|---|

| MFEAT experimental configurations | 20 |

| MFEAT numerical decisions | 8,000 |

| FUNSD experimental configurations | 60 |

| FUNSD numerical decisions | 139,920 |

| Combined numerical decisions | 147,920 |

| Observed hybrid–integer disagreements | 0 |

| Additional constructed numerical stress cases | 2,412 |

| Observed stress-test disagreements against rational reference | 0 |



The dataset evaluations are developer-reported results. The additional stress experiments were performed on archived numerical modules and must be distinguished from final-release replication.



\- \[ ] All experimental results checked against original evidence.

\- \[ ] Rational-reference implementation independently reviewed.

\- \[ ] Boundary-case generation methodology reviewed.

\- \[ ] Multidimensional numerical stress cases reviewed.

\- \[ ] Extreme-scale and subnormal cases reviewed.

\- \[ ] Published-package stress-test reproduction completed.

\- \[ ] Runtime benchmark measurements reproduced.

\- \[ ] Module checksums and experiment provenance confirmed.

\- \[ ] Negative and contradictory results retained.



Repeated numerical decisions and constructed stress cases must not be represented as independent statistical trials.



\---



\## 8. Computational performance verification



\- \[ ] Rational versus dyadic-integer benchmark methodology reviewed.

\- \[ ] Exact-integer versus hybrid benchmark methodology reviewed.

\- \[ ] Hardware and software environment documented.

\- \[ ] Timing repetition and aggregation methodology reviewed.

\- \[ ] Zero-fallback workload reproduced.

\- \[ ] Partial-fallback workload reproduced.

\- \[ ] Full-fallback workload reproduced.

\- \[ ] Performance limitations accurately disclosed.



Hybrid certification is not universally faster than direct exact arithmetic. When all observations require exact fallback, interval filtering can introduce additional computational overhead.



\---



\## 9. Scientific limitations



The following limitations must remain explicit in the manuscript and documentation:



\- Certification is conditional on fixed feature embeddings, availability masks and centroids.

\- Supplied displacement bounds must satisfy the stated mathematical assumptions.

\- Numerical verification applies to the represented numerical inputs.

\- End-to-end floating-point error verification of feature fusion is outside the current guarantee.

\- Reliability-score calibration is not established by certification.

\- Conditional stability does not necessarily imply semantic clustering accuracy.

\- Constructed numerical stress experiments do not establish a population-level failure probability.

\- Experimental runtime improvements are hardware- and workload-dependent.

\- Independent research adoption remains to be documented.



\- \[ ] All limitations understood and personally verified.

\- \[ ] Software documentation accurately reflects these limitations.

\- \[ ] Manuscript claims remain within the demonstrated mathematical and experimental scope.



\---



\## 10. Manuscript verification



Manuscript version: V5



Target journal: Journal of Open Source Software (JOSS)



\- \[x] Official JOSS draft PDF compilation completed.

\- \[ ] Original searchable PDF preserved.

\- \[ ] Final manuscript personally reviewed.

\- \[ ] Summary and statement of need reviewed.

\- \[ ] State-of-the-field comparison independently checked.

\- \[ ] Software design description verified against implementation.

\- \[ ] Architecture diagram verified against implementation.

\- \[ ] Mathematical equations independently verified.

\- \[ ] Experimental tables checked against original results.

\- \[ ] Computational benchmarks checked against original evidence.

\- \[ ] Research impact statement verified.

\- \[ ] All bibliographic references independently checked.

\- \[ ] Software availability links verified.

\- \[ ] AI usage disclosure reviewed and finalized.

\- \[ ] Acknowledgements and funding information confirmed.



\---



\## 11. Research integrity and human intellectual contributions



\- \[ ] Human intellectual contributions documented.

\- \[ ] Original scientific decisions and their rationale recorded.

\- \[ ] Mathematical contributions personally understood and verified.

\- \[ ] AI-assisted source code individually reviewed.

\- \[ ] AI-assisted manuscript content individually reviewed.

\- \[ ] AI-assisted experimental scripts independently examined.

\- \[ ] AI-generated or AI-assisted references independently verified.

\- \[ ] Actual AI usage accurately disclosed.

\- \[ ] All manuscript authorship contributions confirmed.

\- \[ ] Consent obtained from all listed authors.

\- \[ ] Third-party software attribution verified.

\- \[ ] Dataset licensing and usage rights verified.

\- \[ ] Funding and competing interests accurately disclosed.

\- \[ ] No fabricated experimental results, evaluations or adoption claims included.



Automated testing, AI-assisted review and successful manuscript compilation do not replace substantive human intellectual contributions or personal scientific verification.



\---



\## 12. Independent user evaluation



Current status: Pending documented independent evaluation.



| Evaluation field | Information |

|---|---|

| Evaluator | |

| Evaluation date | |

| Software version | |

| Operating system | |

| Python version | |

| Installation method | |

| Research application | |

| Functions evaluated | |

| Reproduced results | |

| Identified limitations | |

| Reported issues | |

| Corrective actions | |

| Supporting evidence | |



Only genuine evaluations should be recorded. Independent adoption, research use and external feedback must not be inferred from repository activity or package availability alone.



\---



\## 13. Research impact and sustainable development



\- \[ ] Genuine research applications documented.

\- \[ ] Scientific problems addressed by the software recorded.

\- \[ ] Reproducible research workflows maintained.

\- \[ ] Research-use evidence publicly documented where appropriate.

\- \[ ] Public issues and legitimate user feedback addressed.

\- \[ ] Software maintenance activities documented.

\- \[ ] Contributions and development history preserved.

\- \[ ] Current JOSS submission eligibility requirements reviewed.

\- \[ ] Required sustained public development period established.



Software publication on GitHub, PyPI and Zenodo does not automatically establish eligibility for JOSS peer review.



\---



\## 14. Verification activity log



| Date | Verification activity | Result | Evidence |

|---|---|---|---|

| 2026-12-07 | GitHub v0.1.5 release | Published | GitHub release record |

| 2026-12-09 | Tagged-release regression validation | 228 passed in 9.45 seconds | Developer validation log |

| 2026-12-09 | License verification | MIT | Repository and PyPI metadata |

| 2026-12-09 | Zenodo checksum verification | Passed | Published MD5 checksum |

| 2026-12-09 | Archived source comparison | 91 files matched after line-ending normalization | Developer archive comparison output |

| Pending | Published-package numerical reproduction | Not yet confirmed | |

| Pending | Human mathematical review | Not yet confirmed | |

| Pending | Independent research evaluation | Not yet confirmed | |



\---



\## 15. Final completion record



Reviewer name:



Reviewer affiliation:



Review date:



Reviewed software version: 0.1.5



Reviewed release commit: 167c9d2b77d2e0b7f066057fc06cf0e4c4079577



Reviewed manuscript version: V5



Reviewed manuscript commit:



Supporting evidence location:



Outstanding mathematical issues:



Outstanding implementation issues:



Outstanding reproducibility issues:



Outstanding authorship or research integrity issues:



Corrective actions required:



Final human verification status: Pending completion.



JOSS submission eligibility: Not yet established.



Reviewer signature or confirmation:



\---



\## Verification policy



Only mark an item complete after the corresponding verification has actually been performed and supporting evidence is available.



Preserve failed tests, negative results, unresolved issues and scientific limitations.



Do not retrospectively manufacture development activity, independent evaluations or research-impact evidence.



Maintain this document as a living verification record throughout the software development and publication process.

















