\# BARG-CC Independent Software Evaluation and Research Validation



\## 1. Software identification



| Property | Details |

|---|---|

| Software name | BARG-CC |

| Software version | 0.1.5 |

| Manuscript version | V5 |

| Target journal | Journal of Open Source Software (JOSS) |

| Software license | MIT |

| Programming language | Python |

| Minimum Python version | 3.10 |

| Release date | 7 December 2026 |

| Release commit | 167c9d2b77d2e0b7f066057fc06cf0e4c4079577 |

| Evaluation status | Awaiting documented independent evaluation |



\### Public software resources



\- GitHub: https://github.com/DebmalyaRay9989/BARG\_CC\_Research\_Software

\- PyPI: https://pypi.org/project/bargcc/0.1.5/

\- GitHub release: https://github.com/DebmalyaRay9989/BARG\_CC\_Research\_Software/releases/tag/v0.1.5

\- Verified archival record: https://doi.org/10.5281/zenodo.24997018



\## 2. Purpose of independent evaluation



The purpose of this evaluation is to determine whether BARG-CC provides a scientifically meaningful, reproducible, reliable and accessible research software framework for reliability-aware multi-view learning and conditional stability certification.



The evaluation seeks to establish whether researchers who were not directly involved in software development can independently install, understand, execute and assess the software using its published documentation and research examples.



The evaluation is intended to identify both strengths and weaknesses. It is not intended to guarantee positive feedback or publication acceptance.



\## 3. Research evaluation objectives



The independent evaluation focuses on:



1\. Installation and software accessibility.

2\. Documentation quality and usability.

3\. Correctness of reliability-aware representation fusion.

4\. Mathematical interpretation of conditional stability guarantees.

5\. Exact rational-arithmetic certification.

6\. Optimized dyadic-integer certification.

7\. Hybrid interval filtering and exact fallback.

8\. Conservative numerical perturbation bounds.

9\. Reproducibility of scientific experiments.

10\. Computational performance and scalability.

11\. Scientific usefulness and research applicability.

12\. Accuracy of documented limitations.



\## 4. Existing developer validation



The following results provide a reference for independent evaluation. They are developer-executed or previously reported experimental results, not evidence of independent replication.



| Validation component | Reference result |

|---|---|

| Tagged-release regression tests | 228 passed |

| Regression failures | 0 |

| Regression skips | 0 |

| Regression execution time | 9.45 seconds |

| Validation platform | Windows |

| Python version | 3.11.18 |

| Dependency conflicts | None reported |

| MFEAT certification decisions | 8,000 |

| FUNSD certification decisions | 139,920 |

| Combined dataset decisions | 147,920 |

| Dataset configurations | 80 |

| Observed hybrid–integer disagreements | 0 |

| Additional constructed numerical stress cases | 2,412 |

| Observed stress-test disagreements against rational reference | 0 |

| Archived source files verified | 91 |

| Content differences after line-ending normalization | 0 |



The additional stress experiments were executed using archived numerical modules. Their reproduction using the public v0.1.5 package remains a separate validation objective.



\## 5. Evaluator identification



| Field | Information |

|---|---|

| Evaluator name or agreed identifier | |

| Institution or organization | |

| Research discipline | |

| Relevant technical expertise | |

| Evaluation start date | |

| Evaluation completion date | |

| Relationship to software developer | |

| Potential conflicts of interest | |

| Previous involvement in software development | |

| Consent to publish evaluation details | |



An evaluator should disclose any relationship with the developer that could affect the interpretation of the evaluation.



\## 6. Evaluation environment



| Environment component | Evaluator information |

|---|---|

| Operating system | |

| CPU architecture | |

| Processor | |

| Available memory | |

| GPU, if applicable | |

| Python version | |

| NumPy version | |

| Scikit-learn version | |

| PyTorch version, if applicable | |

| Installation method | |

| BARG-CC version | |

| Reviewed Git commit | |

| Evaluation date | |



\## 7. Independent installation protocol



Create a clean environment:



```bash

conda create -n bargcc\_evaluation python=3.11 -y

conda activate bargcc\_evaluation

```



Install the public software package:



```bash

python -m pip install bargcc==0.1.5

python -m pip check

```



Verify the installed package:



```bash

python -c "import bargcc; from importlib.metadata import version; print(version('bargcc')); print(bargcc.\_\_file\_\_)"

```



\### Installation assessment



\- \[ ] Package installed successfully from PyPI.

\- \[ ] Correct software version confirmed.

\- \[ ] Package imported from the independent environment.

\- \[ ] No dependency conflicts identified.

\- \[ ] Installation documentation sufficient.

\- \[ ] Installation difficulties documented.



Evaluator observations:



\## 8. Numerical certification evaluation



Execute the following boundary-case example:



```python

import numpy as np



from bargcc.hybrid import (

&#x20;   hybrid\_centroid\_assignment\_certificate as certify

)



x = np.array(\[\[2.0\*\*-54]])

centroids = np.array(\[\[0.0], \[1.0]])



epsilon = np.nextafter(0.5, 0.0)



for use\_filter in (True, False):

&#x20;   certified, labels = certify(

&#x20;       x,

&#x20;       centroids,

&#x20;       epsilon,

&#x20;       use\_filter=use\_filter

&#x20;   )



&#x20;   print("Hybrid filter:", use\_filter)

&#x20;   print("Certified:", certified)

&#x20;   print("Centroid:", labels)



&#x20;   assert not certified\[0]

&#x20;   assert labels\[0] == 0

```



The expected result is an uncertified assignment to centroid zero in both execution modes.



\### Numerical assessment checklist



\- \[ ] Strict certification boundary evaluated.

\- \[ ] Exact-only certification executed.

\- \[ ] Hybrid certification executed.

\- \[ ] Numerical decisions compared.

\- \[ ] Equal-distance centroid ties evaluated.

\- \[ ] Extreme numerical scales investigated.

\- \[ ] Subnormal floating-point values investigated.

\- \[ ] Overflow and underflow behavior examined.

\- \[ ] Conservative perturbation bounds assessed.

\- \[ ] Unexpected numerical behavior documented.



Evaluator observations:



\## 9. Regression test reproduction



Obtain the exact tagged source:



```bash

git clone --branch v0.1.5 --depth 1 https://github.com/DebmalyaRay9989/BARG\_CC\_Research\_Software.git

cd BARG\_CC\_Research\_Software

```



Install the documented test dependencies and any optional dependencies needed for the full test suite.



Execute:



```bash

python -m pytest -v

```



Record the actual results:



| Metric | Independent result |

|---|---|

| Tests collected | |

| Tests passed | |

| Tests failed | |

| Tests skipped | |

| Execution time | |

| Exit code | |

| Dependency issues | |



Any skipped or failed tests must be reported with their reasons.



\## 10. Scientific dataset evaluation



\### 10.1 Digits



Evaluate:



\- Multi-view representation construction.

\- Missing-view simulation.

\- Reliability-aware feature fusion.

\- Conditional assignment stability.

\- Reproducibility across random seeds.



Independent results:



\### 10.2 UCI Multiple Features (MFEAT)



Evaluate:



\- Alignment of the six supplied feature views.

\- Dimension-balanced feature preprocessing.

\- Reliability-aware versus uniform fusion.

\- Conditional certification coverage.

\- Agreement between numerical certification engines.



Independent results:



\### 10.3 FUNSD



Evaluate:



\- Document-level dataset separation.

\- Text, layout and visual representation construction.

\- Availability-mask handling.

\- Conditional stability under score uncertainty.

\- Relationship between conditional stability and semantic clustering accuracy.



Independent results:



The evaluator should retain negative results and acknowledge that improved conditional stability does not necessarily imply improved semantic clustering accuracy.



\## 11. Experimental reproduction record



| Experiment | Developer reference | Independent result | Status |

|---|---:|---|---|

| Regression tests | 228 passed | | Pending |

| MFEAT numerical decisions | 8,000 | | Pending |

| FUNSD numerical decisions | 139,920 | | Pending |

| Constructed numerical stress cases | 2,412 | | Pending |

| Hybrid–integer disagreements | 0 observed | | Pending |

| Stress-test disagreements against rational reference | 0 observed | | Pending |

| Conservative bound verification | Developer tests passed | | Pending |

| Computational benchmarks | Reported in manuscript V5 | | Pending |



Exact reproduction should only be expected when the dataset versions, experimental protocols, software dependencies, random seeds and relevant configurations match.



\## 12. Computational performance evaluation



The evaluator should assess the performance of:



\- Exact rational-arithmetic certification.

\- Exact dyadic-integer certification.

\- Hybrid interval verification.

\- Hybrid verification with partial exact fallback.

\- Hybrid verification with complete exact fallback.



| Workload | Integer runtime | Hybrid runtime | Observed speedup |

|---|---|---|---|

| 0% exact fallback | | | |

| Approximately 25% exact fallback | | | |

| 100% exact fallback | | | |



Performance measurements should document the hardware, input dimensions, number of observations, repetitions and timing aggregation method.



Hybrid certification is not assumed to be universally faster. Complete fallback may introduce overhead relative to direct exact integer certification.



\## 13. Documentation and usability assessment



Evaluate each category using a scale from 1 to 10, where 1 indicates substantial deficiencies and 10 indicates excellent quality.



| Evaluation criterion | Score | Comments |

|---|---|---|

| Installation documentation | | |

| README clarity | | |

| API documentation | | |

| Mathematical explanation | | |

| Software architecture | | |

| Example programs | | |

| Error messages | | |

| Experimental reproducibility | | |

| Numerical reliability | | |

| Computational efficiency | | |

| Scientific usefulness | | |

| Documentation of limitations | | |

| Overall software usability | | |



No score should be assigned without the evaluator examining the corresponding component.



\## 14. Scientific research applicability



The evaluator should describe an actual scientific problem for which BARG-CC was investigated or used.



| Research component | Evaluator response |

|---|---|

| Research problem | |

| Dataset or application | |

| Motivation for using BARG-CC | |

| Functions or modules used | |

| Comparison methods | |

| Scientific observations | |

| Advantages identified | |

| Limitations identified | |

| Relevance to ongoing research | |

| Potential future applications | |



Potential applications may include incomplete multi-view clustering, document intelligence, reliability-aware feature integration, uncertainty-aware scientific analysis and numerical decision verification.



These potential applications should not be represented as demonstrated adoption unless supported by actual research use.



\## 15. Scientific limitations and scope verification



\- \[ ] Fixed-feature assumptions understood.

\- \[ ] Fixed availability-mask assumptions understood.

\- \[ ] Fixed-centroid assumptions understood.

\- \[ ] Valid displacement-bound requirements understood.

\- \[ ] Numerical guarantees distinguished from semantic correctness.

\- \[ ] Reliability-score calibration limitations understood.

\- \[ ] End-to-end feature-fusion rounding limitations understood.

\- \[ ] Constructed stress cases distinguished from statistical reliability estimates.

\- \[ ] Performance limitations accurately represented.



Evaluator observations:



\## 16. Issue identification and corrective actions



| Issue ID | Description | Severity | Supporting evidence | Developer response | Resolution |

|---|---|---|---|---|---|

| | | | | | |



Severity categories:



\- Critical: invalid scientific conclusions or fundamental correctness problems.

\- High: substantial implementation or reproducibility problems.

\- Medium: documentation, usability or performance limitations.

\- Low: minor improvements or presentation issues.



All legitimate issues should be retained until reviewed and resolved.



\## 17. Independent evaluation summary



\### Identified strengths



To be completed by the evaluator.



\### Identified weaknesses



To be completed by the evaluator.



\### Scientific usefulness



To be completed by the evaluator.



\### Reproducibility assessment



To be completed by the evaluator.



\### Recommended improvements



To be completed by the evaluator.



\### Overall evaluation score



Not assigned.



\### Overall evaluation conclusion



Not yet available.



\## 18. Supporting evidence



Independent evaluations should be accompanied by appropriate supporting evidence, where available and permitted:



\- Environment configuration.

\- Installation logs.

\- Regression test logs.

\- Experimental JSON or CSV reports.

\- Benchmark results.

\- Source-code commit identifiers.

\- Dataset provenance information.

\- Reproducible execution commands.

\- Relevant GitHub issue or pull request references.



Sensitive personal information, credentials, confidential research data and restricted datasets must not be published.



\## 19. Evaluation activity history



| Date | Evaluator | Software version | Evaluation activity | Evidence | Status |

|---|---|---|---|---|---|

| | | 0.1.5 | | | Pending |



Only genuine completed activities should be entered in this record.



\## 20. Research integrity statement



This document distinguishes developer-reported validation from independent evaluation.



Successful automated tests, software publication, DOI assignment and manuscript compilation do not establish independent research adoption or peer-reviewed acceptance.



Independent evaluation results must not be fabricated, retrospectively invented or reported without supporting evidence.



Negative findings, failed experiments, numerical discrepancies and scientific limitations should be retained.



Evaluators remain responsible for their own scientific judgments. Any AI-assisted analysis must be appropriately disclosed and personally verified.



\## 21. Final evaluator declaration



Evaluator name or agreed identifier:



Institution:



Evaluation date:



Software version:



Reviewed commit:



Supporting evidence location:



Conflicts of interest:



Outstanding concerns:



Consent to publish evaluation:



Final evaluation status: Pending.



Evaluator confirmation:



\## 22. Publication status



BARG-CC v0.1.5 is publicly available through GitHub, PyPI and Zenodo.



The accompanying JOSS V5 manuscript has been prepared and successfully compiled using the official Open Journals workflow.



Independent evaluation, documented research use and remaining human scientific verification are ongoing. JOSS publication and peer-reviewed acceptance have not yet been achieved.



\---



This document is maintained as a living record of independent software evaluation, reproducibility, scientific feedback and continuous research software improvement.

