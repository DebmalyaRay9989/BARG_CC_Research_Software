# BARG-CC Research Software

[![OpenSSF Best Practices](https://www.bestpractices.dev/projects/18434/badge)](https://www.bestpractices.dev/projects/18434)
[![PyPI](https://img.shields.io/pypi/v/bargcc)](https://pypi.org/project/bargcc/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

## Reliability-Aware Multi-View Clustering

BARG-CC is an open-source Python research package for
multi-view clustering, numerical certification and
conditional stability analysis.

It helps researchers investigate whether clustering
decisions remain stable under specified changes in
representations, reliability weights and numerical precision.

## Current Release

- Software version: **0.1.9**
- Programming language: Python
- Software license: MIT
- Distribution: [PyPI](https://pypi.org/project/bargcc/0.1.9/)

## Installation

    python -m pip install bargcc==0.1.9

Verify the installed version using Python.

    from importlib.metadata import version
    print(version("bargcc"))

## Quick start

After installation, run this command in a terminal. No dataset is needed.

    bargcc certify --rho 0.1 --views 3

The JSON result includes a `kappa_limit` of about 0.752. This is the upper limit for the specified participation floor and number of available views. It is not a clustering accuracy score.

Read the [security requirements and limits](security-requirements.md) before processing data from other sources.

## Research Capabilities

- Reliability-aware multi-view clustering
- Exact rational and integer-based numerical certification
- Conservative perturbation bounds
- Conditional assignment stability analysis
- Hybrid numerical verification
- Reproducible experimental evaluation

[Explore the API reference](api-reference.md)

[Read the API guide](api.md)

## Large-Dataset Research Evidence

The published research evidence includes evaluations
using scientific text retrieval datasets and multimodal
receipt representations.

| Dataset | Repeated evaluation cases |
|---|---:|
| BEIR SciFact | 209,925 |
| SciFact-Open | 2,025,000 |
| SROIE2019 | 309,600 |
| **Total** | **2,544,525** |

These counts represent repeated evaluations across
experimental configurations. Individual documents may
contribute to multiple evaluations.

[Research evidence and reproducibility reports](https://github.com/DebmalyaRay9989/BARG_CC_Research_Software/tree/main/research-evidence/v0.1.9/large-dataset-reproducibility)

## Reported Software Quality

The archived BARG-CC 0.1.9 software quality assessment
reports the following results.

| Metric | Recorded result |
|---|---:|
| Passed tests | 463 |
| Skipped tests | 14 |
| Failed tests | 0 |
| Statement coverage | 92.61% |
| Branch coverage | 88.31% |
| Combined coverage | 91.59% |

Optional dependency tests were skipped where the
corresponding dependencies were unavailable.

[View software quality evidence](https://github.com/DebmalyaRay9989/BARG_CC_Research_Software/tree/main/research-evidence/v0.1.9/large-dataset-reproducibility/software-quality)

## Open Source Best Practices

BARG-CC has earned the OpenSSF Best Practices Passing
Badge through the voluntary self-certification programme.

The assessment covers open-source development practices,
documentation, testing, change control and security
processes. Independent security assessment remains
a separate activity.

[View the OpenSSF project assessment](https://www.bestpractices.dev/en/projects/18434)

## Historical Validation Results

The following results were recorded for the earlier
BARG-CC 0.1.6 scientific validation.

| Metric | Recorded result |
|---|---:|
| Regression tests | 270 |
| Statement coverage for v0.1.6 | 96.45% |
| Archived dataset decisions | 147,920 |
| Certified decisions | 86,006 |
| Numerical boundary stress cases | 2,412 |

## Research Scope and Limitations

Certification guarantees depend on the mathematical
assumptions and uncertainty models documented for each
implementation.

The archived experimental results do not establish
independent external replication, universal clustering
superiority or population-level statistical guarantees.

[Read the scope and limitations](scope.md)

[Review the research audit protocol](research_audit.md)

## Software Resources

- [GitHub repository](https://github.com/DebmalyaRay9989/BARG_CC_Research_Software)
- [PyPI distribution](https://pypi.org/project/bargcc/0.1.9/)
- [Source code releases](https://github.com/DebmalyaRay9989/BARG_CC_Research_Software/releases)
- [Issue tracker](https://github.com/DebmalyaRay9989/BARG_CC_Research_Software/issues)
- [Continuous integration](https://github.com/DebmalyaRay9989/BARG_CC_Research_Software/actions)
- [OpenSSF Best Practices](https://www.bestpractices.dev/en/projects/18434)

## Author

**Debmalya Ray**

International Institute of Information Technology Bangalore,
India.
