[![Documentation](https://img.shields.io/badge/docs-GitHub%20Pages-blue)](https://debmalyaray9989.github.io/BARG_CC_Research_Software/)
[![PyPI](https://img.shields.io/pypi/v/bargcc)](https://pypi.org/project/bargcc/)
[![Monthly Downloads](https://img.shields.io/pypi/dm/bargcc)](https://pypistats.org/packages/bargcc)
[![Weekly Downloads](https://img.shields.io/pypi/dw/bargcc)](https://pypistats.org/packages/bargcc)
[![Daily Downloads](https://img.shields.io/pypi/dd/bargcc)](https://pypistats.org/packages/bargcc)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![Public PyPI Validation](https://github.com/DebmalyaRay9989/BARG_CC_Research_Software/actions/workflows/public-package.yml/badge.svg)](https://github.com/DebmalyaRay9989/BARG_CC_Research_Software/actions/workflows/public-package.yml)
[![GitHub stars](https://img.shields.io/github/stars/DebmalyaRay9989/BARG_CC_Research_Software?style=social)](https://github.com/DebmalyaRay9989/BARG_CC_Research_Software/stargazers)

# BARG-CC — Reliability-Aware Multi-View Clustering and Numerical Certification

BARG-CC is an open-source Python research framework for reliability-aware multi-view clustering, conditional stability certification, uncertainty quantification and numerically verified decision assurance.

## Key Features

- Reliability-aware multi-view clustering.
- Bounded reliability gating and availability masking.
- Dimension-balanced feature fusion.
- Exact rational arithmetic certification.
- Optimized dyadic integer certification.
- Hybrid interval filtering with exact arithmetic fallback.
- Conservative displacement bounds.
- Optional PyTorch neural reference implementation.
- Reproducible scientific experiments and automated validation.

## Scientific Validation — v0.1.6

| Validation metric | Result |
|---|---:|
| Regression tests passed | 270 |
| Statement coverage | 96.45% |
| Archived experimental configurations | 80 |
| Archived dataset decisions | 147,920 |
| Certified dataset decisions | 86,006 |
| Numerical boundary stress cases | 2,412 |
| Direct rational boundary checks | 1,512 |
| Observed boundary audit disagreements | 0 |

## Installation

`pip install bargcc`

Optional neural functionality:

`pip install "bargcc[torch]"`

## Research Scope

Certification remains conditional on fixed feature representations, availability masks, reference centroids and valid displacement bounds. Numerical agreement does not establish universal correctness or semantic clustering superiority. Archived dataset summaries have been checked for consistency rather than independently reproduced in full.

## Research Software Repository

https://github.com/DebmalyaRay9989/BARG_CC_Research_Software

## Research Impact and Validation

See [Research Impact and Scientific Validation](RESEARCH_IMPACT.md)
for experimental evidence, reproducibility information,
scientific limitations and research applications.

## Author and Maintainer

Debmalya Ray

International Institute of Information Technology Bangalore (IIIT Bangalore), India.

## License

MIT License.




## Interactive Research Tutorial

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DebmalyaRay9989/BARG_CC_Research_Software/blob/main/notebooks/BARG_CC_Interactive_Tutorial.ipynb)

Explore reliability-aware multi-view clustering,
missing-view simulation and numerical certification
without local installation.


## Scientific Benchmark and Reproducibility

### Digits Multi-View Clustering Benchmark

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DebmalyaRay9989/BARG_CC_Research_Software/blob/main/notebooks/BARG_CC_Digits_Benchmark.ipynb)

- 1,797 real handwritten digit images
- Three constructed complementary views
- Five random seeds
- Three simulated missing-view probabilities
- 30 experimental configurations
- Uniform and reliability-gated comparisons
- ARI and NMI evaluation
- Participation-floor verification
- Reproducible CSV results


### UCI Multiple Features Scientific Benchmark

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DebmalyaRay9989/BARG_CC_Research_Software/blob/main/notebooks/BARG_CC_Multiple_Features_Benchmark.ipynb)

- 2,000 real-world samples
- Six native feature views
- 649 feature dimensions
- Ten reproducible random seeds
- Six comparative methods
- 240 experimental evaluations
- Validation-selected bounded gating
- Automated scientific evidence export

