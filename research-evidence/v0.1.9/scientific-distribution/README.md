# BARG-CC v0.1.9 Scientific Distribution Evidence

## Overview

BARG-CC is an open-source Python research software
framework for numerical certification and
uncertainty-aware decision assurance.

This directory records author-side validation of
the authenticated local scientific distribution.

## Regression results

| Verification | Result |
|---|---:|
| Scientific modules preserved | 18/18 |
| Original test files preserved | 18/18 |
| Core passing tests | 463 |
| Additional unique passing tests | 22 |
| Additional neural tests | 13 |
| Additional FAISS tests | 9 |
| Total unique passing tests | 485 |
| Failures | 0 |
| Errors | 0 |
| Skips | 0 |

The extended regression includes the original core
test identities and additional optional-dependency
coverage.

## Validation environment

- Python 3.10.22
- NumPy 2.2.6
- SciPy 1.15.2
- scikit-learn 1.7.2
- PyTorch 2.10.0
- FAISS 1.14.3

## Scope and limitations

These results are author-side regression evidence.
They do not establish independent scientific replication,
universal numerical correctness, or application-level
predictive accuracy.

The local Conda binary fingerprint does not establish
equivalence to any independently built Conda-forge
artifact.

Conda-forge publication was not verified at the time
of this evidence preparation.

Original private regression reports, local environment
metadata and nested binary archives are not redistributed
in this documentation directory.

## Project resources

- PyPI: https://pypi.org/project/bargcc/
- Source: https://github.com/DebmalyaRay9989/BARG_CC_Research_Software
- Conda-forge submission: https://github.com/conda-forge/staged-recipes/pull/36319

## Licensing

The existing software license remains MIT.

The documentation in this directory is licensed under
Creative Commons Attribution 4.0 International
(CC BY 4.0). See LICENSE.md.
