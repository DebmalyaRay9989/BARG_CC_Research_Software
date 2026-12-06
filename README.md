# BARG-CC Python research software

[![PyPI](https://img.shields.io/pypi/v/bargcc)](https://pypi.org/project/bargcc/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python tests](https://github.com/DebmalyaRay9989/BARG_CC_Research_Software/actions/workflows/ci.yml/badge.svg)](https://github.com/DebmalyaRay9989/BARG_CC_Research_Software/actions/workflows/ci.yml)

**Development candidate 0.1.3 — not a published release.** The previously published version is [0.1.2](https://pypi.org/project/bargcc/0.1.2/). Its repository lists [Zenodo DOI 10.5281/zenodo.24885149](https://doi.org/10.5281/zenodo.24885149); confirm the exact archived version before citing. No new DOI or JOSS publication is claimed.

BARG-CC investigates how user-supplied reliability scores and availability masks affect multi-view feature fusion and conditional nearest-centroid stability. The library provides bounded masked gating, weighted block fusion, train-only K-means fitting, fixed-centroid perturbation diagnostics, a fail-closed decision rule and an optional PyTorch reference architecture.

## Installation

Published version:

```bash
python -m pip install bargcc==0.1.2
python -m pip install "bargcc[torch]==0.1.2"
```

Development source (Python 3.10+; from repository root):

```bash
python -m pip install -e ".[dev]"
# Optional neural functionality and complete test suite:
python -m pip install -e ".[dev,torch]"
python -m pytest -q
```

## Quickstart

```python
import numpy as np
from bargcc import fuse_blocks, certified_strength, BARGCCKMeans
rng = np.random.default_rng(0)
views = [rng.normal(size=(100, 12)), rng.normal(size=(100, 8)), rng.normal(size=(100, 4))]
mask = np.ones((100, 3), dtype=bool)
mask[::5, 1] = False
scores = rng.uniform(size=(100, 3))
kappa = certified_strength(0.1, 3)
z, weights, certificate = fuse_blocks(views, mask, scores, kappa=kappa, rho=0.1)
print(z.shape, certificate.certified)
model = BARGCCKMeans(n_clusters=4, kappa=kappa, rho=0.1, random_state=0)
model.fit((views, mask, scores))
print(model.labels_[:5])
```

```bash
bargcc certify --rho 0.1 --views 3
bargcc fuse inputs.npz output.npz --rho 0.1 --kappa 0.7 --dimension-balance
```

## Reproduce the research audit

```bash
python examples/quickstart.py
python examples/neural_reference.py
python examples/digits_stability_audit.py
python examples/research_audit.py --output evidence/digits_multiseed_replay.json
```

Five seeded runs on constructed pixel-block views of scikit-learn digits compare uniform and reliability-weighted fusion. See [recorded results](evidence/digits_multiseed_v013.json) and [audit protocol](docs/research_audit.md). On the recorded Linux environment, 21 automated tests passed and 144,000 sampled perturbation checks found no observed displacement violation or certified assignment change. This is a controlled functionality demonstration, not external research adoption, a natural multimodal benchmark or proof of floating-point correctness.

For FUNSD, RVL-CDIP or other datasets, supply authorized, aligned, pre-extracted feature matrices, explicit train/test indices and quality scores; see the [NPZ schema](docs/research_audit.md). No dataset, pretrained model or document encoder is bundled, and no results for these datasets are claimed.

## Scope and documentation

- [API](docs/api.md), [research audit](docs/research_audit.md), [scope](docs/scope.md), [architecture mapping](ARCHITECTURE_MAPPING.md)
- [Release checklist](docs/release_checklist.md), [changelog](CHANGELOG.md), [contributing](CONTRIBUTING.md)
- [JOSS draft](paper/paper.md), [author review gates](paper/BEFORE_SUBMISSION.md)

Certificates assume fixed masks, frozen features and fixed centroids. The score-error bound must be independently justified. The audit does not apply post-fusion row normalization, and it is not formally outward-rounded. The neural module is a reference building block, not a trained model. The exact finite-world refit verifier is excluded pending rights verification. MIT applies to the core package, not third-party datasets or models. The draft paper and AI-assisted changes require independent human review before release or submission.
