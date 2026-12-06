# BARG-CC Python package (`bargcc`)

Installable research library built from the BARG-CC IEEE TNNLS architecture, **not** a reproduction of the manuscript's archived neural checkpoints or published experimental results. Main features:

* Certified availability-masked softmax (no post-hoc probability flooring)
* Guaranteed minimum participation share under the manuscript's restricted gate strength
* Score-weighted block concatenation and transparent geometric controls
* Fixed-mask / fixed-embedding perturbation and frozen-centroid assignment certificates
* scikit-learn-compatible block transformer and training-only fitted K-means wrapper
* Fail-closed selective-adoption decision when **externally justified** simultaneous lower bounds are supplied
* Optional PyTorch per-view encoder and residual fusion reference scaffold
* CLI, tests and examples



## DOI

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24885149.svg)](https://doi.org/10.5281/zenodo.24885149)
[![PyPI](https://img.shields.io/pypi/v/bargcc)](https://pypi.org/project/bargcc/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-13%20passed-brightgreen)](evidence/test_results_v012.txt)
[![Python](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)


## Install

From the unpacked release directory:

```powershell
python -m pip install .
```

Or install the prebuilt wheel locally:

```powershell
python -m pip install ./dist/bargcc-0.1.0-py3-none-any.whl
```

Optional neural module:

```powershell
python -m pip install '.\[torch]'
```

**IMPORTANT:** `pip install bargcc` from the public PyPI index will work **only after you publish** this project to PyPI; this release is a local pip-installable wheel and source package. The project name is not claimed to be available on PyPI.

## Quickstart

```python
import numpy as np
from bargcc import fuse\_blocks, certified\_strength, BARGCCKMeans

rng=np.random.default\_rng(0)
views=\[rng.normal(size=(100,144)),rng.normal(size=(100,128)),rng.normal(size=(100,16))]
mask=np.ones((100,3),dtype=bool)
mask\[::5,1]=False
scores=rng.uniform(size=(100,3))
kappa=certified\_strength(0.1,3)  # approximately 0.75204
z,weights,certificate=fuse\_blocks(views,mask,scores,kappa=kappa,rho=0.1)
print(z.shape,certificate.certified,weights\[mask].min())
model=BARGCCKMeans(n\_clusters=4,kappa=kappa,rho=0.1,random\_state=0)
model.fit((views,mask,scores))
print(model.labels\_\[:5])
```

`bargcc certify --rho 0.1 --views 3` prints the floor-constrained strength limit.

### NPZ CLI

Save `view\_0`, `view\_1`, ... matrices, `mask` (N by M binary), optional `scores` (N by M in \[0,1]) into `inputs.npz` and run:

```powershell
bargcc fuse inputs.npz output.npz --rho 0.1 --kappa 0.75 --dimension-balance
```

The output contains `fused`, `weights` and `mask`. **Never pass a real dataset without checking access rights and provenance.**

## Reproducibility and scientific scope

The certificate assumes a fixed view mask and frozen embeddings. The clustering certificate additionally assumes fixed centroids. If scores are estimated, you need an independently valid score-error bound; quality scores alone are not evidence of semantic clustering utility. The neural module is a reusable reference building block: it omits experiment-specific training loss recipes, quality-proxy fitting, token encoders and checkpoint weights. No FUNSD or other dataset is bundled. Normalization and dimensions must be controlled and fitted on training data only. The `conservative\_adopt` function accepts supplied lower confidence bounds but **does not establish their statistical coverage**.

No end-to-end benchmarks are claimed for this release. Before journal-level replication, conduct independent benchmarks and matched official-code comparisons.

## Release guide

See `PUBLISH\_PYPI.md` for instructions to publish publicly and enable `pip install bargcc` by name.

## License

MIT license applies to the *new package code only*. It is not a relicensing of any attached third-party model, original experiment, or dataset.

## Development repository staging

This is a reorganized local copy of the archived 0.1.0 implementation, not a new public release. The exact cost-budgeted refit verifier is a separate companion pending rights approval; it is not part of the MIT-licensed package. See [scope](docs/scope.md), [API](docs/api.md), [contribution guide](CONTRIBUTING.md), and [release checklist](docs/release_checklist.md).

Run `python -m pip install -e ".\[dev]"` and `python -m pytest -q`. The optional neural test requires `.\[torch]`. The JOSS draft and private rights-pending companion are maintained separately until authorized.

## JOSS paper draft and reproducible audit

The `paper/` directory contains a draft for author review, not a cleared submission. Read `paper/BEFORE\_SUBMISSION.md`. Reproduce the derived-view digits demonstration with `python examples/digits\_stability\_audit.py`; see `evidence/README.md` and the recorded JSON output. The exact cost-budgeted companion remains outside the core repository. See the paper for limitations and AI disclosure.

