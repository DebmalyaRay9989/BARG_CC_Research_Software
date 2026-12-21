<!-- SPDX-License-Identifier: MIT -->
# Scientific Python ecosystem integration

BARG-CC 0.1.9 complements scientific Python workflows by auditing conditional stability of clustering assignments. It is not a replacement for general-purpose clustering or numerical libraries.

## Supported interfaces

| Component | Role | Evidence |
|---|---|---|
| NumPy >=1.24 | Array inputs and numerical representations | [Package metadata](pyproject.toml), [geometric example](examples/geometric_certification.py) |
| scikit-learn >=1.2 | Scientific clustering and preprocessing workflows | [Package metadata](pyproject.toml), [Digits benchmark](notebooks/BARG_CC_Digits_Benchmark.ipynb) |
| PyTorch >=2.1 | Optional neural functionality | Optional torch extra in package metadata |
| Jupyter / Colab | Interactive tutorials and reproducibility | [Tutorial](notebooks/BARG_CC_Interactive_Tutorial.ipynb), [external evaluation](community_adoption_v2/Independent_Evaluation.ipynb) |
| SciPy | Potential upstream scientific workflow interoperability | Not declared as a direct dependency; no standalone compatibility claim |

Python >=3.10 is declared in package metadata. This is not a guarantee of compatibility with every future dependency release.

## Reproduce the existing geometric example

In an isolated Python environment:

```sh
python -m pip install bargcc==0.1.9
python -m pip check
```

```python
import numpy as np
from bargcc.voronoi_cached import PreparedVoronoiCertificate

centroids = np.array([[0., 0.], [2., 0.]])
embeddings = np.array([[0., 0.], [.5, 0.], [1., 0.]])
radii = np.array([.2, .2, 0.])
prepared = PreparedVoronoiCertificate(centroids)
certified, labels = prepared.certify(embeddings, radii)
assert certified.tolist() == [True, True, False]
```

Expected output follows the existing repository example. The example was inspected but not executed in this documentation review. The midpoint is a strict tie and is not certified.

For optional neural workflows install `python -m pip install "bargcc[torch]==0.1.9"`. For notebook use, select the environment containing the installed package and record its versions.

## Integration contract

Fit or obtain reference centroids in an upstream workflow, retain the exact feature representation, and supply valid displacement bounds in the same coordinate system. Certification does not imply semantic correctness or stability after arbitrary centroid refitting. Do not silently change dtype, normalization or feature ordering between the reference and audited representations.

## External evaluation

Record Python and dependency versions, platform, package version, seeds, inputs, expected and observed outcomes. Report errors and inconclusive results as well as successes through the [external evaluation protocol](community_adoption_v2/EXTERNAL_EVALUATION_PROTOCOL.md). Use permitted datasets only. Proposed future integrations require executable tests before compatibility claims.

No endorsement or affiliation with upstream projects or NumFOCUS is implied.
