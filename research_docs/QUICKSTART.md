# Enhanced-source quick start

Use the commit-pinned installation in the [README](../README.md). The following APIs refer to that source, not the earlier PyPI distribution. Run these examples inside Python, or save to a `.py` file and invoke `python filename.py` in PowerShell.

## Fixed centers, radius and storage

```python
import numpy as np
from bargcc import CentroidAuditor, quantize_storage

x = np.array([[0.5], [2.0]])
c = np.array([[0.0], [4.0]])
a = CentroidAuditor(c)
flags, labels = a.certify(x, error_bounds=0.1)
assert flags.tolist() == [True, False]
assert labels.tolist() == [0, 0]
r = a.radius(x)
print(r.radius_squared, r.max_radius, r.unique)
stored, bound = quantize_storage(x, 'float16')
flags, labels = a.certify(stored, bound)
```

`radius_squared` contains exact rational squared boundary suprema; `max_radius` is the greatest strictly admissible finite binary64 radius for a unique assignment. A nominal tie has `unique=False`, squared supremum zero and `max_radius=NaN`. Use `storage_error_bounds(original, reconstructed)` for actual reconstructed INT8 or other finite arrays; the supplied `quantize_storage` API accepts only float16/float32.

## Moving centers

```python
flags, labels = a.certify(x, error_bounds=0.1, center_error_bounds=0.05)
assert flags.tolist() == [True, False]
report = a.audit_quantization(x, dtype='float16', embedding_dtype='float16')
print(report.certified, report.label_changed)
assert not np.any(report.certified & report.label_changed)
```

The moving-center test is sufficient, not necessary. The quantization audit is centered at the stored point/center values and covers the original values via computed bounds. Bounds are per point or scalar and per center or scalar, respectively.

## Fitted scikit-learn model

```python
from sklearn.cluster import KMeans
train = np.array([[0.], [.2], [3.8], [4.]])
fitted = KMeans(n_clusters=2, n_init=10, random_state=7).fit(train)
auditor = CentroidAuditor.from_sklearn(fitted)
print(auditor.certify(x, 0.1))
```

Supported types are fitted `KMeans` and `MiniBatchKMeans`. This snapshots centers rather than wrapping `predict`; use the same feature coordinates and re-snapshot after refitting.

## CLI audit

```python
np.savez_compressed('audit_input.npz', embeddings=x, centroids=c,
                    error_bounds=np.array([.1, .1]), center_error_bounds=.05)
```

```bash
python -m bargcc.cli audit audit_input.npz audit_output.npz
```

The output NPZ (must be a new file) contains `certified` and `labels`. `--exact` bypasses the fixed-center floating filter. No pickle or model deserialization is used. See [guarantees](NUMERICAL_GUARANTEES.md) for scope.
