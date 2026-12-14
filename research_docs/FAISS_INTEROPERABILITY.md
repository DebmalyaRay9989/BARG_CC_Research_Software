# FAISS interoperability

The enhanced API accepts finite Euclidean centroid arrays. The author-run comparison used FAISS CPU 1.16.1 on Windows in a separate Python 3.11 environment and `IndexFlatL2` on float32 stored points and centers. FAISS is optional and not a mandatory BARG-CC dependency. No dedicated `from_faiss` adapter is implemented in the validated snapshot.

```python
import numpy as np
import faiss
from bargcc import CentroidAuditor

centers = np.ascontiguousarray([[0., 0.], [4., 0.]], dtype=np.float32)
points = np.ascontiguousarray([[.5, 0.], [2., 0.]], dtype=np.float32)
index = faiss.IndexFlatL2(centers.shape[1])
index.add(centers)
_, runtime_labels = index.search(points, 1)
flags, geometric_labels = CentroidAuditor(centers).certify(points, 0.)
print(runtime_labels[:, 0], geometric_labels, flags)
```

This example uses the same stored centers and queries for both systems. Compare runtime labels with exact geometric labels and report ties separately. FAISS exhaustive L2 search still uses finite-precision arithmetic; agreement is not guaranteed near boundaries. A zero-radius certificate addresses nominal uniqueness, not storage conversion error. To cover original values, provide outward bounds for actual point/center conversion or use the joint quantization audit. Do not claim certification for approximate indexes, inner-product search, or changing centers from this example.

The reported 20 Newsgroups comparison used 1,000 observations, 100 centers, 384 dimensions and no nominal ties. All labels agreed on this dataset; see [benchmark scope](BENCHMARKS.md). This is a single author-run interoperability experiment, not a general FAISS accuracy or throughput benchmark.
