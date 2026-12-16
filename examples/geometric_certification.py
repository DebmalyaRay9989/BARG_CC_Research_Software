# SPDX-FileCopyrightText: 2026 Debmalya Ray
# SPDX-License-Identifier: MIT

# Exact geometric certification

import numpy as np

from bargcc.voronoi_cached import PreparedVoronoiCertificate

centroids = np.array([
    [0.0, 0.0],
    [2.0, 0.0]
])

embeddings = np.array([
    [0.0, 0.0],
    [0.5, 0.0],
    [1.0, 0.0]
])

radii = np.array([0.2, 0.2, 0.0])

prepared = PreparedVoronoiCertificate(centroids)

certified, labels = prepared.certify(embeddings, radii)

assert certified.tolist() == [True, True, False]

print("Certified:", certified)
print("Nearest centroid indices:", labels)
print("Geometric certification example passed.")
