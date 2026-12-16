# SPDX-FileCopyrightText: 2026 Debmalya Ray
# SPDX-License-Identifier: MIT

import json
import platform
import sys
from pathlib import Path

import numpy as np
from bargcc import CentroidAuditor, storage_error_bounds

x = np.array([[0.25], [1.0 + 2.0**-25]])
z = x.astype(np.float32)

auditor = CentroidAuditor([[0.0], [2.0]])
flags, labels = auditor.certify(z, storage_error_bounds(x, z))

flags = [bool(v) for v in flags]
labels = [int(v) for v in labels]

passed = flags == [True, False] and labels == [0, 0]

report = {
    "python": sys.version.split()[0],
    "platform": platform.system(),
    "numpy": np.__version__,
    "flags": flags,
    "labels": labels,
    "status": "PASS" if passed else "FAIL",
    "scope": "Numerical smoke test only",
    "independent_adoption_verified": False
}

Path("evaluation_result.json").write_text(
    json.dumps(report, indent=2), encoding="utf-8"
)

print(json.dumps(report, indent=2))

if not passed:
    raise RuntimeError("Numerical verification failed")
