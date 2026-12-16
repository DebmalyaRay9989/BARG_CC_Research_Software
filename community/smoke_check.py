# SPDX-FileCopyrightText: 2026 Debmalya Ray
# SPDX-License-Identifier: MIT

"""Small analytic smoke checks for the pinned public package. No data downloads."""
import platform
from importlib.metadata import distribution, version
from pathlib import Path
import numpy as np
import bargcc
from bargcc.hybrid import hybrid_centroid_assignment_certificate as certify


def main():
    expected_version = '0.1.6.post1'
    actual_version = version('bargcc')
    print('Python:', platform.python_version(), 'OS:', platform.platform())
    print('BARG-CC:', actual_version, 'NumPy:', np.__version__)
    print('Imported from:', bargcc.__file__)
    if actual_version != expected_version:
        raise RuntimeError(f'Expected {expected_version}, got {actual_version}')
    root = Path(distribution('bargcc').locate_file('')).resolve()
    if not Path(bargcc.__file__).resolve().is_relative_to(root):
        raise RuntimeError('Import is outside installed distribution root; use clean environment')
    cases = [
        ('robust', 0.0, 0.25, True, 0),
        ('strict equality', 0.0, 0.5, False, 0),
        ('tie', 0.5, 0.0, False, None),
        ('adjacent binary64', 2.0**-54, float(np.nextafter(0.5, 0.0)), False, 0),
    ]
    count = 0
    for name, point, radius, expected, label in cases:
        for use_filter in (True, False):
            flags, labels = certify([[point]], [[0.0], [1.0]], radius, use_filter=use_filter)
            flag, index = bool(flags[0]), int(labels[0])
            print(name, 'filter=', use_filter, 'certified=', flag, 'index=', index)
            if flag != expected or (label is not None and label != index):
                raise AssertionError(f'{name}: unexpected result')
            count += 1
    print(f'PASS: {count} smoke checks; not full regression or independent adoption evidence.')


if __name__ == '__main__':
    main()
