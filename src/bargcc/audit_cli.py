# SPDX-FileCopyrightText: 2026 Debmalya Ray
# SPDX-License-Identifier: MIT

"""NPZ-only numerical audit command. No pickle or model deserialization."""
import json
from pathlib import Path
import numpy as np
from .unified_assurance import certify_center_uncertainty


def run_audit(input_path, output_path, *, exact=False):
    source, dest = Path(input_path), Path(output_path)
    if dest.suffix.lower() != '.npz':
        raise ValueError('output must have .npz extension')
    if source.resolve() == dest.resolve() or (dest.exists() and source.samefile(dest)):
        raise ValueError('output must differ from input')
    with np.load(source, allow_pickle=False) as obj:
        required = {'embeddings','centroids','error_bounds'}
        if not required.issubset(obj.files):
            raise ValueError('input NPZ requires embeddings, centroids, error_bounds')
        bounds = obj['center_error_bounds'] if 'center_error_bounds' in obj.files else 0.
        flags, labels = certify_center_uncertainty(obj['embeddings'],obj['centroids'],
                                                  obj['error_bounds'],bounds,use_filter=not exact)
    # Exclusive creation prevents accidental overwrites, including symlinks.
    with dest.open('xb') as stream:
        np.savez_compressed(stream, certified=flags, labels=labels)
    print(json.dumps({'output':str(dest),'rows':len(flags),'certified':int(flags.sum()),
                      'uncertified':int((~flags).sum()),'scope':'conditional Euclidean certificate'},indent=2))
