# SPDX-FileCopyrightText: 2026 Debmalya Ray
# SPDX-License-Identifier: MIT

import numpy as np
import pytest
from bargcc.audit import audit_partition
from bargcc.core import certified_weights


def data():
    rng = np.random.default_rng(19)
    views = [rng.normal(size=(36, 4)), rng.normal(size=(36, 2))]
    mask = rng.random((36, 2)) > .2
    mask[~mask.any(axis=1), 0] = True
    return views, mask, rng.uniform(size=mask.shape)


def test_audit_reproducible_monotonic():
    args = data()
    kwargs = dict(n_clusters=3, radii=(0,.1,.3), draws=3, labels=np.arange(36)%3, dimension_balance=True)
    a = audit_partition(*args, np.arange(24), np.arange(24,36), **kwargs)
    b = audit_partition(*args, np.arange(24), np.arange(24,36), **kwargs)
    assert a == b
    assert 'ari' in a['metrics']['uniform'] and 'nmi' in a['metrics']['gated']
    counts = [x['certified_rows'] for x in a['audits']]
    assert counts == sorted(counts, reverse=True)
    assert all(x['sampled_checks']==36 and x['observed_bound_violations']==0 and x['certified_label_changes']==0 for x in a['audits'])


@pytest.mark.parametrize('train,test', [([0,1,2],[2,3]), ([0,0,1],[3]), ([-1,1,2],[3]), ([0,1,2],[])])
def test_reject_invalid_splits(train,test):
    with pytest.raises(ValueError):
        audit_partition(*data(),train,test,n_clusters=2)


def test_large_strength_does_not_overstate_floor():
    _, c = certified_weights([[0,1]], [[1,1]], kappa=500.)
    assert c.worst_case_lower_share == 0.0


@pytest.mark.parametrize('shape', [(0,2),(2,0)])
def test_reject_empty_mask(shape):
    with pytest.raises(ValueError):
        certified_weights(np.zeros(shape),np.ones(shape,dtype=bool))
