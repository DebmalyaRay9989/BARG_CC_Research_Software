# SPDX-FileCopyrightText: 2026 Debmalya Ray
# SPDX-License-Identifier: MIT
"""Behavioral regression tests for the v0.1.6.post1 coverage gaps."""
import builtins
import importlib.util
import json
import runpy
import sys

import numpy as np
import pytest
from sklearn.exceptions import NotFittedError
from bargcc import BARGCCKMeans, BARGCCTransformer, masked_softmax
from bargcc.audit import audit_partition
from bargcc.core import centroid_assignment_certificate
from bargcc.hybrid import hybrid_centroid_assignment_certificate


def audit_data():
    views = [np.array([[-3.], [-2.], [2.], [3.], [-2.5], [2.5]])]
    mask = np.ones((6, 1), dtype=bool)
    return views, mask, np.full(mask.shape, .5)


@pytest.mark.parametrize('key,value,message', [
    ('scores', np.ones((6, 2)), 'scores must match'),
    ('scores', np.full((6, 1), np.nan), 'scores must match'),
    ('scores', np.full((6, 1), 1.1), 'scores must match'),
    ('n_clusters', 1, 'n_clusters'),
    ('n_clusters', True, 'n_clusters'),
    ('n_clusters', 5, 'n_clusters'),
    ('draws', 0, 'draws'),
    ('draws', True, 'draws'),
    ('radii', (), 'radii'),
    ('radii', (.2, .2), 'radii'),
    ('radii', (np.nan,), 'radii'),
    ('radii', (1.1,), 'radii'),
    ('labels', [0, 1], 'labels must contain'),
])
def test_audit_rejects_invalid_options(key, value, message):
    views, mask, scores = audit_data()
    kwargs = dict(n_clusters=2, draws=1, radii=(0.,))
    if key == 'scores':
        scores = value
    else:
        kwargs[key] = value
    with pytest.raises(ValueError, match=message):
        audit_partition(views, mask, scores, [0, 1, 2, 3], [4, 5], **kwargs)


def test_audit_without_labels():
    report = audit_partition(*audit_data(), [0, 1, 2, 3], [4, 5],
                             n_clusters=2, radii=(0., .1), draws=2)
    assert report['heldout_rows'] == 2
    assert set(report['metrics']) == {'uniform', 'gated'}
    for metrics in report['metrics'].values():
        assert 'ari' not in metrics and 'nmi' not in metrics
        assert metrics['min_active_weight'] == 1.
    for row in report['audits']:
        assert row['certified_rows'] == 2
        assert row['sampled_checks'] == 4
        assert row['max_observed_drift'] == 0.
        assert row['observed_bound_violations'] == row['certified_label_changes'] == 0


def test_audit_rejects_overflowing_heldout_norm():
    views, mask, scores = audit_data()
    views[0][4:, 0] = [-1e200, 1e200]
    with np.errstate(over='ignore'):
        with pytest.raises(ValueError, match='nonfinite view norms'):
            audit_partition(views, mask, scores, [0, 1, 2, 3], [4, 5],
                            n_clusters=2, radii=(0.,), draws=1)


def test_cli_module_entry(monkeypatch, capsys):
    monkeypatch.setattr(sys, 'argv', ['bargcc', 'certify', '--rho', '.25', '--views', '2'])
    # Avoid runpy's already-imported-module warning without altering source.
    monkeypatch.delitem(sys.modules, 'bargcc.cli', raising=False)
    runpy.run_module('bargcc.cli', run_name='__main__')
    result = json.loads(capsys.readouterr().out)
    assert result['rho'] == .25 and result['max_available'] == 2
    assert result['kappa_limit'] == pytest.approx(.5 * np.log(3))


def test_masked_softmax_reference():
    weights = masked_softmax([[0., 1., .5], [1., .5, 0.]],
                             [[1, 1, 0], [0, 1, 0]], kappa=.5)
    p = 1 / (1 + np.exp(1.))
    np.testing.assert_allclose(weights, [[p, 1-p, 0.], [0., 1., 0.]])


@pytest.mark.parametrize('x,c,e,message', [
    ([0.], [[0.], [4.]], 0., 'expected finite'),
    ([[0.]], [[0.]], 0., 'expected finite'),
    ([[np.nan]], [[0.], [4.]], 0., 'expected finite'),
    ([[0.]], [[0.], [4.]], -1., 'error_bounds'),
    ([[0.]], [[0.], [4.]], [0., 1.], 'error_bounds'),
    ([[0.]], [[0.], [4.]], np.inf, 'error_bounds'),
])
def test_float_certificate_invalid_inputs(x, c, e, message):
    with pytest.raises(ValueError, match=message):
        centroid_assignment_certificate(x, c, e)


@pytest.mark.parametrize('X', [None, (), ([],), ([], [], [], [])])
def test_transformer_rejects_invalid_tuple(X):
    with pytest.raises(ValueError, match='X must be'):
        BARGCCTransformer().transform(X)


def test_estimator_fit_predict_and_transform():
    X = audit_data()
    model = BARGCCKMeans(n_clusters=2, random_state=19, n_init=2)
    with pytest.raises(NotFittedError):
        model.transform(X)
    labels = model.fit_predict(X)
    z = model.transform(X)
    np.testing.assert_allclose(z, X[0][0])
    np.testing.assert_array_equal(labels, model.labels_)
    np.testing.assert_array_equal(labels, model.predict(X))
    assert labels[0] == labels[1] == labels[4]
    assert labels[2] == labels[3] == labels[5]
    assert labels[0] != labels[2]


@pytest.mark.parametrize('value', [1, 'yes', None])
def test_hybrid_filter_switch_validation(value):
    with pytest.raises(ValueError, match='use_filter must be boolean'):
        hybrid_centroid_assignment_certificate([[1.]], [[0.], [4.]], 0., use_filter=value)


def test_hybrid_default_return_contract():
    result = hybrid_centroid_assignment_certificate([[1.], [2.], [3.]], [[0.], [4.]], 0.)
    assert len(result) == 2
    np.testing.assert_array_equal(result[0], [True, False, True])
    np.testing.assert_array_equal(result[1], [0, 0, 1])


def test_neural_missing_dependency_message(monkeypatch):
    # Simulate the optional dependency being absent, without uninstalling it
    # or mutating the canonical imported neural module.
    spec = importlib.util.find_spec('bargcc.neural')
    fresh = importlib.util.spec_from_file_location('bargcc._neural_no_torch_test', spec.origin)
    module = importlib.util.module_from_spec(fresh)
    original = builtins.__import__

    def without_torch(name, *args, **kwargs):
        if name == 'torch' or name.startswith('torch.'):
            raise ModuleNotFoundError('simulated missing optional dependency', name='torch')
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', without_torch)
    with pytest.raises(ImportError, match=r"bargcc\[torch\]") as exc:
        fresh.loader.exec_module(module)
    assert isinstance(exc.value.__cause__, ModuleNotFoundError)
