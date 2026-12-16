# SPDX-FileCopyrightText: 2026 Debmalya Ray
# SPDX-License-Identifier: MIT

"""Additional behavioral tests for the BARG-CC v0.1.6 release candidate."""
import numpy as np
import pytest
from statistics import NormalDist
from bargcc.selection import conservative_adopt, bonferroni_normal_bounds
from bargcc.core import (validate_multiview, certified_strength,
                         certified_weights, fuse_blocks)


@pytest.mark.parametrize('bounds,uniform,kwargs', [
    ({}, .2, {}),
    ({'ref': .2}, .2, {'utility_margin': -1}),
    ({'ref': .2}, .2, {'quality_margin': np.inf}),
    ({'ref': .2}, .2, {'candidate': 'masking'}),
    ({'': .2}, .2, {}),
])
def test_selection_rejects_invalid_configuration(bounds, uniform, kwargs):
    with pytest.raises(ValueError):
        conservative_adopt(bounds, uniform, **kwargs)


@pytest.mark.parametrize('bad', [None, np.nan, np.inf, 'bad'])
def test_selection_fails_closed(bad):
    result = conservative_adopt({'ref': bad}, .2)
    assert not result.adopted and result.selected == 'masking'


@pytest.mark.parametrize('bounds,uniform,expected', [
    ({'a': .3, 'b': .2}, .3, True),
    ({'a': .3, 'b': .1}, .3, False),
    ({'a': .3, 'b': .2}, .1, False),
])
def test_selection_strict_margins(bounds, uniform, expected):
    result = conservative_adopt(bounds, uniform, utility_margin=.1, quality_margin=.1)
    assert result.adopted is expected
    assert result.selected == ('gated' if expected else 'masking')


def test_simultaneous_bounds_reference():
    a = np.array([.1, .2, .3, .4])
    b = np.full(4, .25)
    result = bonferroni_normal_bounds({'a': a, 'b': b}, alpha=.05)
    expected = a.mean() - NormalDist().inv_cdf(.975) * a.std(ddof=1) / 2
    assert result['a'] == pytest.approx(expected)
    assert result['b'] == pytest.approx(.25)


@pytest.mark.parametrize('contrasts,alpha', [({}, .05), ({'a': [1,2,3]}, 0),
    ({'a': [1,2]}, .05), ({'a': [1,2,np.nan]}, .05), ({'a': [[1,2,3]]}, .05)])
def test_simultaneous_bounds_invalid(contrasts, alpha):
    with pytest.raises(ValueError):
        bonferroni_normal_bounds(contrasts, alpha)


@pytest.mark.parametrize('dims,kwargs', [([], {}), ([2, 1], {'embedding_dim': 0}),
    ([2, 1], {'kappa': -1}), ([2, 1], {'residual_gamma': -1}),
    ([2, 1], {'kappa': 2, 'rho': .4})])
def test_neural_invalid_configuration(dims, kwargs):
    pytest.importorskip('torch')
    from bargcc.neural import NeuralBARGCC
    with pytest.raises(ValueError):
        NeuralBARGCC(dims, **kwargs)


@pytest.mark.parametrize('case', ['count', 'shape', 'nonbinary', 'missing', 'quality', 'width'])
def test_neural_invalid_inputs(case):
    torch = pytest.importorskip('torch')
    from bargcc.neural import NeuralBARGCC
    net = NeuralBARGCC([2, 3], embedding_dim=4, hidden_dim=5)
    views = [torch.zeros(2, 2), torch.zeros(2, 3)]
    mask = torch.ones(2, 2)
    quality = torch.full((2, 2), .5)
    if case == 'count': views = views[:1]
    if case == 'shape': quality = quality[:, :1]
    if case == 'nonbinary': mask[0, 0] = .5
    if case == 'missing': mask[0] = 0
    if case == 'quality': quality[0, 0] = float('nan')
    if case == 'width': views[1] = torch.zeros(2, 4)
    with pytest.raises(ValueError):
        net(views, mask, quality)


def test_neural_without_cluster_head():
    torch = pytest.importorskip('torch')
    from bargcc.neural import NeuralBARGCC
    net = NeuralBARGCC([2, 3], embedding_dim=4, hidden_dim=5)
    views = [torch.zeros(2, 2), torch.ones(2, 3)]
    result = net(views, torch.tensor([[1,0],[1,1]]), torch.full((2,2), .5))
    assert result.shape == (2,4) and torch.isfinite(result).all()


@pytest.mark.parametrize('views,mask', [([], [[1]]), ([np.ones((2,2)),np.ones((3,1))], [[1,1],[1,1]]),
    ([np.ones((2,2))], [[.5],[1]]), ([np.ones((2,2))], [[0],[1]])])
def test_multiview_invalid_inputs(views, mask):
    with pytest.raises(ValueError):
        validate_multiview(views, mask)


@pytest.mark.parametrize('rho,count', [(.1,0), (.6,2), (.1,True)])
def test_invalid_participation_floor(rho,count):
    with pytest.raises(ValueError):
        certified_strength(rho,count)


@pytest.mark.parametrize('scores,kappa,rho', [([[.5]],0,None), ([[1.1,.5]],0,None),
    ([[.5,.5]],-1,None), ([[.5,.5]],3,.4)])
def test_invalid_reliability_scores(scores,kappa,rho):
    with pytest.raises(ValueError):
        certified_weights(scores, [[1,1]], kappa=kappa, rho=rho)


def test_row_normalization_keeps_zero_rows():
    views = [np.array([[0.,0.],[3.,4.]])]
    result, alpha, _ = fuse_blocks(views, [[1],[1]], row_normalize=True)
    np.testing.assert_allclose(result, [[0,0],[.6,.8]])
    np.testing.assert_allclose(alpha, [[1],[1]])
