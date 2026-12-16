# SPDX-FileCopyrightText: 2026 Debmalya Ray
# SPDX-License-Identifier: MIT

import json
import numpy as np
from bargcc.cli import main
from bargcc import fuse_blocks

def test_cli_certify(capsys):
    main(['certify', '--rho', '0.1', '--views', '3'])
    result = json.loads(capsys.readouterr().out)
    assert 0.75 < result['kappa_limit'] < 0.76

def test_cli_fusion(tmp_path, capsys):
    a=np.array([[1.,2.],[3.,4.]])
    b=np.array([[5.],[6.]])
    mask=np.array([[1,0],[1,1]])
    scores=np.array([[0.1,0.9],[0.3,0.8]])
    source=tmp_path/'source.npz'; target=tmp_path/'result.npz'
    np.savez(source, view_0=a,view_1=b,mask=mask,scores=scores)
    main(['fuse',str(source),str(target),'--rho','0.1','--kappa','0.75'])
    expected, weights, _=fuse_blocks([a,b],mask,scores,kappa=.75,rho=.1)
    with np.load(target,allow_pickle=False) as result:
        np.testing.assert_allclose(result['fused'],expected)
        np.testing.assert_allclose(result['weights'],weights)
        assert result['weights'][0,1]==0
        np.testing.assert_array_equal(result['mask'],mask)
    assert json.loads(capsys.readouterr().out)['certified']
