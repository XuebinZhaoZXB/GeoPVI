"""Public numerical imports and configuration must work without PyTorch/Julia."""
import configparser
import os
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np
from geopvi.forward.tomo3d.posterior import Posterior
from geopvi.forward.tomo3d._internal.inversion import _read_config


INI = """
[grid]
nodes = 7
step = 0.5
[tomo3d]
nx = ${grid:nodes}
ny = 8
nz = 6
spacing = ${grid:step}
origin = 0, 0, 0
phases = P
time_mode = travel_time
refine = false
refinement_factor = 3
refinement_radius = 2
"""


class NumericalInterface(unittest.TestCase):
    def config(self):
        c = configparser.ConfigParser(interpolation=configparser.ExtendedInterpolation())
        c.read_string(INI)
        return c

    def test_config_interpolation_and_typed_values(self):
        c = self.config()
        values = _read_config(c)
        self.assertEqual(values['nx'], 7)
        self.assertEqual(values['spacing'], .5)
        self.assertEqual(values['phases'], ('P',))
        self.assertFalse(values['refine'])
        self.assertEqual(values, _read_config(c['tomo3d']))
        self.assertEqual(c.get('tomo3d', 'nx', raw=True), '${grid:nodes}')
        data = np.array([[.5, np.nan]])
        src = [[1.13, 1.27, .69]]
        rec = [[.13, 2.21, .17], [2.87, 3.11, .31]]
        with Posterior(data, c, src, rec, velocity=5.) as op:
            self.assertEqual(op.ndim, 7*8*6)
            self.assertFalse(op.model.solver.refine)
            self.assertEqual(op.model.solver.refinement_factor, 3)
            self.assertEqual(op.model.solver.refinement_radius, 2)
            np.testing.assert_equal(op._dense(op.data.observed), data)

    def test_invalid_ini_fails_before_backend_initialization(self):
        for key, value in [('nx', '7.2'), ('refine', 'maybe'), ('spcing', '.5')]:
            c = self.config()
            c['tomo3d'][key] = value
            with self.assertRaises(ValueError):
                _read_config(c)
        with self.assertRaisesRegex(ValueError, 'missing'):
            _read_config({'nx': 7})
        with self.assertRaisesRegex(ValueError, 'section'):
            _read_config(configparser.ConfigParser())

    def test_numerical_import_does_not_require_torch_or_start_julia(self):
        # A fresh process simulates missing optional packages, even if this
        # unittest runner already imported torch for posterior tests.
        code = '''
import importlib.abc
import sys
class BlockOptional(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('torch', 'juliacall', 'juliapkg'):
            raise ImportError('Optional package was imported: ' + fullname)
sys.meta_path.insert(0, BlockOptional())
from geopvi.forward.tomo3d.forward import CartesianSolver, BodyWaveForward
solver = CartesianSolver(.5)
op = BodyWaveForward(spacing=.5)
assert not hasattr(op, 'data')
assert not hasattr(op, 'parameters')
assert 'geopvi.forward.tomo3d._internal.inversion' not in sys.modules
assert 'geopvi.forward.tomo3d.posterior' not in sys.modules
'''
        env = os.environ.copy()
        env['PYTHONPATH'] = str(Path(__file__).resolve().parents[4])
        subprocess.run([sys.executable, '-c', code], env=env, check=True,
                       capture_output=True, text=True)



class ArrayForwardInterface(unittest.TestCase):
    def test_observation_free_geometry_and_missing_loss(self):
        from unittest.mock import patch
        from geopvi.forward.tomo3d import BodyWaveForward

        class StraightRayBackend:
            def __init__(self):
                self.calls = []
            def predict(self, velocity, sources, receivers, offsets, *settings):
                self.calls.append((sources.copy(), receivers.copy()))
                times = np.concatenate([
                    np.linalg.norm(receivers[a:b]-s, axis=1)/velocity.mean()
                    for s, a, b in zip(sources, offsets[:-1], offsets[1:])])
                return times, None

        src = np.array([[1.1, 1.2, 1.3], [2.1, .8, 1.7]])
        rec = np.array([[.1, 2.2, .3], [2.8, 2.7, .2]])
        v = {'P': np.full((4,4,4), 5.), 'S': np.full((4,4,4), 3.)}
        op = BodyWaveForward(1.)
        bridge = StraightRayBackend()
        with patch('geopvi.forward.tomo3d.forward.backend', return_value=bridge):
            dense = op.predict(v, src, rec)
            expected = np.linalg.norm(src[:,None]-rec[None,:], axis=-1)[...,None]/[5.,3.]
            np.testing.assert_allclose(dense, expected)
            pairs = np.array([[1,1,1], [0,0,0], [1,0,1]])
            np.testing.assert_allclose(op.predict(v,src,rec,pairs=pairs), dense[tuple(pairs.T)])
            obs = dense + .1
            obs[0,1,1] = np.nan
            sigma = np.full(obs.shape,.2); sigma[0,1,1] = 0.
            offsets = np.array([.03,-.01])
            with np.errstate(all='raise'):
                result = op.loss_and_grad(v,src,rec,obs,sigma,
                    origin_offsets=offsets,time_mode='arrival_offset',gradient='none')
            self.assertEqual(result.times.shape, obs.shape)
            residual = np.broadcast_to(offsets[:,None,None]-.1, obs.shape).copy()
            residual[0,1,1] = np.nan
            np.testing.assert_allclose(result.residuals, residual)
            self.assertAlmostEqual(result.loss, .5*np.nansum((residual/.2)**2))
            np.testing.assert_allclose(result.grad_origin_times,np.nansum(residual/.2**2,axis=(1,2)))
            self.assertIsNone(result.grad_sources)
            self.assertEqual(result.grad_velocity, {'P':None,'S':None})
            np.testing.assert_allclose(op.predict(v,src,rec), dense)
            self.assertFalse(hasattr(op, 'data'))
            before = len(bridge.calls)
            op.predict(v,src,rec,pairs=[[1,1,1]])
            self.assertEqual(len(bridge.calls)-before,1)
            self.assertEqual(len(bridge.calls[-1][0]),1)

    def test_sparse_posterior_preserves_original_order_and_missing_rows(self):
        from geopvi.forward.tomo3d.posterior import Posterior
        src = [[1.13,1.27,.69],[2.17,.81,1.37]]
        rec = [[.13,2.21,.17],[2.87,3.11,.31]]
        pairs = np.array([[1,1,0],[0,1,0],[0,0,0]])
        obs = np.array([.7,np.nan,.4])
        with Posterior(obs,dict(nx=7,ny=8,nz=6,spacing=.5),src,rec,
                       velocity=5.,sigma=.1,pairs=pairs) as post:
            np.testing.assert_array_equal(post.data.pairs,pairs[[0,2]])
            np.testing.assert_equal(post._dense(post.data.observed),obs)
            self.assertFalse(hasattr(post.model, 'data'))


if __name__ == '__main__':
    unittest.main()
