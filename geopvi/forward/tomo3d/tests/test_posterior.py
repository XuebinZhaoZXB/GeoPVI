import io
import unittest
import numpy as np
from geopvi.forward.tomo3d.posterior import Posterior
from geopvi.forward.tomo3d._internal.process_backend import _read, _write


class PosteriorInputs(unittest.TestCase):
    def setUp(self):
        self.config = dict(nx=7, ny=8, nz=6, spacing=.5)
        self.src = np.array([[1.13, 1.27, .69], [2.17, .81, 1.37]])
        self.rec = np.array([[.13, 2.21, .17], [2.87, 3.11, .31]])
        self.data = np.array([[.5, np.nan], [.3, .7]])

    def post(self, **kwargs):
        return Posterior(self.data, self.config, self.src, self.rec, velocity=5., **kwargs)

    def test_single_phase_and_initial_vector(self):
        with self.post(sigma=np.full((2, 2), .1)) as p:
            self.assertEqual(p.ndim, 7*8*6)
            np.testing.assert_array_equal(p.initial_model, np.full(p.ndim, 5.))
            np.testing.assert_equal(p._dense(p.data.observed), self.data)
            p.initial_model[:] = 1.
            self.assertEqual(p.initial_model[0], 5.)
            self.assertEqual(p.executor.mode, 'serial')

    def test_masks_and_relocation_packing(self):
        self.config['time_mode'] = 'arrival_offset'
        mask = np.zeros((7, 8, 6), bool); mask[1, 2, 3] = True
        with self.post(velocity_free=mask, source_free=[True, False],
                       origin_offsets=[.02, -.01], origin_time_free=[True, False]) as p:
            self.assertEqual(p.ndim, 5)
            np.testing.assert_allclose(p.initial_model, [5., *self.src[0], .02])
            v, s, t = p.parameters.unpack(p.initial_model+np.array([.1, .01, 0, 0, .005]))
            self.assertEqual(v['P'][1, 2, 3], 5.1)
            self.assertEqual(v['P'][0, 0, 0], 5.)
            np.testing.assert_array_equal(s[1], self.src[1])
            self.assertEqual(t[1], -.01)

    def test_two_phases_and_explicit_masks(self):
        self.config['phases'] = ('P', 'S')
        data = np.stack((self.data, self.data*1.7), axis=-1)
        with Posterior(data, self.config, self.src, self.rec,
                       velocity={'P': 5., 'S': 3.}, sigma=[.1, .2]) as p:
            self.assertEqual(p.ndim, 2*7*8*6)
            np.testing.assert_equal(p._dense(p.data.observed), data)

    def test_parallel_defaults_and_closed_single_calls(self):
        p = self.post(num_processes=2)
        self.assertEqual(p.executor.mode, 'auto')
        self.assertIsNone(p.executor._pool)
        p.close()
        with self.assertRaises(RuntimeError):
            p.predict(p.initial_model)

    def test_gradient_selection_and_skipped_blocks(self):
        from types import SimpleNamespace
        self.config['time_mode'] = 'arrival_offset'
        for vf, sf, tf, expected in ((True, False, False, 'velocity'),
                                     (False, True, False, 'source'),
                                     (True, True, False, 'both'),
                                     (False, False, True, 'none')):
            with self.post(velocity_free=vf, source_free=sf, origin_time_free=tf) as p:
                self.assertEqual(p.gradient_modes, {'P': expected})
                self.assertEqual(p.executor.gradient, p.gradient_modes)
                result = SimpleNamespace(
                    grad_velocity={'P': np.ones((7, 8, 6)) if vf else None},
                    grad_sources=np.ones((2, 3)) if sf else None,
                    grad_origin_times=np.ones(2))
                np.testing.assert_array_equal(p.parameters.gradient(result), np.ones(p.ndim))
                if vf:
                    result.grad_velocity['P'] = None
                    with self.assertRaises(RuntimeError):
                        p.parameters.gradient(result)

    def test_phase_specific_gradient_selection(self):
        self.config['phases'] = ('P', 'S')
        data = np.full((2, 2, 2), np.nan)
        data[0, 0, 0] = .5  # only event 0 has P picks
        data[1, 0, 1] = .8  # only fixed event 1 has S picks
        with Posterior(data, self.config, self.src, self.rec,
                       velocity={'P': 5., 'S': 3.},
                       velocity_free=False, source_free=[True, False]) as p:
            self.assertEqual(p.gradient_modes, {'P': 'source', 'S': 'none'})

    def test_bad_geometry_shape_and_config(self):
        for key, value in (('nx', 3), ('ny', 8.2), ('spcing', .1)):
            c = dict(self.config, **{key: value})
            with self.assertRaises(ValueError):
                Posterior(self.data, c, self.src, self.rec, velocity=5.)
        with self.assertRaises(ValueError):
            Posterior(self.data, self.config, self.src, self.rec, velocity=np.ones((6, 7, 8)))
        with self.assertRaises(ValueError):
            Posterior(self.data, self.config, self.src+10, self.rec, velocity=5.)


class PipeProtocol(unittest.TestCase):
    def test_arrays_keep_axes_and_precision(self):
        for a in (np.arange(120.).reshape(4, 5, 6)[:, ::2, :],
                  np.array([2**60, -3], dtype=np.int64), np.zeros((0, 3))):
            stream = io.BytesIO()
            _write(stream, ('test', a, None, True, -9, .1))
            stream.seek(0)
            response = _read(stream)
            np.testing.assert_array_equal(response[1], a)
            self.assertEqual(response[0], 'test')
            self.assertEqual(response[2:], (None, True, -9, .1))

    def test_incomplete_pipe_is_an_error(self):
        with self.assertRaises(EOFError):
            _read(io.BytesIO(b'f\x00'))


if __name__ == '__main__':
    unittest.main()
