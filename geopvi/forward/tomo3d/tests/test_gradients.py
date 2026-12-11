"""Check dispatch and absent-gradient semantics without starting Julia."""
import unittest
from unittest.mock import patch
import numpy as np
from geopvi.forward.tomo3d.forward import CartesianSolver


class RecordingBackend:
    def __init__(self):
        self.calls = []

    def predict(self, *args):
        self.calls.append('predict')
        return np.array([.25]), None

    def loss_gradient(self, *args):
        mode = args[-1]
        self.calls.append(mode)
        return (.5, np.ones((4, 4, 4)) if mode in ('velocity', 'both') else None,
                np.ones((1, 3)) if mode in ('source', 'both') else None,
                np.array([.25]), None)


class GradientDispatch(unittest.TestCase):
    def test_each_requested_mode_reaches_bridge(self):
        solver = CartesianSolver(1.)
        args = (np.full((4, 4, 4), 5.), [[1.1, 1.2, 1.3]], [[[2., 2., 2.]]], [[.15]], .1)
        bridge = RecordingBackend()
        with patch('geopvi.forward.tomo3d.forward.backend', return_value=bridge):
            for mode in ('velocity', 'source', 'both', 'none'):
                result = solver.loss_and_grad(*args, gradient=mode)
                self.assertAlmostEqual(result.loss, .5)
                self.assertEqual(result.grad_velocity is None, mode not in ('velocity', 'both'))
                self.assertEqual(result.grad_sources is None, mode not in ('source', 'both'))
            for mode in ('bad', None, {}, ['source']):
                with self.assertRaises(ValueError):
                    solver.loss_and_grad(*args, gradient=mode)
        self.assertEqual(bridge.calls, ['velocity', 'source', 'both', 'predict'])


if __name__ == '__main__':
    unittest.main()
