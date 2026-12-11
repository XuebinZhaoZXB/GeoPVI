"""Batch scheduling and gradient assembly, using an analytic stand-in for Julia."""
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from geopvi.forward.tomo3d.forward import BodyWaveForward
from geopvi.forward.tomo3d._internal import parallel


class ExampleData:
    def __init__(self, count):
        # Non-contiguous source IDs, deliberately in observation order.
        self.source_index = (2*np.arange(count)+1)[::-1]
        self.receivers = np.zeros((1, 3))

    def loss_kwargs(self):
        return {'ids': self.source_index}


class AnalyticModel:
    merge = staticmethod(BodyWaveForward.merge)

    def loss_and_grad(self, v, sources, receivers, *, origin_offsets, ids,
                      gradient, _source_selection=None):
        rows = np.arange(len(ids)) if _source_selection is None else np.flatnonzero(
            np.isin(ids, _source_selection))
        selected = ids[rows]
        weights = selected + 1.
        times = np.full(len(ids), np.nan)
        times[rows] = v['P'][0]*weights + sources[selected, 0] + origin_offsets[selected]
        r = times[rows]
        gs = np.zeros_like(sources) if gradient in ('both', 'source') else None
        if gs is not None:
            gs[selected, 0] = r
        gt = np.zeros(len(sources)); gt[selected] = r
        gv = np.array([np.sum(r*weights)]) if gradient in ('both', 'velocity') else None
        return SimpleNamespace(
            propagation_times=times.copy(), predictions=times.copy(),
            residuals=times.copy(), standardized_residuals=times.copy(),
            loss_per_datum=.5*times**2, loss=.5*np.sum(r**2),
            grad_velocity={'P': gv}, grad_sources=gs, grad_origin_times=gt,
            observation_indices=rows, fields=None)


class RecordingPool:
    def map(self, fn, tasks, chunksize=None):
        self.tasks = tasks
        self.chunksize = chunksize
        return [fn(task) for task in tasks]


def models(batch, data):
    n = int(data.source_index.max())+1
    return [({'P': np.array([1.+i*.1])}, np.zeros((n, 3)), np.full(n, .01*i))
            for i in range(batch)]


class AutomaticParallel(unittest.TestCase):
    def compare(self, actual, expected):
        for a, b in zip(actual, expected):
            for name in ('predictions', 'propagation_times', 'loss', 'residuals',
                         'standardized_residuals', 'loss_per_datum',
                         'grad_sources', 'grad_origin_times', 'observation_indices'):
                if getattr(b, name) is None:
                    self.assertIsNone(getattr(a, name))
                else:
                    np.testing.assert_allclose(getattr(a, name), getattr(b, name), rtol=1e-12)
            if b.grad_velocity['P'] is None:
                self.assertIsNone(a.grad_velocity['P'])
            else:
                np.testing.assert_allclose(a.grad_velocity['P'], b.grad_velocity['P'], rtol=1e-12)

    def check_schedule(self, batch, workers, count, expected_counts, *, mode='auto',
                       group_size=None, gradient='both'):
        data, model, pool = ExampleData(count), AnalyticModel(), RecordingPool()
        inputs = models(batch, data)
        executor = parallel.ModelExecutor(model, data, workers=workers, mode=mode,
            source_group_size=group_size, gradient=gradient)
        expected = parallel.ModelExecutor(model, data, gradient=gradient).evaluate(inputs)
        with patch.object(executor, '_start', return_value=pool), \
             patch.object(parallel, '_worker_model', model), \
             patch.object(parallel, '_worker_data', data):
            actual = executor.evaluate(inputs)
        self.compare(actual, expected)
        self.assertEqual(pool.chunksize, 1)
        for m, wanted in zip(inputs, expected_counts):
            tasks = [t for t in pool.tasks if t[0] is m[0]]
            self.assertEqual(len(tasks), wanted)
            if tasks[0][3] is None:
                self.assertEqual(len(tasks), 1)
            else:
                groups = [t[3] for t in tasks]
                np.testing.assert_array_equal(np.sort(np.concatenate(groups)),
                                              np.sort(data.source_index))
                self.assertTrue(all(len(g) for g in groups))
                if group_size is None and mode == 'auto':
                    self.assertLessEqual(max(map(len, groups))-min(map(len, groups)), 1)
        return pool.tasks

    def test_five_samples_ten_workers(self):
        self.check_schedule(5, 10, 100, [2]*5)

    def test_eight_samples_ninety_six_workers(self):
        self.check_schedule(8, 96, 100, [12]*8)

    def test_remainder_and_source_limit(self):
        self.check_schedule(3, 10, 11, [4, 3, 3])
        self.check_schedule(5, 96, 2, [2]*5)

    def test_whole_models_when_batch_fills_pool(self):
        tasks = self.check_schedule(12, 10, 8, [1]*12)
        self.assertTrue(all(t[3] is None for t in tasks))

    def test_manual_overrides(self):
        self.check_schedule(5, 10, 100, [1]*5, mode='models')
        self.check_schedule(5, 10, 100, [10]*5, mode='source_groups')
        self.check_schedule(5, 10, 100, [4]*5, group_size=30)

    def test_selected_gradient_modes(self):
        for mode in ('velocity', 'source', 'none'):
            with self.subTest(mode=mode):
                self.check_schedule(3, 8, 5, [3, 3, 2], gradient=mode)

    def test_auto_one_worker_stays_serial(self):
        data = ExampleData(2)
        executor = parallel.ModelExecutor(AnalyticModel(), data, mode='auto')
        executor.evaluate(models(2, data))
        self.assertIsNone(executor._pool)

    def test_spawn_reuses_pool_across_batch_sizes_and_closes(self):
        data, model = ExampleData(3), AnalyticModel()
        # Restore parent environment after the real pool's thread settings.
        with patch.dict(os.environ), parallel.ModelExecutor(model, data, workers=2,
                                                            mode='auto') as executor:
            self.assertIsNone(executor._pool)
            workers = None
            for batch in (1, 3, 1):
                inputs = models(batch, data)
                actual = executor.evaluate(inputs)
                expected = parallel.ModelExecutor(model, data).evaluate(inputs)
                self.compare(actual, expected)
                current = tuple(p.pid for p in executor._pool._pool)
                if workers is not None:
                    self.assertEqual(current, workers)
                workers = current
            children = list(executor._pool._pool)
        self.assertTrue(all(not child.is_alive() for child in children))
        with self.assertRaises(RuntimeError):
            executor.evaluate(models(1, data))


if __name__ == '__main__':
    unittest.main()
