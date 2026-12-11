"""One persistent spawn pool for models and, when needed, source groups."""
import multiprocessing as mp
import os
import sys
import numpy as np

_worker_model = None
_worker_data = None


def _initialize(model, data):
    global _worker_model, _worker_data
    _worker_model, _worker_data = model, data
    if 'torch' in sys.modules:
        sys.modules['torch'].set_num_threads(1)
    # Julia initializes lazily on the first task, once per worker. Initializer
    # failure must not cause Pool to endlessly respawn failing Julia processes.


def _run(task):
    velocities, sources, offsets, selected, gradient = task
    return _worker_model.loss_and_grad(velocities, sources, _worker_data.receivers,
        origin_offsets=offsets, _source_selection=selected, gradient=gradient,
        **_worker_data.loss_kwargs())


class ModelExecutor:
    def __init__(self, model, data, *, workers=1, mode='serial', source_group_size=None, gradient='both'):
        if not isinstance(workers,int) or workers < 1 or mode not in ('auto','serial','models','source_groups'):
            raise ValueError("workers >= 1; mode auto/serial/models/source_groups")
        if source_group_size is not None and (not isinstance(source_group_size,int) or source_group_size < 1):
            raise ValueError("source_group_size must be a positive integer")
        self.model,self.workers,self.mode = model,workers,mode
        self.data = data
        self.source_group_size = source_group_size
        self.gradient = dict(gradient) if isinstance(gradient, dict) else gradient
        self._pool = None
        self._closed = False

    def _start(self):
        if self._closed:
            raise RuntimeError("executor is closed")
        if self._pool is None:
            for key in ('JULIA_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
                os.environ[key] = '1'
            self._pool = mp.get_context('spawn').Pool(self.workers,_initialize,(self.model,self.data))
        return self._pool

    def evaluate(self, models):
        """models: sequence of (velocity_dict, source_xyz, origin_offsets)."""
        if self._closed:
            raise RuntimeError("executor is closed")
        if not models:
            return []
        if self.mode == 'serial' or (self.mode == 'auto' and self.workers == 1):
            return [self.model.loss_and_grad(v, s, self.data.receivers,
                origin_offsets=t, gradient=self.gradient, **self.data.loss_kwargs())
                for v, s, t in models]
        if self.mode == 'models' or (self.mode == 'auto' and len(models) >= self.workers):
            return self._start().map(_run,[(*m,None,self.gradient) for m in models], chunksize=1)
        active = np.unique(self.data.source_index)
        tasks, boundaries = [], [0]
        per_model, remainder = divmod(self.workers, len(models))
        for index, model in enumerate(models):
            if self.mode == 'auto' and self.source_group_size is None:
                # Allocate the worker budget across this batch, then divide each
                # model's active sources evenly. Never create empty groups.
                count = min(len(active), per_model + (index < remainder))
                groups = np.array_split(active, count)
            else:
                # Explicit source_groups retains its existing default; a supplied
                # group size overrides automatic sizing when sources are split.
                n = self.source_group_size or max(1,int(np.ceil(len(active)/self.workers)))
                groups = [active[i:i+n] for i in range(0,len(active),n)]
            tasks.extend((*model,g,self.gradient) for g in groups)
            boundaries.append(len(tasks))
        # Pool.map otherwise batches tasks again, which can leave workers idle.
        results = self._start().map(_run,tasks, chunksize=1)
        return [self.model.merge(results[a:b]) for a,b in zip(boundaries[:-1],boundaries[1:])]

    def close(self):
        if self._pool is not None:
            self._pool.close(); self._pool.join(); self._pool = None
        self._closed = True

    def terminate(self):
        if self._pool is not None:
            self._pool.terminate(); self._pool.join(); self._pool = None
        self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, kind, value, traceback):
        self.close() if kind is None else self.terminate()
