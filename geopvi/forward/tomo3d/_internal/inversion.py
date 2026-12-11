"""Private posterior setup: INI adaptation, parameter masks and batch evaluation.

User choices belong in the main program; this module translates them into full
physical arrays before calling forward.py. It does not alter Julia algorithms.
"""
from collections.abc import Mapping
from configparser import ConfigParser, SectionProxy
import numpy as np
from ..results import readonly
from ..forward import BodyWaveForward, _request, _loss_inputs, _groups
from .parallel import ModelExecutor


class _PickData:
    """Private fixed arrays owned by the posterior, never by a forward operator."""
    def __init__(self, sources, receivers, observed, sigma, *, phases, valid=None,
                 pairs=None, time_mode='travel_time'):
        src, rec, phases, pairs, shape = _request(sources, receivers, phases, pairs)
        obs, std, keep, shape = _loss_inputs(observed, sigma, valid, shape)
        if time_mode not in ('travel_time', 'arrival_offset'):
            raise ValueError("time_mode must be travel_time or arrival_offset")
        if time_mode == 'travel_time' and (obs[keep] < 0).any():
            raise ValueError("propagation observations cannot be negative")
        self.sources, self.receivers = readonly(src), readonly(rec)
        self.phases, self.time_mode, self.shape = phases, time_mode, shape
        self.rows = np.flatnonzero(keep)
        self.pairs = readonly(pairs[keep], np.int64)
        self.observed, self.sigma = readonly(obs[keep]), readonly(std[keep])
        self.source_index, self.receiver_index = self.pairs[:, 0], self.pairs[:, 1]
        self.phase = np.asarray(phases)[self.pairs[:, 2]]

    def dense(self, values):
        out = np.full(self.shape, np.nan)
        out.flat[self.rows] = values
        return out

    def loss_kwargs(self):
        return dict(observed=self.observed, sigma=self.sigma, phases=self.phases,
                    pairs=self.pairs, time_mode=self.time_mode)


def _read_config(config):
    """Return typed settings without modifying the caller's configuration.

    Other INI sections are left alone. ExtendedInterpolation is handled by
    ConfigParser, so settings can refer to values in those sections.
    """
    if isinstance(config, ConfigParser):
        sections = [s for s in config.sections() if s.lower() == 'tomo3d']
        if len(sections) != 1:
            raise ValueError("config must have exactly one [tomo3d] section")
        config = config[sections[0]]
    if isinstance(config, SectionProxy):
        integers = {'nx', 'ny', 'nz', 'refinement_factor', 'refinement_radius'}
        values = {}
        for key in config:
            if key in integers:
                values[key] = config.getint(key)
            elif key == 'spacing':
                values[key] = config.getfloat(key)
            elif key == 'refine':
                values[key] = config.getboolean(key)
            elif key in ('origin', 'phases'):
                parts = config[key].replace(',', ' ').split()
                values[key] = tuple(map(float, parts)) if key == 'origin' else tuple(parts)
            else:
                values[key] = config[key]
        config = values
    if not isinstance(config, Mapping):
        raise TypeError("config must be a mapping or ConfigParser with [tomo3d]")
    config = dict(config)
    known = {'nx', 'ny', 'nz', 'spacing', 'origin', 'phases', 'time_mode',
             'refine', 'refinement_factor', 'refinement_radius'}
    unknown = set(config) - known
    if unknown:
        raise ValueError(f"unknown tomo3d config keys: {sorted(unknown)}")
    missing = {'nx', 'ny', 'nz', 'spacing'} - set(config)
    if missing:
        raise ValueError(f"missing tomo3d config keys: {sorted(missing)}")
    return config


def mask(value, shape, default=False):
    if value is None:
        return np.full(shape,default,dtype=bool)
    a = np.asarray(value)
    if a.dtype.kind != 'b':
        raise ValueError("free parameter masks must be boolean")
    if len(shape) == 2 and a.shape == (shape[0],):
        a = a[:,None]
    return np.broadcast_to(a,shape).copy()


class ParameterMap:
    """Order: free Vp, free Vs (if present), free xyz, free origin offsets."""
    def __init__(self, data, velocities, *, velocity_free=None, source_free=None,
                 origin_offsets=None, origin_time_free=None):
        if not set(velocities) <= {'P','S'} or not set(data.phase) <= set(velocities):
            raise ValueError("velocity fields must cover all observed phases using P/S keys")
        self.phases = tuple(p for p in ('P','S') if p in velocities)
        self.velocities = {p:readonly(velocities[p]) for p in self.phases}
        self.velocity_free = {}
        for p,v in self.velocities.items():
            if v.ndim != 3 or min(v.shape) < 4 or not np.isfinite(v).all() or (v <= 0).any():
                raise ValueError("baseline velocity fields must be positive finite 3D node arrays")
            supplied = None if velocity_free is None else velocity_free[p]
            self.velocity_free[p] = mask(supplied,v.shape,True)
        self.sources = readonly(data.sources)
        self.source_free = mask(source_free,self.sources.shape)
        self.origin_offsets = readonly(np.zeros(len(self.sources)) if origin_offsets is None else origin_offsets)
        if self.origin_offsets.shape != (len(self.sources),) or not np.isfinite(self.origin_offsets).all():
            raise ValueError("one finite baseline origin offset per source required")
        self.origin_time_free = mask(origin_time_free,self.origin_offsets.shape)
        if data.time_mode == 'travel_time' and (self.origin_time_free.any() or (self.origin_offsets != 0).any()):
            raise ValueError("origin parameters require arrival_offset data")
        active = np.unique(data.source_index)
        missing = np.ones(len(self.sources),dtype=bool); missing[active] = False
        if self.source_free[missing].any() or self.origin_time_free[missing].any():
            raise ValueError("cannot free an unobserved source parameter")
        self.ndim = sum(m.sum() for m in self.velocity_free.values()) + self.source_free.sum() + self.origin_time_free.sum()
        self.ndim = int(self.ndim)
        if self.ndim == 0:
            raise ValueError("at least one free parameter required for Posterior")

    def pack(self, velocities=None, sources=None, origin_offsets=None):
        v = self.velocities if velocities is None else velocities
        s = self.sources if sources is None else np.asarray(sources)
        t = self.origin_offsets if origin_offsets is None else np.asarray(origin_offsets)
        return np.concatenate([np.asarray(v[p])[self.velocity_free[p]] for p in self.phases] +
                              [s[self.source_free],t[self.origin_time_free]])

    def unpack(self, x):
        x = np.asarray(x,dtype=float)
        if x.shape != (self.ndim,) or not np.isfinite(x).all():
            raise ValueError(f"physical parameter vector must be finite shape ({self.ndim},)")
        arrays = [self.velocities[p].copy() for p in self.phases] + [self.sources.copy(),self.origin_offsets.copy()]
        masks = [self.velocity_free[p] for p in self.phases] + [self.source_free,self.origin_time_free]
        pos = 0
        for a,m in zip(arrays,masks):
            n = int(m.sum()); a[m] = x[pos:pos+n]; pos += n
        return dict(zip(self.phases,arrays[:-2])),arrays[-2],arrays[-1]

    def gradient(self, result):
        arrays = [result.grad_velocity[p] for p in self.phases] + [result.grad_sources,result.grad_origin_times]
        masks = [self.velocity_free[p] for p in self.phases] + [self.source_free,self.origin_time_free]
        pieces = []
        for value, selected in zip(arrays, masks):
            if selected.any():
                if value is None:
                    raise RuntimeError("a free parameter's gradient was not computed")
                pieces.append(np.asarray(value)[selected])
        return np.concatenate(pieces)

    def gradient_modes(self, data):
        """Request whole derivative blocks for each phase; masks pack entries later."""
        modes = {}
        for p in self.phases:
            active = np.unique(data.source_index[data.phase == p])
            velocity = self.velocity_free[p].any()
            source = self.source_free[active].any()
            modes[p] = ('both' if velocity and source else 'velocity' if velocity else
                        'source' if source else 'none')
        return modes


def _from_arrays(data, config, src, rec, velocity, sigma, valid, pairs):
    """Build the numerical model once; no Julia initialization here."""
    config = _read_config(config)
    shape = tuple(config[k] for k in ('nx', 'ny', 'nz'))
    if any(isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or n < 4 for n in shape):
        raise ValueError("nx, ny, nz must be integers >= 4 (node counts)")
    phases = tuple(config.get('phases', ('P',)))
    if not phases or len(set(phases)) != len(phases) or not set(phases) <= {'P', 'S'}:
        raise ValueError("phases must contain P and/or S, without duplicates")
    if velocity is None:
        raise ValueError("provide baseline velocity (a scalar/3D array, or P/S dict)")
    if not isinstance(velocity, dict):
        if len(phases) != 1:
            raise ValueError("P/S data require velocity={'P': vp, 'S': vs}")
        velocity = {phases[0]: velocity}
    if set(velocity) != set(phases):
        raise ValueError("velocity keys must match config['phases']")
    velocities = {}
    for p, v in velocity.items():
        a = np.asarray(v, dtype=float)
        if a.ndim == 0:
            a = np.full(shape, float(a))
        if a.shape != shape:
            raise ValueError(f"{p} velocity shape must match (nx, ny, nz)={shape}")
        velocities[p] = a
    model = BodyWaveForward(config['spacing'], config.get('origin', (0., 0., 0.)),
        config.get('refine', True), refinement_factor=config.get('refinement_factor', 5),
        refinement_radius=config.get('refinement_radius', 3))
    observations = _PickData(src, rec, data, sigma, phases=phases, valid=valid,
        pairs=pairs, time_mode=config.get('time_mode', 'travel_time'))
    # Reject inconsistent geometry before the first expensive backend call.
    for phase, active, rows in _groups(observations.pairs, phases):
        model.solver._inputs(velocities[phase], observations.sources[active],
                       [observations.receivers[observations.receiver_index[r]] for r in rows])
    return model, velocities, observations


class InversionProblem:
    """Private inversion setup: fixed observations and free-parameter masks.

    Accepts NumPy model vectors. No prior, autograd, or torch dependency.
    For a forward calculation without observed data or free-parameter masks,
    use BodyWaveForward or CartesianSolver directly.
    """
    def __init__(self, data, config=None, src=None, rec=None, *, velocity=None,
                 sigma=0.05, valid=None, pairs=None, velocity_free=None, source_free=None,
                 origin_offsets=None, origin_time_free=None,
                 num_processes=1, parallel=None, source_group_size=None):
        """Construct from dense arrays or sparse pairs with 1D observations.

        data: observed (nsrc,nrec) for one phase, or (nsrc,nrec,nphase).
        config: mapping or ConfigParser [tomo3d] with nx,ny,nz,spacing;
                optional origin,phases,time_mode,
                refine,refinement_factor,refinement_radius.
        src,rec: global (n,3) coordinates in km; missing picks are NaN.
        velocity: baseline scalar/3D array for one phase, or a P/S dict.
        Free masks select entries of this baseline to replace with samples.
        """
        model, velocities, self.data = _from_arrays(
            data, config, src, rec, velocity, sigma, valid, pairs)
        if velocity_free is not None and not isinstance(velocity_free, dict):
            velocity_free = {p: velocity_free for p in velocities}
        self.model = model
        self.parameters = ParameterMap(self.data, velocities, velocity_free=velocity_free,
            source_free=source_free, origin_offsets=origin_offsets, origin_time_free=origin_time_free)
        self.gradient_modes = self.parameters.gradient_modes(self.data)
        if parallel is None:
            parallel = 'auto' if num_processes > 1 else 'serial'
        self.executor = ModelExecutor(model,self.data,workers=num_processes,mode=parallel,
            source_group_size=source_group_size,gradient=self.gradient_modes)

    @property
    def ndim(self):
        """Number of free scalar parameters in each model vector (int).
        """
        return self.parameters.ndim

    @property
    def initial_model(self):
        """Return a copy of the baseline free physical parameters, shape (ndim,).

        Order: free P velocity nodes, free S velocity nodes, free source xyz,
        then free origin offsets; each block uses NumPy C-order mask selection.
        Velocities are km/s, coordinates km and time offsets seconds.
        """
        return self.parameters.pack()

    def _single(self, x):
        if self.executor._closed:
            raise RuntimeError("tomography operator is closed")
        return self.parameters.unpack(x)

    def _dense(self, values):
        return self.data.dense(values)

    def predict(self, x):
        """Predict synthetic observations for one free model vector, without an adjoint.

        Parameters
        ----------
        x : array-like, shape (ndim,)
            Finite physical parameters in initial_model order. Posterior also
            accepts a torch tensor and detaches it for numerical evaluation.

        Returns
        -------
        synthetic : ndarray, shape matching the original input data
            Predicted seconds, including origin offsets in arrival_offset mode.
            Missing/excluded input records remain NaN. Dense data remain 2D/3D;
            sparse data remain 1D in input pair order. No autograd graph is kept.
        """
        velocities, sources, offsets = self._single(x)
        return self._dense(self.model.predict(velocities, sources, self.data.receivers,
            origin_offsets=offsets, phases=self.data.phases, pairs=self.data.pairs))

    def loss_and_grad(self, x):
        """Compute one model's synthetics, data loss and free-parameter gradient.

        Parameters
        ----------
        x : array-like, shape (ndim,)
            Finite physical parameters in initial_model order. Posterior also
            accepts a torch tensor; numerical outputs are detached.

        Returns
        -------
        synthetic : ndarray, shape matching the original input data
            Predictions in seconds, including any origin offsets. Missing
            entries remain NaN, including in sparse 1D input.
        loss : float
            0.5*sum(((synthetic-data)/sigma)**2) over valid records; no prior.
        gradient : ndarray, shape (ndim,)
            d(loss)/dx, ordered like initial_model, with sigma weighting
            already applied. Contains only the selected free parameters.

        Notes
        -----
        Performs its own forward/selected-adjoint work; do not call predict
        first. Use log_prob on Posterior for a differentiable torch result.
        """
        velocities, sources, offsets = self._single(x)
        result = self.model.loss_and_grad(velocities, sources, self.data.receivers,
            origin_offsets=offsets, gradient=self.gradient_modes, **self.data.loss_kwargs())
        return self._dense(result.predictions), result.loss, self.parameters.gradient(result)

    def solver(self, x):
        """Alias of loss_and_grad(x), following GeoPVI's existing solver convention.

        Input x is one (ndim,) free physical model vector. Returns
        (synthetic, loss, gradient): data-shaped NumPy predictions in seconds,
        a float weighted data loss, and a (ndim,) NumPy gradient. Missing data
        stay NaN; the prior is not included. See loss_and_grad for details.
        """
        return self.loss_and_grad(x)

    def predict_fields(self, x, *, phase='P'):
        """Compute diagnostic propagation-time fields for one model and phase.

        Parameters
        ----------
        x : array-like, shape (ndim,)
            Free physical model vector in initial_model order. Posterior also
            accepts a torch tensor and detaches it.
        phase : {'P', 'S'}, default 'P'
            Velocity field to use; must be present in the configured model.

        Returns
        -------
        state : TravelTimeFields
            state.values[i] is a (nx,ny,nz) time field in seconds for source i.
            All sources are solved, including those without observations, so
            all must lie in the grid. Origin offsets are not included.
            state.sample, spatial_gradient and trace_rays take point arrays
            grouped by source. Fields are detached snapshots and use memory
            proportional to nsrc*nx*ny*nz.
        """
        velocities, sources, _ = self._single(x)
        if phase not in velocities:
            raise ValueError(f"phase {phase!r} is not in this model")
        return self.model.solver.predict_fields(velocities[phase], sources)

    def evaluate(self, x):
        """Return batch losses, numerical gradients, and results with synthetics."""
        x = np.asarray(x,dtype=float)
        if x.ndim != 2 or x.shape[1] != self.parameters.ndim or len(x) == 0 or not np.isfinite(x).all():
            raise ValueError("x must be a nonempty finite (batch,nparameter) array")
        results = self.executor.evaluate([self.parameters.unpack(row) for row in x])
        return np.array([r.loss for r in results]),np.stack([self.parameters.gradient(r) for r in results]),results

    def close(self):
        """Close and join the persistent worker pool; return None.

        Call when finished or use with Posterior(...) as post. Subsequent
        model evaluations on this object are rejected. This does not shut
        down a main-process Julia backend shared by other numerical operators.
        """
        self.executor.close()

    def __enter__(self):
        return self

    def __exit__(self, kind, value, traceback):
        self.executor.__exit__(kind,value,traceback)
