"""Independent 3D travel-time operators on full physical model arrays.

CartesianSolver handles one velocity field. BodyWaveForward groups P/S calculation pairs
and adds optional origin offsets. Neither class selects inversion parameters, reads an
INI file, imports PyTorch, or starts Julia until a numerical call is made.
"""
from collections.abc import Mapping
import numpy as np
from ._internal.backend import backend, LOCK
from .results import (LossResult, TravelTimeFields, Sensitivity,
                      TravelTimeGradient, FieldGroup, BodyWaveResult, points)

__all__ = ['CartesianSolver', 'BodyWaveForward']


def _gradient_mode(value):
    if not isinstance(value, str) or value not in ('velocity', 'source', 'both', 'none'):
        raise ValueError("gradient must be 'velocity', 'source', 'both' or 'none'")
    return value


def _request(sources, receivers, phases, pairs=None):
    """Validate calculation geometry, independent of measured values."""
    src, rec = points(sources, 'sources'), points(receivers, 'receivers')
    phases = tuple(phases)
    if not len(src) or not len(rec):
        raise ValueError("sources and receivers cannot be empty")
    if not phases or len(set(phases)) != len(phases) or not set(phases) <= {'P', 'S'}:
        raise ValueError("phases must be unique P/S labels")
    shape = (len(src), len(rec), len(phases))
    if pairs is None:
        pairs = np.indices(shape).reshape(3, -1).T
    else:
        pairs = np.asarray(pairs)
        if (pairs.ndim != 2 or pairs.shape[1] != 3 or pairs.dtype.kind not in 'iu'
                or (pairs < 0).any() or (pairs >= np.array(shape)).any()):
            raise ValueError("pairs must be integer (n,3) source/receiver/phase indices in range")
        shape = (len(pairs),)
        if len(np.unique(pairs, axis=0)) != len(pairs):
            raise ValueError("duplicate source/receiver/phase pair")
    if not len(pairs):
        raise ValueError("at least one calculation pair required")
    return src, rec, phases, np.array(pairs, dtype=np.int64, copy=True), shape


def _groups(pairs, phases, selected=None):
    chosen = np.ones(len(pairs), dtype=bool)
    if selected is not None:
        chosen &= np.isin(pairs[:, 0], selected)
    for i, phase in enumerate(phases):
        rows = np.flatnonzero((pairs[:, 2] == i) & chosen)
        active = np.unique(pairs[rows, 0])
        if len(active):
            yield phase, active, [rows[pairs[rows, 0] == s] for s in active]


def _loss_inputs(observed, sigma, valid, shape):
    obs = np.asarray(observed, dtype=float)
    # A single phase also accepts a 2D matrix; retain that input shape.
    if len(shape) == 3 and shape[-1] == 1 and obs.shape == shape[:2]:
        shape = shape[:2]
    if obs.shape != shape:
        raise ValueError(f"observed must have shape {shape}")
    if valid is None:
        mask = ~np.isnan(obs)
    else:
        mask = np.asarray(valid)
        if mask.dtype.kind != 'b' or mask.shape != shape:
            raise ValueError("valid must be boolean and match observed")
    std = np.broadcast_to(np.asarray(sigma, dtype=float), shape)
    if not mask.any():
        raise ValueError("at least one valid observation required")
    if (not np.isfinite(obs[mask]).all() or not np.isfinite(std[mask]).all()
            or (std[mask] <= 0).any()):
        raise ValueError("valid observations must be finite with positive finite sigma")
    return obs.ravel(), std.ravel(), mask.ravel(), shape


class CartesianSolver:
    """Scalar 3D first-arrival solver on a Cartesian nodal velocity grid.

    No P/S label is needed: supplying Vp or Vs changes the velocity, not the
    algorithm. Coordinates are (x,y,z) in km, velocity is km/s and time is s;
    z conventionally denotes depth, positive down. Geographic projection is
    performed by the caller. This class uses NumPy, without importing PyTorch.

    Parameters
    ----------
    spacing : float
        Positive grid spacing in km, shared by x, y and z (dx=dy=dz).
    origin : array-like, shape (3,), default (0,0,0)
        Coordinates of node [0,0,0], in km; not an earthquake origin time.
    refine : bool, default True
        Enable local grid refinement around each source.
    refinement_factor : int, default 5
        Subdivision factor in the refined region; must be >= 2.
    refinement_radius : int, default 3
        Refinement extent in coarse-grid intervals around the source box,
        clipped at the model boundary; must be >= 1.

    Notes
    -----
    Velocity arrays are nodal (nx,ny,nz), with finite positive entries and
    at least four nodes per axis. Node counts may differ. Sources/receivers
    must lie between origin and origin + spacing*(shape-1), inclusive.
    Constructing the solver does not start Julia; a numerical call does.
    Changing refinement settings is allowed, but alternative values need
    numerical validation. Known grid-aligned source discontinuities remain;
    see README Limitations before using source gradients for relocation.

    Examples
    --------
    >>> import numpy as np
    >>> solver = CartesianSolver(spacing=0.5)
    >>> velocity = np.full((13, 15, 11), 5.0)
    >>> sources = np.array([[1.37, 1.23, 0.69]])
    >>> stations = np.array([[3.13, 2.21, 0.17], [2.87, 3.11, 0.31]])
    >>> receivers = [stations]  # one receiver array per source
    >>> times = solver.predict(velocity, sources, receivers)
    >>> observed = [times[0] + 0.01]  # illustrative synthetic observations
    >>> result = solver.loss_and_grad(velocity, sources, receivers,
    ...                               observed, sigma=0.05, gradient="velocity")
    """
    def __init__(self, spacing, origin=(0., 0., 0.), refine=True, *,
                 refinement_factor=5, refinement_radius=3):
        """Set grid/refinement options; see CartesianSolver for units and defaults.
        """
        self.spacing = float(spacing)
        self.origin = np.array(origin, dtype=float, copy=True)
        self.refine = bool(refine)
        self.refinement_factor = refinement_factor
        self.refinement_radius = refinement_radius
        self._refinement()
        if not np.isfinite(self.spacing) or self.spacing <= 0:
            raise ValueError("spacing must be a positive scalar; dx=dy=dz")
        if self.origin.shape != (3,) or not np.isfinite(self.origin).all():
            raise ValueError("origin must contain three finite coordinates")

    def _refinement(self):
        # Check again at solve time so users can change settings between calls.
        for name, minimum in (('refinement_factor', 2), ('refinement_radius', 1)):
            value = getattr(self, name)
            if (isinstance(value, (bool, np.bool_)) or
                    not isinstance(value, (int, np.integer)) or value < minimum):
                raise ValueError(f"{name} must be an integer >= {minimum}")
        return int(self.refinement_factor), int(self.refinement_radius)

    def _inputs(self, velocity, sources, receivers):
        factor, radius = self._refinement()
        v = np.asarray(velocity, dtype=float)
        s = points(sources, 'sources')
        if v.ndim != 3 or min(v.shape) < 4 or not np.isfinite(v).all() or (v <= 0).any():
            raise ValueError("velocity must be a positive finite nodal (nx,ny,nz) array; dimensions >= 4")
        if not len(s) or len(receivers) != len(s):
            raise ValueError("one receiver array per source required")
        rec = tuple(points(r, 'receivers') for r in receivers)
        if any(len(r) == 0 for r in rec):
            raise ValueError("empty receiver groups: omit inactive sources")
        end = self.origin + self.spacing*(np.array(v.shape)-1)
        for p in (s,) + rec:
            if (p < self.origin).any() or (p > end).any():
                raise ValueError("sources and receivers must lie within the grid")
        off = np.r_[0, np.cumsum([len(r) for r in rec])].astype(np.int64)
        return (v,s,np.concatenate(rec),off,self.spacing,self.origin,self.refine,factor,radius), off

    @staticmethod
    def _split(values, offsets):
        a = np.array(values, dtype=float, copy=True)
        return tuple(a[i:j].copy() for i,j in zip(offsets[:-1], offsets[1:]))

    @staticmethod
    def _vectors(values, offsets, name, scalar=False):
        if scalar and (np.isscalar(values) or isinstance(values,np.ndarray) and values.ndim == 0):
            a = np.full(offsets[-1], float(values))
        else:
            if len(values) != len(offsets)-1:
                raise ValueError(f"{name}: one array per source required")
            arrays = [np.asarray(x, dtype=float) for x in values]
            if any(a.shape != (j-i,) for a,i,j in zip(arrays,offsets[:-1],offsets[1:])):
                raise ValueError(f"{name} shape mismatch")
            a = np.concatenate(arrays)
        if not np.isfinite(a).all():
            raise ValueError(f"{name} must be finite")
        return a

    def predict(self, velocity, sources, receivers):
        """Compute receiver propagation times for one scalar velocity field.

        Parameters
        ----------
        velocity : array-like, shape (nx,ny,nz)
            Positive finite nodal velocity in km/s; each dimension >= 4.
        sources : array-like, shape (nsrc,3)
            Source xyz coordinates in km, with nsrc >= 1.
        receivers : sequence of nsrc arrays, each shape (nrec_i,3)
            Receiver xyz coordinates in km, grouped by source. Group sizes may
            differ but cannot be zero. For a shared station array rec, use
            [rec for _ in sources]; a bare (nrec,3) array is not this format.

        Returns
        -------
        times : tuple of ndarray
            times[i] has shape (nrec_i,), in seconds, matching receiver order
            for source i. No origin-time offsets are added. No full 3D fields
            are retained; use predict_fields for field sampling or ray tracing.
        """
        args, off = self._inputs(velocity, sources, receivers)
        with LOCK:
            times, _ = backend().predict(*args, False)
            return self._split(times, off)

    def predict_fields(self, velocity, sources):
        """Compute and retain a 3D propagation-time field for every supplied source.

        Parameters
        ----------
        velocity : array-like, shape (nx,ny,nz)
            Nodal velocity in km/s; same requirements as predict.
        sources : array-like, shape (nsrc,3)
            Source xyz coordinates in km. No receiver arrays are required.

        Returns
        -------
        state : TravelTimeFields
            state.values[i] is a read-only (nx,ny,nz) time array in seconds
            for source i. Fields use the input grid, including when local
            refinement is enabled. The snapshot also stores geometry/settings.
            state.sample(points_by_source) interpolates times;
            state.spatial_gradient(points_by_source) returns (npoint_i,3)
            spatial derivatives in s/km; state.trace_rays(receivers) computes
            rays on demand. All three take one point array per retained source.

        Notes
        -----
        Storage grows with nsrc*nx*ny*nz. These are detached diagnostic arrays,
        not a PyTorch graph or a cached adjoint workspace. To retain fields
        from an already needed loss solve, use return_fields=True there.
        """
        s = points(sources, 'sources')
        # Field solve requires no physical receiver dataset. Sampling the source
        # supplies one harmless placeholder to the upstream public API.
        args, _ = self._inputs(velocity, s, [p[None, :] for p in s])
        with LOCK:
            _, fields = backend().predict(*args, True)
            return TravelTimeFields(tuple(np.array(x, copy=True) for x in fields), s,
                                    self.spacing, self.origin, self.refine,
                                    self.refinement_factor, self.refinement_radius)

    def loss_and_grad(self, velocity, sources, receivers, observed, sigma, *,
                      return_fields=False, gradient='both'):
        """Return synthetics, weighted least-squares loss and selected derivatives.

        Parameters
        ----------
        velocity, sources, receivers : array-like / sequence
            Same inputs, units and per-source receiver grouping as predict.
        observed : sequence of nsrc arrays, each shape (nrec_i,)
            Finite observed propagation times in seconds. Missing entries must
            be removed together with their receivers before calling this API.
        sigma : positive float or sequence of arrays matching observed
            Standard deviation in seconds, not variance. A scalar applies to
            every record. Otherwise provide one vector per source; arbitrary
            NumPy broadcasting is not supported by this scalar-solver API.
        return_fields : bool, default False
            Retain the 3D fields from this solve, without a second prediction.
        gradient : {'velocity', 'source', 'both', 'none'}, default 'both'
            Select upstream velocity/xyz derivative branches. 'none' performs
            forward only. Unrequested derivative blocks are None, not zeros.

        Returns
        -------
        result : LossResult
            times: tuple of (nrec_i,) synthetic time arrays in seconds.
            loss: float, 0.5 * sum(((times-observed)/sigma)**2), over all records.
            grad_velocity: d(loss)/d(velocity), shape (nx,ny,nz), or None.
            grad_sources: d(loss)/d(source xyz), shape (nsrc,3), or None.
            residuals: times-observed, grouped like times, in seconds.
            standardized_residuals: residuals/sigma, grouped like times.
            loss_per_datum: 0.5*standardized_residuals**2, grouped like times.
            fields: TravelTimeFields if requested, otherwise None.

        Notes
        -----
        Do not call predict first: this method returns its own synthetics.
        Gradients are with respect to physical nodal velocity (not slowness
        or log velocity) and xyz in km, with sigma weighting already applied.
        This numerical result carries no PyTorch autograd graph.
        """
        gradient = _gradient_mode(gradient)
        args, off = self._inputs(velocity, sources, receivers)
        obs = self._vectors(observed, off, 'observed')
        std = self._vectors(sigma, off, 'sigma', scalar=True)
        if (std <= 0).any():
            raise ValueError("sigma must be positive")
        with LOCK:
            if gradient == 'none':
                raw_times, raw_fields = backend().predict(*args, return_fields)
                gv = gs = None
                L = None
            else:
                L, gv, gs, raw_times, raw_fields = backend().loss_gradient(
                    *args, obs, std, return_fields, gradient)
            times = self._split(raw_times, off)
            fields = None if not return_fields else TravelTimeFields(
                tuple(np.array(x, copy=True) for x in raw_fields), args[1],
                self.spacing, self.origin, self.refine,
                self.refinement_factor, self.refinement_radius)
            gv = np.array(gv, copy=True) if gradient in ('velocity', 'both') else None
            gs = np.array(gs, copy=True) if gradient in ('source', 'both') else None
        residual = np.concatenate(times)-obs
        z = residual/std
        if gradient == 'none':
            L = 0.5*np.sum(z*z)
        if not all(np.isfinite(x).all() for x in (gv, gs, residual) if x is not None) or not np.isfinite(L):
            raise RuntimeError("nonfinite result from EikonalSolvers")
        return LossResult(times,float(L),gv,gs,self._split(residual,off),
                          self._split(z,off),self._split(0.5*z*z,off),fields)

    def vjp(self, velocity, sources, receivers, weights, *, gradient='both'):
        """Calculate J.T @ weights without storing the travel-time Jacobian J.

        Parameters
        ----------
        velocity, sources, receivers : array-like / sequence
            Same model and geometry inputs as predict.
        weights : sequence of nsrc arrays, each shape (nrec_i,)
            Finite weights for individual synthetic times. For a scalar
            objective F, supply dF/dT here; their units determine output units.
        gradient : {'velocity', 'source', 'both', 'none'}, default 'both'
            Choose velocity and/or source-coordinate derivative blocks.

        Returns
        -------
        result : Sensitivity
            times: tuple of synthetic time arrays, in seconds.
            grad_velocity: J_velocity.T @ weights, shape (nx,ny,nz), or None.
            grad_sources: J_source.T @ weights, shape (nsrc,3), or None.
            Selected blocks are zero when every weight is zero.

        Notes
        -----
        Uses a fixed surrogate residual and normally costs a prediction plus
        one gradient solve. For ordinary weighted least squares, loss_and_grad
        is more direct and does not need that preliminary prediction.
        """
        gradient = _gradient_mode(gradient)
        args, off = self._inputs(velocity, sources, receivers)
        w = self._vectors(weights, off, 'weights')
        times = self.predict(velocity, sources, receivers)
        scale = float(np.max(np.abs(w)))
        if scale == 0:
            return Sensitivity(times,
                np.zeros_like(args[0]) if gradient in ('velocity', 'both') else None,
                np.zeros_like(args[1]) if gradient in ('source', 'both') else None)
        # Normalise the surrogate residual to avoid losing tiny weights when
        # subtracting them from travel times; restore their scale afterwards.
        target = self._split(np.concatenate(times)-w/scale, off)
        result = self.loss_and_grad(velocity,sources,receivers,target,1.,gradient=gradient)
        return Sensitivity(times,
            None if result.grad_velocity is None else result.grad_velocity*scale,
            None if result.grad_sources is None else result.grad_sources*scale)

    def travel_time_gradient(self, velocity, sources, receivers, *, source_index, receiver_index,
                             gradient='both'):
        """Return one arrival's sensitivities, rather than a loss gradient.

        Parameters
        ----------
        velocity, sources, receivers : array-like / sequence
            Same model and per-source receiver inputs as predict.
        source_index : int
            Zero-based index into sources.
        receiver_index : int
            Zero-based index into receivers[source_index], not a global
            station index.
        gradient : {'velocity', 'source', 'both', 'none'}, default 'both'
            Select velocity/source blocks. Receiver sensitivity is always
            computed from spatial interpolation of the retained field.

        Returns
        -------
        result : TravelTimeGradient
            time: selected propagation time in seconds.
            grad_velocity: dT/dv, shape (nx,ny,nz), in s/(km/s), or None.
            grad_source: dT/d(source xyz), shape (3,), in s/km, or None.
            grad_receiver: dT/d(receiver xyz), shape (3,), in s/km.

        Notes
        -----
        Only the selected source/receiver pair is solved after validating the
        supplied inputs. Uses a prediction plus a surrogate adjoint solve.
        Receiver sensitivity differentiates trilinear field sampling, and is
        not assumed to be the negative of the source sensitivity.
        """
        gradient = _gradient_mode(gradient)
        self._inputs(velocity, sources, receivers)
        if not isinstance(source_index, (int,np.integer)) or not 0 <= source_index < len(sources):
            raise ValueError("invalid source_index")
        if not isinstance(receiver_index, (int,np.integer)) or not 0 <= receiver_index < len(receivers[source_index]):
            raise ValueError("invalid receiver_index")
        s = np.asarray(sources)[source_index:source_index+1]
        rec = (np.asarray(receivers[source_index])[receiver_index:receiver_index+1],)
        t = self.predict(velocity,s,rec)
        result = self.loss_and_grad(velocity,s,rec,(t[0]-1.,),1.,return_fields=True,gradient=gradient)
        return TravelTimeGradient(float(t[0][0]),result.grad_velocity,
                                  None if result.grad_sources is None else result.grad_sources[0],
                                  result.fields.spatial_gradient(rec)[0][0])


class BodyWaveForward:
    """Optional P/S grouping around CartesianSolver, using full model arrays.

    P/S are labels for separate velocity fields and data axes, not different
    propagation algorithms. For a single scalar field use CartesianSolver.
    This object stores only solver settings, never geometry or observations.

    Parameters
    ----------
    spacing : float
        Positive equal-axis node spacing in km.
    origin : array-like, shape (3,), default (0,0,0)
        Grid node [0,0,0] coordinates in km.
    refine : bool, default True
        Enable source-local grid refinement.
    refinement_factor : int, default 5
        Local subdivision factor, >= 2.
    refinement_radius : int, default 3
        Extent in coarse-grid intervals around the source box, >= 1.

    Attributes
    ----------
    solver : CartesianSolver
        Underlying scalar operator. Use it for a selected phase's VJP or
        single-arrival sensitivities with receivers grouped by source.

    Examples
    --------
    >>> import numpy as np
    >>> forward = BodyWaveForward(spacing=0.5)
    >>> vp = np.full((13, 15, 11), 5.0)
    >>> src = np.array([[1.37, 1.23, 0.69]])
    >>> rec = np.array([[3.13, 2.21, 0.17]])
    >>> times = forward.predict({'P': vp, 'S': vp/1.7}, src, rec)
    >>> times.shape
    (1, 1, 2)
    >>> pairs = np.array([[0, 0, 1]])  # source 0, receiver 0, phase index 1
    >>> s_times = forward.predict({'P': vp, 'S': vp/1.7}, src, rec, pairs=pairs)
    """
    def __init__(self, spacing, origin=(0., 0., 0.), refine=True, *,
                 refinement_factor=5, refinement_radius=3):
        """Set numerical options; see BodyWaveForward for parameter definitions.
        """
        self.solver = CartesianSolver(spacing, origin, refine,
            refinement_factor=refinement_factor, refinement_radius=refinement_radius)

    @staticmethod
    def _offsets(sources, origin_offsets):
        offsets = np.zeros(len(sources)) if origin_offsets is None else np.asarray(origin_offsets, dtype=float)
        if offsets.shape != (len(sources),) or not np.isfinite(offsets).all():
            raise ValueError("one finite origin offset per source required")
        return offsets

    @staticmethod
    def _velocities(velocities, phases):
        if not isinstance(velocities, Mapping) or set(velocities) != set(phases):
            raise ValueError("velocity dictionary keys must match phases")

    def predict(self, velocities, sources, receivers, *, phases=('P', 'S'),
                pairs=None, origin_offsets=None):
        """Predict arrivals from velocity fields and a global station table.

        Parameters
        ----------
        velocities : dict of str to ndarray
            Nodal km/s fields keyed by exactly the supplied phases; for example
            {'P': vp, 'S': vs}. Each field meets CartesianSolver requirements.
        sources : array-like, shape (nsrc,3)
            Global source xyz coordinates in km.
        receivers : array-like, shape (nrec,3)
            Global station xyz coordinates in km, not grouped by source.
        phases : tuple of str, default ('P','S')
            Unique P/S labels specifying the data-axis order. For one field,
            supply phases=('P',) or ('S',) and the matching velocity dictionary.
        pairs : integer array, shape (npair,3), optional
            Rows are zero-based (source index, receiver index, phase index).
            Phase indices refer to phases. Duplicate pairs are rejected.
            None requests all source/receiver/phase combinations.
        origin_offsets : array-like, shape (nsrc,), optional
            Source origin-time offsets in seconds relative to caller-defined
            references. Default zero. Supplied offsets are added to travel times.

        Returns
        -------
        times : ndarray
            T + origin_offsets[source], in seconds. Shape (nsrc,nrec,nphase)
            without pairs (including a length-one phase axis for one phase),
            or (npair,) with pairs, in exactly the requested order.
            Only source/phase combinations present in the request are solved.
            No observation values or uncertainties are needed.
        """
        src, rec, phases, pairs, shape = _request(sources, receivers, phases, pairs)
        self._velocities(velocities, phases)
        offsets = self._offsets(src, origin_offsets)
        times = np.empty(len(pairs))
        for phase, active, rows in _groups(pairs, phases):
            recs = [rec[pairs[r, 1]] for r in rows]
            for r, t in zip(rows, self.solver.predict(velocities[phase], src[active], recs)):
                times[r] = t
        return (times + offsets[pairs[:, 0]]).reshape(shape)

    def predict_fields(self, velocities, sources, *, phase='P'):
        """Compute full propagation-time fields for one selected velocity field.

        Parameters
        ----------
        velocities : dict of str to ndarray
            Nodal velocity fields in km/s; must contain the requested phase key.
        sources : array-like, shape (nsrc,3)
            Source xyz coordinates in km; all supplied sources are solved.
        phase : {'P', 'S'}, default 'P'
            Velocity field to use. No observation or receiver input is needed.

        Returns
        -------
        state : TravelTimeFields
            state.values[i] is the (nx,ny,nz) propagation-time field in seconds
            for source i. Supports sample, spatial_gradient and trace_rays;
            see CartesianSolver.predict_fields. Origin offsets are not included.
        """
        return self.solver.predict_fields(velocities[phase], sources)

    def loss_and_grad(self, velocities, sources, receivers, observed, sigma=0.05, *,
                      phases=('P', 'S'), pairs=None, valid=None, origin_offsets=None,
                      time_mode='travel_time', return_fields=False, gradient='both',
                      _source_selection=None):
        """Compute a weighted P/S loss, same-solve synthetics and selected gradients.

        Parameters
        ----------
        velocities, sources, receivers, phases, pairs : dict / array-like
            Same inputs as predict: global source/station tables in km,
            nodal velocities in km/s, and optional indexed calculation pairs.
            phases defaults to ('P','S'); pairs defaults to all combinations.
        observed : array-like
            Observations in seconds. Shape (nsrc,nrec,nphase) without pairs;
            (nsrc,nrec) is also accepted for one phase. With pairs, shape
            (npair,) in pair order. Entries are interpreted by time_mode.
        sigma : float or array-like, default 0.05
            Positive standard deviations in seconds, broadcastable to observed.
            For an event/station matrix shared by P/S, use sigma[..., None].
        valid : bool array matching observed, optional
            True selects a record. By default all non-NaN values are selected.
            Selected observed/sigma values must be finite and sigma positive.
            At least one record is required. Numeric sentinels are not inferred.
        origin_offsets : array-like, shape (nsrc,), optional
            Source origin-time offsets in seconds; default zero.
        time_mode : {'travel_time', 'arrival_offset'}, default 'travel_time'
            travel_time expects nonnegative propagation times and zero offsets.
            arrival_offset expects picks minus a fixed per-source reference
            time; predictions are T + origin_offsets. No UTC parsing is done.
        return_fields : bool, default False
            Retain same-solve fields for active sources, grouped by phase.
        gradient : str or dict, default 'both'
            velocity/source/both/none, or one such mode per velocity key.
            Skipped blocks are None. Source gradient sums only phases requesting
            source derivatives: select them for every relevant phase to get the
            full xyz derivative. Origin derivatives are analytic from residuals.
        _source_selection : integer array, optional
            Reserved for internal parallel source tasks; leave unset in user code.

        Returns
        -------
        result : BodyWaveResult
            propagation_times: T in seconds, with the same shape as observed.
            predictions (also times): T + source offsets, same shape.
            loss: 0.5*sum(((predictions-observed)/sigma)**2), valid records only.
            grad_velocity: dict of d(loss)/dv arrays matching each velocity
            field's shape, with None for unrequested blocks.
            grad_sources: d(loss)/dxyz, shape (nsrc,3), or None.
            grad_origin_times: d(loss)/dt0, shape (nsrc,), zero in travel_time mode.
            residuals, standardized_residuals, loss_per_datum: observed-shaped
            arrays containing predictions-observed, residuals/sigma and half
            the squared standardized residual, respectively.
            observation_indices: valid flattened input indices in NumPy C order.
            fields: None, or phase -> FieldGroup. Each group has source_indices,
            per-source flattened observation_indices, and a TravelTimeFields
            snapshot accessible as result.fields[phase].fields.

        Notes
        -----
        Data-shaped outputs contain NaN at excluded records. Gradients already
        include uncertainty weighting and refer to physical velocity/xyz/time
        parameters. No preceding predict call is needed. Observations are not
        retained by this object, and outputs are detached NumPy values.
        """
        src, rec, phases, pairs, shape = _request(sources, receivers, phases, pairs)
        self._velocities(velocities, phases)
        obs, std, mask, shape = _loss_inputs(observed, sigma, valid, shape)
        offsets = self._offsets(src, origin_offsets)
        if time_mode not in ('travel_time', 'arrival_offset'):
            raise ValueError("time_mode must be travel_time or arrival_offset")
        if time_mode == 'travel_time' and ((offsets != 0).any() or (obs[mask] < 0).any()):
            raise ValueError("travel_time requires nonnegative observations and zero origin offsets")
        if isinstance(gradient, Mapping):
            if set(gradient) != set(phases):
                raise ValueError("gradient mapping keys must match velocity phases")
            modes = {p: _gradient_mode(gradient[p]) for p in phases}
        else:
            modes = {p: _gradient_mode(gradient) for p in phases}
        if _source_selection is not None:
            selected = np.asarray(_source_selection)
            if (selected.ndim != 1 or selected.dtype.kind not in 'iu' or
                    (selected < 0).any() or (selected >= len(src)).any()):
                raise ValueError("invalid source selection")
            mask = mask & np.isin(pairs[:, 0], selected)
        valid_rows = np.flatnonzero(mask)
        times = np.full(len(pairs), np.nan)
        gs = np.zeros_like(src) if any(m in ('source', 'both') for m in modes.values()) else None
        gt = np.zeros(len(src))
        gv = {p: np.zeros_like(v, dtype=float) if modes[p] in ('velocity', 'both') else None
              for p, v in velocities.items()}
        fields = {} if return_fields else None
        loss = 0.
        for phase, active, local_rows in _groups(pairs[mask], phases):
            rows = [valid_rows[r] for r in local_rows]
            recs = [rec[pairs[r, 1]] for r in rows]
            target = [obs[r] - offsets[pairs[r, 0]] for r in rows]
            result = self.solver.loss_and_grad(velocities[phase], src[active], recs, target,
                [std[r] for r in rows], return_fields=return_fields, gradient=modes[phase])
            loss += result.loss
            if result.grad_velocity is not None:
                gv[phase] += result.grad_velocity
            if result.grad_sources is not None:
                gs[active] += result.grad_sources
            for r, t in zip(rows, result.times):
                times[r] = t
            if return_fields:
                fields[phase] = FieldGroup(active.copy(), tuple(r.copy() for r in rows), result.fields)
        predictions = times + offsets[pairs[:, 0]]
        residuals = np.full(len(pairs), np.nan)
        z = np.full(len(pairs), np.nan)
        residuals[valid_rows] = predictions[valid_rows] - obs[valid_rows]
        z[valid_rows] = residuals[valid_rows] / std[valid_rows]
        if time_mode == 'arrival_offset':
            np.add.at(gt, pairs[valid_rows, 0], residuals[valid_rows] / std[valid_rows]**2)
        shaped = lambda a: a.reshape(shape)
        return BodyWaveResult(shaped(times), shaped(predictions), loss, gv, gs, gt,
            shaped(residuals), shaped(z), shaped(0.5*z*z), valid_rows, fields)

    @staticmethod
    def merge(results):
        """Merge disjoint internal source-task results; not a user modelling API.

        Parameters
        ----------
        results : nonempty sequence of BodyWaveResult
            Sparse source-task results with matching gradient modes, no fields,
            and disjoint observation_indices covering the entire output vector.

        Returns
        -------
        result : BodyWaveResult
            Summed loss/gradients and assembled data arrays. Mutates and returns
            the first input result. Raises ValueError for overlaps or gaps.
        """
        if not results:
            raise ValueError("no results to merge")
        if any(r.fields is not None for r in results):
            raise ValueError("request diagnostic fields separately from source-task merging")
        out = results[0]
        seen = np.zeros(out.predictions.size, dtype=bool)
        seen[out.observation_indices] = True
        for r in results[1:]:
            if ((out.grad_sources is None) != (r.grad_sources is None) or
                    set(out.grad_velocity) != set(r.grad_velocity) or
                    any((v is None) != (r.grad_velocity[p] is None)
                        for p, v in out.grad_velocity.items())):
                raise ValueError("source tasks must request matching gradient modes")
            idx = r.observation_indices
            if seen[idx].any():
                raise ValueError("overlapping source tasks")
            seen[idx] = True
            for name in ('propagation_times','predictions','residuals','standardized_residuals','loss_per_datum'):
                getattr(out, name).flat[idx] = getattr(r, name).ravel()[idx]
            out.loss += r.loss
            if out.grad_sources is not None:
                out.grad_sources += r.grad_sources
            out.grad_origin_times += r.grad_origin_times
            for p in out.grad_velocity:
                if out.grad_velocity[p] is not None:
                    out.grad_velocity[p] += r.grad_velocity[p]
        if not seen.all():
            raise ValueError("incomplete source task results")
        out.observation_indices = np.arange(out.predictions.size)
        return out
