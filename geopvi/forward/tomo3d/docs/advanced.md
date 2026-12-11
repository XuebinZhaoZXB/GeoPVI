# Additional interfaces

For most inversions, start with `Posterior(data, config, src, rec, ...)` in the
[README](../README.md). The interfaces below are useful when you need direct
control over calculation pairs or numerical diagnostics.

## Geometry and sparse calculations

`BodyWaveForward` needs no observation object. A pair is a zero-based integer
triple `(source_index, receiver_index, phase_index)`. The phase index refers to
the explicitly supplied `phases` order, not to a hardcoded P/S code.

```python
import numpy as np
from geopvi.forward.tomo3d import BodyWaveForward

forward = BodyWaveForward(spacing=0.5)
phases = ("P", "S")
pairs = np.array([[1, 2, 1], [0, 0, 0], [1, 0, 0]])
times = forward.predict({"P": vp, "S": vs}, sources, receivers,
                        phases=phases, pairs=pairs)
# times has three entries, in the requested order.
```

Duplicate pairs and out-of-range indices are rejected. A source with no requested
pairs is not solved. P/S grouping is internal; it does not reorder returned data.
For all pairs, omit `pairs` and receive a `(nsrc,nrec,nphase)` cube.
Choose arrivals appropriate for a scalar first-arrival solver; do not silently
combine Pg, Pn and reflected arrivals into the same source/receiver/P entry.

## Loss, residuals and origin offsets

```python
result = forward.loss_and_grad(
    {"P": vp, "S": vs}, sources, receivers,
    observed=observed, sigma=sigma, phases=phases, pairs=pairs,
    origin_offsets=origin_offsets, time_mode="arrival_offset",
    return_fields=True,
)
```

Here `observed` and `sigma` have one entry per pair (sigma may also be a scalar).
Without pairs, `observed` is a dense cube; a single phase also accepts a 2D matrix.
`sigma` must broadcast to the observation shape. For a station/event uncertainty
matrix shared by P and S, use `sigma[..., None]`.

Missing data are NaN or excluded with `valid=boolean_array`. Numbers such as 0,
-1 and 100 have no automatic missing-data meaning: use an explicit mask when
importing sentinel-based files. All-invalid inputs are rejected. Data-shaped
outputs preserve the input shape and contain NaN at excluded entries. Pure
`predict` calculates all requested pairs regardless of any earlier loss call.

`time_mode="travel_time"` (default) expects nonnegative propagation observations
and zero origin offsets. `"arrival_offset"` expects picks minus a fixed reference
time for each source; the prediction is T + origin_offsets. Establish the time
reference before calling this module. Pure `predict` adds offsets whenever they
are supplied. The forward object retains neither the geometry nor observations.

Results contain:

- `propagation_times`: T; `predictions` (also `times`): T plus origin offsets;
- `loss`, `residuals`, `standardized_residuals`, `loss_per_datum`;
- `grad_velocity`: P/S dictionary, with None for unrequested blocks;
- `grad_sources`: shared xyz gradient, or None; `grad_origin_times`: analytic
  offset gradient (zero in travel_time mode);
- `fields`: None by default; optional per-phase field groups.

`result.fields["P"].fields` is a `TravelTimeFields` snapshot;
`.source_indices` maps fields to the global source table. `.observation_indices`
contains flattened input-data indices for each source, in NumPy C order. The
same convention applies to `result.observation_indices` for valid entries.
Fields reuse the gradient solve. `forward.predict_fields(velocities, sources,
phase="P")` also works independently, without observations or receivers.
For ray tracing, call the returned field object's `trace_rays` method.
For VJP and selected-arrival sensitivities use `forward.solver` (a CartesianSolver)
with the chosen phase velocity and receiver arrays grouped by source.

## Sparse observations in Posterior

```python
post = Posterior(observed, config, sources, receivers,
                 velocity={"P": vp, "S": vs}, sigma=sigma, pairs=pairs)
```

Set `phases` and `time_mode` in config. `post.predict(m)` and the synthetics from
`post.solver(m)` follow the original 1D observation order. Missing entries remain
NaN. Dense inputs retain their original 2D/3D shape. `post.parameters.pack()` and
`unpack(vector)` convert between full physical models and free parameter vectors.

## Optional CSV files

`io.write_csv(directory, sources, receivers, observed, sigma, phases=phases,
pairs=pairs, ...)` writes source, receiver and valid-pick tables plus metadata.
Optional `source_ids`, `receiver_ids` and textual `reference_times` preserve labels.
These labels do not change numerical coordinates or times.

`io.read_csv(directory)` returns a dictionary containing `sources`, `receivers`,
`pairs`, `phases`, `observed`, `sigma`, `time_mode` and label metadata. Pass its
numerical entries explicitly to `loss_and_grad` or `Posterior`; there is no data
class to construct and no automatic UTC conversion or geographic projection.
The CSV files remain compatible with the earlier table format; the Python
reader's return type has changed from a data object to a dictionary.

## Selected travel-time derivatives

```python
g = solver.travel_time_gradient(
    velocity, sources, receivers_by_source,
    source_index=0, receiver_index=1,
)
```

The result contains `time`, `grad_velocity`, `grad_source` and `grad_receiver`.
Pass `gradient="velocity"` or `"source"` to omit the other block (returned as
`None`); the default `"both"` preserves all these outputs.
The velocity/source derivatives are obtained with a fixed surrogate residual in
the adjoint. The receiver derivative is the spatial derivative of trilinear
travel-time sampling. These derivatives are subject to the same discretization
limitations as other solver outputs.

`solver.vjp(velocity, sources, receivers_by_source, weights)` calculates
`J.T @ weights` without storing a complete Jacobian. Both this operation and the
selected-arrival operation can require an extra forward solve. They are intended
for diagnostics; the ordinary loss/gradient call already returns its synthetics
without a second prediction call. No full Jacobian, JVP or Hessian is provided.

## Parallel evaluations

The public full-array operators perform one model evaluation at a time. The
posterior manages the repeated model/source-group evaluations described below.
Workers receive full physical arrays and the selected gradient modes, then call
the same forward operators. Missing derivative blocks stay `None` during merging;
they are not replaced by full-sized zero arrays.

`Posterior(..., num_processes=N)` defaults to model-sample parallelism when N > 1.
`parallel="source_groups"` instead divides a model's sources among the workers;
`source_group_size` optionally controls group size. `parallel="serial"` disables
the pool. The numerical result should be the same for all three modes.

The pool is persistent and uses Python `spawn`. Each worker starts a fresh Python
interpreter and initializes its own Julia backend on first use. An isolated Julia
backend adds one Julia process per Python worker. It is not a second layer of
source parallelism. Avoid copying an initialized Julia interpreter through `fork`.

Configure the solver before the pool starts. If you change grid-refinement
settings later, close and recreate the pool so workers receive the new settings.
Use `with Posterior(...) as post:` or `post.close()` to release workers.

## File readers

`io.write_csv(directory, data)` and `io.read_csv(directory)` exchange source,
station and observation tables with metadata. CSV is a convenience format, not
a claim of a universal seismological standard.

The wrapper accepts arrays or pick tables directly. There is no MCTomo-specific
reader; convert external file formats to these arrays in your own loading code.
QuakeML and hypoDD readers are not implemented.
