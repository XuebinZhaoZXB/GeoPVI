# 3D body-wave tomography

This module calculates seismic first-arrival travel times in a 3D velocity model.
It also calculates the gradient of a travel-time misfit with respect to nodal
velocity and source position. It can be used for forward modelling, earthquake
location studies, and variational inversion with GeoPVI.

The numerical solver is [EikonalSolvers.jl](https://github.com/GinvLab/EikonalSolvers.jl).
It uses a second-order fast marching method for travel times and a **discrete
adjoint** for gradients. This wrapper provides Python and PyTorch interfaces.
The scalar solver does not distinguish P from S: Vp and Vs are simply two
different velocity fields. An optional BodyWaveForward interface runs them
separately and combines their source-location and origin-time gradients.

This version supports **3D Cartesian, isotropic, first-arrival** calculations.
It does not yet expose the upstream spherical solver. Some source-location and
refinement settings have known numerical limitations; see [Limitations](#limitations).

## Installation

These steps are optional: they are only needed to use this 3D travel-time solver.
A basic GeoPVI installation (`python -m pip install -e .`) includes its source
files, but does not install tomo3d's optional dependencies or a Julia runtime.

For full GeoPVI setup, including this solver's Python dependencies and Julia
packages, use Python >= 3.10 (3.12 recommended) and run from the repository root:

```bash
sh setup.sh install
```

This also builds the existing 2D solvers and selects the `process` backend for
tomo3d. First-time downloads need internet access. See
[installation details](docs/installation.md) for build requirements.

To install only the optional tomo3d dependencies with GeoPVI, choose one of
these commands from the **GeoPVI repository root** instead:

```bash
# Forward modelling and numerical gradients, without adding PyTorch:
python -m pip install -e ".[tomo3d]"

# Alternatively, include PyTorch for the GeoPVI Posterior interface:
python -m pip install -e ".[tomo3d-inversion]"
```

The bracketed name selects an optional dependency group defined in `setup.py`.
The full setup above also installs these dependencies through `requirements.txt`.
`-e` keeps Python source edits
available without reinstalling; omit it for a regular installation. You can use
`pip install` instead if that pip belongs to the Python environment you will run.

These commands install the Python package and dependencies. They do not run the
wrapper's Julia setup. **There is no `build_ext --inplace` step for tomo3d.**
To prepare the Julia runtime and packages in advance, optionally run:

```bash
python -m geopvi.forward.tomo3d.install
```

If you skip this step, the first actual solver call finds or downloads Julia and
installs missing Julia dependencies. Downloads and preparation may take several
minutes or longer and need internet access when files are missing. Importing the
module alone does not start Julia or download anything.

Later sessions reuse the installed files. Each new Python process still needs
to start Julia, load the solver and may compile methods on its first calculation.
Repeated calls in the same process reuse the running backend. The setup command
does not eliminate all first-call compilation, and does not need to be repeated
before each run. No shell script needs to be sourced.

The default backend uses JuliaCall. An optional persistent Julia subprocess is
available for environments with native-library conflicts. Backend selection,
cache locations and version requirements are in
[the installation notes](docs/installation.md).

## Forward modelling without Posterior

`CartesianSolver` accepts one velocity field and one receiver array per source.
It is available from the independent `forward` module, with no PyTorch or
`Posterior` import. Use full model arrays for single-model calculations:

```python
import numpy as np
from geopvi.forward.tomo3d.forward import CartesianSolver

src = np.array([[1.37, 1.23, 0.69], [2.13, 0.81, 1.37]])
rec = np.array([[3.13, 2.21, 0.17], [2.87, 3.11, 0.31]])

solver = CartesianSolver(spacing=0.5)
velocity = np.full((13, 15, 11), 5.0)
receivers_by_source = [rec for _ in src]

times = solver.predict(velocity, src, receivers_by_source)
observed = [t + 0.01 for t in times]   # illustrative synthetic observations
result = solver.loss_and_grad(
    velocity, src, receivers_by_source, observed, sigma=0.05,
)
```

`times` and `result.times` are tuples of per-source arrays. `result` also contains
`loss`, `grad_velocity`, `grad_sources`, `residuals`, `standardized_residuals`, and
`loss_per_datum`. Velocity gradients have shape `(nx, ny, nz)`; source gradients
have shape `(nsrc, 3)`. These are derivatives with respect to the input nodal
velocities and coordinates, not ray lengths. By default both are computed; pass
`gradient="velocity"` or `gradient="source"` to compute only one type.
The unrequested gradient is `None`, not an array of zeros.

The source refinement controls are available in `config` or in `CartesianSolver`:

```python
solver = CartesianSolver(
    spacing=0.5, refine=True, refinement_factor=5, refinement_radius=3,
)
```

Factor 5 means local grid spacing h/5. Radius 3 extends the source-enclosing box
by three coarse-grid intervals on each side, clipped at the model boundary.
The refined velocity comes from the coarse model; it adds no inversion parameters.
The wrapper accepts integer factor >= 2 and radius >= 1. Keep these settings fixed
during an inversion, and validate alternatives before using them; larger values
are not automatically more accurate. `refine=False` disables local refinement.

The same object provides `predict_fields`, `travel_time_gradient` and `vjp`.
For example, a selected arrival's velocity, source and receiver derivatives are:

```python
g = solver.travel_time_gradient(
    velocity, src, receivers_by_source, source_index=0, receiver_index=0,
)
# g.time, g.grad_velocity, g.grad_source, g.grad_receiver
```

For convenience when combining P and S, you can use `BodyWaveForward`.
`phases` labels the velocity fields and data axes; it does not select a different
propagation equation. This layer is optional: `CartesianSolver` needs no phase
labels, and is sufficient for any single scalar velocity field.

`BodyWaveForward` stores only numerical settings. A
prediction needs velocities and geometry, with no observed data or posterior:

```python
from geopvi.forward.tomo3d import BodyWaveForward

forward = BodyWaveForward(spacing=0.5)
vp = velocity
vs = vp / 1.7
velocities = {"P": vp, "S": vs}
times = forward.predict(velocities, src, rec, phases=("P", "S"))
# times.shape == (nsrc, nrec, 2)
```

When observations are available, supply them to the loss call. For a runnable
synthetic example, set `data_ps = times + [0.01, 0.02]`:

```python
result = forward.loss_and_grad(
    velocities, src, rec, observed=data_ps, sigma=[0.05, 0.10],
    phases=("P", "S"), gradient="velocity",
)
synthetic = result.times   # same shape as data_ps; NaN at missing picks
# result.loss, result.grad_velocity["P"], result.grad_velocity["S"]
# result.grad_sources is None because only velocity derivatives were requested.
```

This call returns synthetics and gradients from the same solve. Observations are
not stored in `forward`. `result.times` is an alias of `result.predictions`;
`result.propagation_times` excludes any origin offsets.

Without `pairs`, `predict` always returns `(nsrc,nrec,nphase)`, including a final
axis of length one for P-only calculations. `loss_and_grad` also accepts a 2D
observation matrix for one phase and preserves that shape. Optional `pairs` is an
integer `(npair,3)` array of **source, receiver, phase indices**, all zero-based.
With it, predictions and observations are 1D in exactly the supplied pair order.
Only requested sources/phases are solved. See [the advanced notes](docs/advanced.md)
for sparse input, origin offsets and fields.

## Code organization and responsibilities

```text
tomo3d/
    forward.py        # independent CartesianSolver and BodyWaveForward
    posterior.py      # GeoPVI log_prob and autograd
    results.py        # results, field sampling and ray diagnostics
    io.py             # optional CSV exchange
    install.py        # optional one-time Julia setup
    __init__.py       # public numerical imports
    _internal/        # private inversion, parallel and Julia runtime helpers
    julia/            # bridge, pinned solver source and patch records
    docs/             # installation details, advanced usage, example INI
    tests/            # Python regression tests
```

The **main program** reads project files, selects observations, projects geographic
coordinates, establishes time references, reads the INI file and chooses which
parameters to invert. These project decisions do not belong in the forward solver.

`forward.py` accepts velocity arrays, source/receiver coordinates and optional
calculation pairs. It groups P/S solves and returns times, gradients or diagnostic
fields. It does not own an observed dataset, select inversion parameters or read
configuration files. Its loss method takes observations as call arguments, just
as a waveform misfit operator does.

`posterior.py` owns fixed observations and errors. Its private setup in
`_internal/inversion.py` selects valid picks once, reads configuration, expands
sample vectors into full physical models, and chooses gradient modes from the
free-parameter masks. A private array container keeps those fixed posterior
inputs together; users do not construct it. `_internal/parallel.py` passes the
fixed arrays and models to workers. Julia runtime helpers remain private.

The former public `Observations` class and `BodyWaveForward.from_dense` have been
removed. Use the array calls above. `Posterior(data, config, src, rec, ...)` keeps
its usual interface; the old `Posterior(forward_with_data, velocities)` form is
removed. Optional CSV readers return dictionaries of arrays and metadata.

## GeoPVI inversion with Posterior

For a GeoPVI inversion, `Posterior` stores the observations, grid, source and
receiver positions, uncertainty, and fixed parameter values. You do not need to
construct any data classes.

This is a small P-wave example. Replace `data` with your measured travel times:

```python
import numpy as np
from geopvi.forward.tomo3d.posterior import Posterior

config = {"nx": 13, "ny": 15, "nz": 11, "spacing": 0.5}
src = np.array([[1.37, 1.23, 0.69], [2.13, 0.81, 1.37]])
rec = np.array([[3.13, 2.21, 0.17], [2.87, 3.11, 0.31], [0.31, 3.17, 0.27]])
data = np.array([[0.42, np.nan, 0.45], [0.43, 0.50, 0.64]])

post = Posterior(data, config, src, rec, velocity=5.0, sigma=0.05)
m = post.initial_model

synthetic, loss, gradient = post.solver(m)
```

Here, `velocity=5.0` creates a uniform starting model. You can instead supply a
`(nx, ny, nz)` velocity array. All velocity nodes are free by default; source
positions and origin times are fixed unless you request otherwise.

- `m` is a 1D vector containing the free physical parameters.
- `synthetic` has the same shape as `data`; missing picks remain `NaN`.
- `loss` is a scalar; `gradient` has the same shape as `m`.
- `post.solver(m)` calculates the forward solution and gradient together.
  **Do not call `predict` first when you need the loss and gradient.**
- `post.predict(m)` calculates synthetic data without the adjoint.

For a batch of models, `post.evaluate(x)` returns `(losses, gradients, results)`.
`x` has shape `(nsamples, post.ndim)`. The `results` list also contains residuals,
standardized residuals and each observation's loss contribution.

The objective is

```text
loss = 0.5 * sum(((synthetic - observed) / sigma)**2)
```

Only valid observations enter this sum. `sigma` is a standard deviation in seconds,
not a variance or an arbitrary quality weight.

### Use with GeoPVI / PyTorch

```python
import torch

x = torch.tensor(m[None, :], dtype=torch.float64, requires_grad=True)
logp = post.log_prob(x)
(-logp.mean()).backward()
```

`post.log_prob(x)` returns one log-posterior value per model:
`-loss + log_prior(x)`. Supply a PyTorch `log_prior` function to the constructor
if needed. Without one, the result is the unnormalised log likelihood.
The numerical gradients are passed into PyTorch in the same way as GeoPVI's
`fwi2d` interface. Parameter transforms should remain in the PyTorch graph.

For parallel evaluations, set `num_processes=2` or more when constructing
`Posterior`. The default `parallel="auto"` uses the actual batch size of each
`post.log_prob(x)` or `post.evaluate(x)` call; there is no separate `num_sample`
argument to Posterior. Leave `source_group_size=None`:

- With at least as many samples as workers, each task computes one complete model.
- With fewer samples, the worker budget is divided as evenly as possible among
  samples. Each sample's active sources are then split into balanced groups.
  Five samples and ten workers give two source groups per sample. Eight samples
  and 96 workers give twelve groups per sample, if at least twelve sources have
  valid observations. Three samples and ten workers give 4, 3 and 3 groups.
- Groups are capped by the number of active sources, so no empty tasks are made.

All tasks share one persistent Python `multiprocessing` spawn pool; workers are
not permanently assigned to a sample. The pool starts on the first parallel
call and is reused across iterations, including changes in batch size. Each
worker initializes its Julia backend on its first numerical task.

Explicit `parallel="models"` always uses whole models. Explicit
`parallel="source_groups"` retains the manual strategy: the default group size
is `ceil(active_sources / num_processes)` for every model. Supplying
`source_group_size` controls sources per task in either mode that splits sources;
it is ignored for whole-model or serial tasks. `parallel="serial"` disables the
pool. Single-model `post.solver(m)` and `post.predict(m)` also bypass the pool.

Julia remains serial inside each worker: 12 workers do not automatically use
8 cores each on a 96-core node. More workers require enough independent tasks
and memory for their separate Julia runtimes, velocity arrays and gradients.
Automatic grouping is a scheduling rule, not a guarantee of linear speedup.
Use a main guard in Python scripts (`if __name__ == "__main__":`) and call
`post.close()` when finished. A `with Posterior(...) as post:` block also closes
the worker pool; keep that block outside the inversion iteration loop.

## Read settings from an INI file

`Posterior` accepts a `ConfigParser`, as well as the dictionary shown above.
The main program reads the file; the posterior's private setup converts its
values into numerical arguments. The forward operators do not read INI files:
`CartesianSolver` gets explicit spacing/origin/refinement values and obtains
node counts from the supplied velocity array's shape. For example, save this as `tomo3d.ini`:

```ini
[tomo3d]
nx = 13
ny = 15
nz = 11
spacing = 0.5
origin = 0, 0, 0
phases = P
time_mode = travel_time
refine = true
refinement_factor = 5
refinement_radius = 3
```

Read it in your main program and pass the resulting object directly:

```python
import configparser
from geopvi.forward.tomo3d.posterior import Posterior

config = configparser.ConfigParser(
    interpolation=configparser.ExtendedInterpolation(),
)
config.read("tomo3d.ini")
post = Posterior(data, config, src, rec, velocity=vp, sigma=0.05)
```

Setting `config._interpolation` after construction also works, as in existing
GeoPVI examples; the constructor above uses ConfigParser's public API.
`[TOMO3D]` is also accepted. Other sections are not interpreted by tomo3d, and
`${section:option}` interpolation works. Node counts and refinement controls
are read as integers, `spacing` as a float, and `refine` as a boolean. `origin`
and `phases` accept comma- or whitespace-separated values; use `phases = P, S`
for two phases. Pass observation arrays, uncertainties, baseline velocities and
free-parameter masks as constructor arguments. Unknown tomo3d settings raise an
error to catch typos.

## Data, grid and free parameters

| Input | Meaning |
|---|---|
| `src` | `(nsrc, 3)` source coordinates |
| `rec` | `(nrec, 3)` global receiver coordinates |
| `data` | `(nsrc, nrec)` for one phase, or `(nsrc, nrec, nphase)` |
| `sigma` | A scalar, or an array broadcastable to the observations |
| `pairs` | Optional `(npair,3)` source/receiver/phase indices; supply 1D `data` when used |
| `velocity` | Starting nodal velocity: scalar/3D array for one phase, P/S dict for two phases |
| `velocity_free` | Boolean mask selecting velocity nodes to invert; default all free |
| `source_free` | Boolean `(nsrc,)` or `(nsrc, 3)` mask; default all fixed |
| `origin_time_free` | Boolean `(nsrc,)` mask; default all fixed |

Use km for coordinates, km/s for velocity, and seconds for times. Axes are x, y, z;
z normally means depth, positive down. Geographic coordinates must be projected
before calling this Cartesian solver.

`nx`, `ny`, `nz` count **nodes**, not cells, and must each be at least 4 in this
wrapper. `spacing` is one value: dx = dy = dz. Node counts may differ, so the model
volume can be a rectangular box. `config["origin"]` gives the first node's xyz
coordinates; it defaults to `(0, 0, 0)`.

Missing observations should be `NaN`, or excluded with the constructor's boolean
`valid` mask. Values such as 0 and 100 are not automatically treated as missing.
The core interface accepts arrays; it does not require MCTomo or another program's
file layout. Sparse pick tables and optional file readers are described in
[the advanced interface notes](docs/advanced.md).

### P and S, and earthquake location

For P and S data, add these settings to the example:

```python
config["phases"] = ("P", "S")
config["time_mode"] = "arrival_offset"

post = Posterior(
    data_ps, config, src, rec,          # data_ps.shape == (nsrc, nrec, 2)
    velocity={"P": vp, "S": vs},
    sigma=[0.05, 0.10],
    source_free=[True, False],         # relocate event 0; keep source 1 fixed
    origin_offsets=[0.0, 0.0],
    origin_time_free=[True, False],
)
```

In `arrival_offset` mode, observations are pick times minus a **fixed reference
time for each event**. The prediction is propagation time plus `origin_offsets`.
A catalogue origin time can serve as the reference; its unknown correction is
then the parameter to invert. The wrapper does not parse UTC timestamps.

The default `travel_time` mode is for propagation times with known origin times.
In that mode, origin offsets must remain zero. Active sources and earthquakes can
share a dataset; the masks specify which source positions and times are fixed.

Free parameters are ordered as free Vp nodes, free Vs nodes, free xyz entries,
then free origin offsets. Arrays use NumPy C order. `post.initial_model` constructs
this vector from the starting values, so you do not need to assemble it by hand.

## Travel-time fields and rays

Full 3D fields are optional because they can use a lot of memory. For diagnostics:

```python
state = solver.predict_fields(velocity, src)
field_for_source_0 = state.values[0]      # shape (nx, ny, nz)
rays = state.trace_rays(receivers_by_source)
ray = rays[0][0]

if ray.status == "ok":
    print(ray.length, ray.max_depth)
    print(ray.takeoff_direction, ray.incidence_direction)
    lengths = ray.cell_lengths()         # {(ix, iy, iz): length_km}
```

`state` is simply the variable holding a `TravelTimeFields` object. It stores
field snapshots, sources and grid information. It does not store an adjoint
workspace. With `Posterior`, use `state = post.predict_fields(m, phase="P")`.

If a gradient call is already needed, request `return_fields=True` in the lower-level
`solver.loss_and_grad(...)` call and use `state = result.fields`. This retains the
fields from that calculation without another forward solve. The default is
`result.fields is None`.

Rays are calculated only when `trace_rays` is called, using the saved fields.
Their points run from source to receiver. `step` (default 0.01 times the grid
spacing) and `max_steps` control the tracing. Check `ray.status` before using
its geometry. Cell lengths describe the traced polyline; they are not the nodal
velocity gradient used by the adjoint.

`state.sample(points_by_source)` and `state.spatial_gradient(points_by_source)`
return interpolated travel times and their spatial derivatives. Selected-arrival
sensitivities, residual details and source-group parallelism are covered in the
[advanced notes](docs/advanced.md).

## Choose which gradients to compute

Independent numerical calls accept `gradient`:

| Value | Julia call | Returned derivative blocks |
|---|---|---|
| `"velocity"` | `:gradvel` | Nodal velocity only |
| `"source"` | `:gradsrcloc` | Source xyz only |
| `"both"` (default) | `:gradvelandsrcloc` | Velocity and source xyz |
| `"none"` | Forward solve only | Neither; times and loss are still returned |

```python
result = solver.loss_and_grad(
    velocity, src, receivers_by_source, observed, sigma=0.05,
    gradient="velocity",
)
# result.grad_velocity is an array; result.grad_sources is None
```

`vjp` and `travel_time_gradient` accept the same keyword. The selected-arrival
receiver derivative still comes from spatial sampling of its field. Optional
`return_fields=True` works with all loss modes and reuses that solve's fields.

`BodyWaveForward.loss_and_grad(...)` accepts either one mode for all phases or
an explicit mapping, for example `gradient={"P": "velocity", "S": "none"}`.
Its `grad_velocity` dictionary retains phase keys with `None` for skipped
blocks. Its source gradient sums only phases that requested source derivatives;
request them for every observed phase when you need the full xyz gradient.
Origin-offset derivatives are calculated analytically from the residuals.

`Posterior` chooses modes automatically from the masks supplied at construction:

- Velocity only: request `:gradvel` for the free velocity phases.
- Source xyz only: request `:gradsrcloc` for phases with picks from free sources.
- Both: request `:gradvelandsrcloc` where both blocks are needed.
- Origin offsets only: do forward solves and use their analytic time derivatives.
- A phase with no required velocity/source derivatives uses forward only.

`post.gradient_modes` shows the phase-to-mode mapping. The same selection is used
by single-model calls, batch autograd and both parallel strategies. The packed
posterior gradient still contains exactly the selected free parameters.

This selects upstream computational branches, rather than computing both blocks
and discarding one in Python. Within a requested block the upstream solver still
computes whole arrays; individual free-node/coordinate masks are applied when
packing the result. Shared forward/adjoint work and some upstream work buffers
remain even in single-gradient modes. Runtime and memory do not scale directly
with the number of returned arrays; no factor-of-two saving is implied.

## Limitations

- Only Cartesian scalar first arrivals are exposed. Spherical coordinates,
  reflected/converted phases and differential-time inversion are not implemented.
- Upstream source initialization has travel-time jumps at some grid-aligned and
  half-grid source positions, including with refinement. Local gradient checks
  do **not** establish reliable relocation across those positions.
- Default refinement `(5,3)` and alternative `(3,2)` pass the tested local
  directional checks. `(2,1)` fails a velocity-direction check by about 18.6% in
  one test. Direct Julia and wrapper results agree. This issue is unresolved;
  accepting a parameter setting does not mean it is numerically validated.
- A separate aligned-source random velocity-direction test had about 0.56%
  discrepancy. Gradient accuracy must be checked for the intended model and geometry.
- Ray tracing is a diagnostic derived from an interpolated field. It can fail,
  and ray-integrated times need not equal the discrete receiver travel times.
- PyTorch autograd is provided for the scalar loss/log posterior. Diagnostic
  arrays do not carry an autograd graph, and second derivatives are unsupported.
- Python multiprocessing is single-machine. The memory used by the Julia runtime,
  velocity model and working fields is repeated across workers. No GPU solver is provided.

The study's numerical reports record the tested cases and failures. These small
synthetic tests are not an accuracy or performance guarantee for a field dataset.

## Source, citation and changes to EikonalSolvers

Upstream: [GinvLab/EikonalSolvers.jl](https://github.com/GinvLab/EikonalSolvers.jl),
version **0.15.4**, commit `376cdf332b93981712f3071dab3de2e496607e0a`, MIT license.
The original license is included with the bundled source.

The wrapper currently carries three patches affecting **two upstream files**:

| Upstream file | Change |
|---|---|
| `src/EikSolv/eikmaingrad.jl` | Optionally return receiver times and fields already calculated during the gradient solve |
| `src/EikSolv/eikmaingrad.jl` | Clear the per-source velocity-gradient buffer before reuse; fixes contamination between source contributions |
| `src/EikSolv/eikutils.jl` | Add ray termination checks and preserve both ray endpoints |

Together these edits are 51 added and 16 removed lines, including comments and
docstrings. Four upstream `*_alternative.jl` source files are omitted from the
bundle: their include statements are commented out upstream, and this wrapper
never loads them. This packaging cleanup does not change the active algorithms;
see the patch notes for the omitted filenames.
The Python interface, runtime management and Julia bridge/server are separate new
files. They are not additional edits to the upstream numerical source.
See [the patch notes](julia/patches/README.md) for exact diffs, reproduction cases,
and return-value compatibility. The known source-initialization issues above
have **not** been repaired by these patches.

Please cite the upstream method when using the solver:

- Zunino, A., Keating, S. & Fichtner, A. (2025). *A discrete adjoint method for
  deterministic and probabilistic eikonal-equation-based inversion of traveltime
  for velocity and source location*. Geophysical Journal International, 243(1),
  ggaf283. https://doi.org/10.1093/gji/ggaf283
- Zunino, A., Gebraad, L., Ghirotto, A. & Fichtner, A. (2023). *HMCLab: a framework
  for solving diverse geophysical inverse problems using the Hamiltonian Monte
  Carlo method*. Geophysical Journal International, 235(3), 2979–2991.
  https://doi.org/10.1093/gji/ggad403
