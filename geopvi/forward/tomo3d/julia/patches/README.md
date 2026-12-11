# Local EikonalSolvers.jl patches

Baseline: https://github.com/GinvLab/EikonalSolvers.jl,
commit `376cdf332b93981712f3071dab3de2e496607e0a`, version 0.15.4, MIT license.
The bundled source retains the original license. The pristine snapshot remains at
`study/07_tomo3d/eikonal_julia/vendor/EikonalSolvers.jl-376cdf332b93981712f3071dab3de2e496607e0a`.

Only **two retained upstream source files** have code edits. Their diff against that snapshot is
**51 added lines, 16 removed lines**, including comments/docstrings:

| File | Added | Removed |
|---|---:|---:|
| `src/EikSolv/eikmaingrad.jl` | 39 | 7 |
| `src/EikSolv/eikutils.jl` | 12 | 9 |

Apply the three patches in filename order with `patch -p1`. Exact replay against
the original snapshot is checked by the study's
`eikonal_julia/validation/verify_wrapper_patches.py`; machine-readable scope is in
`provenance.json`. The Python/Julia bridge is new wrapper code, separate from these
upstream changes. No shared Julia package cache is edited.

## 0001: optional gradient outputs

Functions: `eikgradient`, `calcgradsomesrc`, `calcgrads_singlesrc!`.

`eikgradient(...; returnpicks=false, returntt=false)` keeps the old return tuple by
default. If either option is true, it appends two slots `(picks, fields)` to the
normal result, using `nothing` for the disabled slot. The serial group routine
collects the predictions already used in the residual and optionally copies each
coarse-grid field before its work buffer is reused. No additional Eikonal solve
or receiver projection is performed. The FMM and adjoint equations are unchanged.

The new outputs currently require `parallelkind=:serial`; other modes fail with
ArgumentError if either option is requested. Their original no-option entry paths
are left as before. This limitation is explicit because Python handles parallelism
for GeoPVI. We do not claim to have repaired or validated Julia's distributed branch.

## 0002: ray endpoint and termination handling

Functions: `tracerays`, `tracerays_singlesrc`.

- Add `maxsteps=100000` and reject nonpositive/nonfinite step lengths.
- Detect invalid/zero gradients and a clamped step that makes no progress.
- Start with a small path buffer instead of one million rows; grow as needed.
- Append the source endpoint instead of replacing the last path point. The original
  code replaces the only point for a receiver closer than the stopping threshold,
  thereby losing that receiver endpoint altogether.

The cubic interpolation, gradient step direction, domain clamping and near-source
stopping threshold remain upstream's. The wrapper reverses the returned path to
source→receiver order and converts per-ray failures into explicit statuses.
Appending the source intentionally changes the final segment and point count.
It does not change any computed travel time or inversion gradient.

## 0003: clear per-source velocity gradient buffer

Function: `calcgradsomesrc`. This is a **numerical correctness fix**, not an output
extension. The reused `gradvel1` buffer was initialized only before the source loop.
The single-source routine assigns non-source-region entries but adds source-region
terms with `+=`. A new source therefore could inherit the previous source's gradient
at some of its source-region nodes. `fill!(gradvel1, 0.0)` before each source's
gradient evaluation prevents this contamination.

Reproduction uses a 13×15×11 grid, h=0.5 km, smooth heterogeneous velocity, two
off-grid sources with unequal receiver counts, no gradient smoothing and source
refinement enabled. In the pristine upstream version:

```text
max(abs(multisource_velocity_gradient - sum(single_source_gradients)))
= 0.03377220997806967
```

The same mismatch occurred with only the optional-output patch. After clearing
the buffer, that difference is zero for this case. Mixed velocity/source directional
FD errors for steps 1e-3, 1e-4, 1e-5 change from approximately
`[0.0930943, 0.0930437, 0.0930432]` to
`[5.63e-5, 5.61e-7, 2.62e-8]`.

Single-source gradients and loss agree with the pristine upstream result at the
tested tolerances. Multisource velocity gradients intentionally differ from the
previous incorrect result. This does not repair the separate source-coordinate
discontinuities documented in the original validation report.

## Reproduction and validation

From the study directory after `source tomo3d_env.sh`, submit:

```bash
sbatch --parsable eikonal_julia/validation/wrapper.slurm \
  eikonal_julia/validation/wrapper_numeric.py upstream_patch multisource mixed_gradient
```

`upstream_patch` loads the untouched source in an independent Julia module,
reproduces the defect, compares single-source results, verifies old/new return
compatibility and checks that `loss_and_grad` makes zero extra Python predict calls.
Other checks cover selected travel-time sensitivities, receiver derivatives, VJP,
ray endpoints/lengths/guards, P/S and origin offsets, source-group versus model
parallelism, custom autograd, and a small GeoPVI variational run.

These are suitable independent topics for upstream issues/PRs. No issue or PR has
been submitted automatically. The finite-difference results are local tests, not
a claim of global differentiability or all-model ray accuracy.


## Omitted inactive source files

The bundle excludes these upstream files under `src/EikSolv/`:

- `eikonalforward2D_alternative.jl`
- `eikonalforward3D_alternative.jl`
- `eikonalgradient2D_alternative.jl`
- `eikonalgradient3D_alternative.jl`

Their include statements are commented out in upstream `EikonalSolvers.jl`.
They are not used by the current wrapper. The original versions remain in the
pristine study snapshot and at the upstream commit above. The +51/-16 line
counts describe edits to retained files, not these packaging omissions. Patch
replay verifies the retained source files; `provenance.json` records the omissions
separately. Active 2D, spherical and HMC files remain because the upstream module
loads them even when the Python interface only uses 3D Cartesian calculations.
