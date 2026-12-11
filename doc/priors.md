# Priors in GeoPVI

`geopvi.prior.Uniform` and `Normal` define prior pdf's. Both optionally
add quadratic smoothing or isotropic total variation (TV) to describe spatial
structure. Pass the resulting object's `log_prob` method as `log_prior` to a
posterior. The examples below use batches of shape `(nsamples, ndim)`.

## Base distributions

Use `Uniform` or `Normal` for Uniform and Normal base prior distributions:

```python
import numpy as np
import torch
from geopvi.prior import Uniform, Normal
from geopvi.utils import smooth_matrix_2D, gradient_matrices

nz, nx = 4, 6
ndim = nz * nx
lower, upper = np.full(ndim, -5.), np.full(ndim, 5.)
mean, std = np.zeros(ndim), np.ones(ndim)

uniform_prior = Uniform(lower=lower, upper=upper)
normal_prior = Normal(loc=mean, std=std)
```

`Uniform.log_prob` assumes the bounds are enforced externally, for example by
the variational transformation. It does not itself reject out-of-bound models.
For input shape `(nsamples, ndim)`, it returns shape `(nsamples,)`, even without
smoothing or TV. The base-only values are identical for every model in the batch.

`Normal` with `std` uses independent Gaussian parameters. For a full covariance,
use `Normal(loc=mean, std=None, covariance=covariance)`. Exactly one of `std`,
`covariance`, `scale_tril`, or `precision` must be selected; see the class
docstring for those representations. An independent Gaussian does not itself
impose spatial smoothness.

## Quadratic smoothing

The optional `smooth_matrix=L` adds the factor

\[
\log p_{\mathrm{smooth}}(m)=-\tfrac12\|Lm\|_2^2.
\]

```python
L = smooth_matrix_2D(nx, nz, smoothx=1.0, smoothz=1.0)
smooth_prior = Normal(loc=mean, std=std, smooth_matrix=L)
```

`L` has one column per model parameter. The existing `smooth_matrix_2D` and
`smooth_matrix_3D` utilities use **second differences**, with interior stencil
`[1, -2, 1]`. Their `smoothx`, `smoothy`, and `smoothz` parameters scale the
penalty; smaller values strengthen it. They are not the first-difference
operators used by standard TV.

## Isotropic TV

TV allows sharp changes while encouraging flat regions, i.e., blocky structures. It adds

\[
\log p_{\mathrm{TV}}(m)=-\sum_i
\frac{\sqrt{\sum_a(D_a m)_i^2+\epsilon^2}-\epsilon}{b_i}.
\]

```python
# Shape and spacing follow array-axis order; flatten models in C order.
Dz, Dx = gradient_matrices((nz, nx), spacing=(2.0, 1.0))
tv_prior = Normal(loc=mean, std=std,
                  tv_operators=(Dz, Dx), tv_b=0.5, tv_epsilon=1e-5)

# The same spatial options apply to a Uniform base.
uniform_tv = Uniform(lower=lower, upper=upper,
                     tv_operators=(Dz, Dx), tv_b=0.5, tv_epsilon=1e-5)

m = torch.randn(3, ndim, dtype=torch.float64, requires_grad=True)
logp = tv_prior.log_prob(m)  # One value per sample: shape (3,).
logp.sum().backward()       # Model gradients: m.grad has shape (3, ndim).
```

The example values illustrate the API; they are not calibrated strengths.

| Argument | Meaning |
|---|---|
| `tv_operators` | One matrix per direction, each shaped `(nsite, ndim)`. Matching rows must describe the same location. Default `None` disables TV. |
| `tv_b` | Positive Laplace gradient scale, scalar or one value per site. Smaller b means stronger TV. Default 1; `np.inf` disables a site's penalty. |
| `tv_epsilon` | Default 0 gives exact TV with a zero subgradient at flat sites. Positive values give a smooth approximation, quadratic near zero. |

For isotropic TV, b is a radial scale for the gradient vector, not an
independent Laplace scale on each directional component. Choose b and epsilon
in the units of the operator output. They are fixed hyperparameters here.

`gradient_matrices(shape, spacing)` returns first-order differences divided
by the spatial spacing along each axis. Each matrix has `nsite = ndim` for a
single regular-grid field. The outward difference at the last cell along an
axis is zero; there is no periodic wrap or penalty to an exterior zero value.
The boundary cell still participates in differences from its neighbours.
The same utility supports 1D, 2D, and 3D arrays. Custom operators can instead
have `nsite != ndim`, provided their directional rows are aligned.

To normalise a field by a characteristic amplitude s, supply `D_a / s`.
The implementation sums site penalties without cell-volume factors or averaging;
reconsider b when changing units or grid resolution. For irregular masks,
construct the appropriate neighbour relationships explicitly: deleting
inactive columns alone can introduce unintended differences to zero.

## Combining options and custom priors

`smooth_matrix` and `tv_operators` are independent options. Supplying both
adds both penalties to the base log probability. TV arguments are keyword-only;
the previous weight interface has been removed (convert an old weight w to
`b=1/w`, or `b=inf` when w is zero).

For Gaussian or Uniform bases, use these integrated options. The package
retains `TotalVariation(operators, b=..., epsilon=..., base_prior=custom_prior)`
for future custom base distributions implementing `log_prob(m)`, or for
evaluating the TV factor alone. It uses the same implementation. Wrapping a
prior that already includes TV adds a second TV penalty.

## Limits and implementation reference

Spatial factors omit normalising constants, so their use assumes fixed
hyperparameters. These values are insufficient for learning b/epsilon or
comparing marginal likelihoods across different priors. 

`Smoothing` and `TVSmoothing` supply analytic first-order derivatives through custom
autograd functions; they do not support Hessians/double backward. TV is
evaluated with NumPy/SciPy on CPU, with transfers for GPU input. The base
classes and quadratic smoothing retain their own dtype/device requirements.
See [prior.py](../geopvi/prior.py) for API docstrings and analytic-gradient
formulas, and [utils.py](../geopvi/utils.py) for operator definitions.
