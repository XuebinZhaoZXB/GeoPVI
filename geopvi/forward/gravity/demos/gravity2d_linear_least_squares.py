"""Linear gravity-only inversion for the 2-D infinite-strike operator.

Run from ``study/00_GeoPVI`` with:

    PYTHONPATH=. python geopvi/forward/gravity/demos/gravity2d_linear_least_squares.py

The example uses the six-receiver synthetic model discussed in the gravity
tests.  It solves for density perturbations relative to a prior model.  The
forward operator is linear, but there are fewer data than density parameters
selected for inversion
cells, so an unregularized gravity inversion is non-unique.  The recommended
solution therefore uses zero-order Tikhonov regularisation (equivalently, a
Gaussian prior on density perturbations).
"""

import numpy as np

from geopvi.forward.gravity.gravity import InfiniteStrikeGravity2D


def _as_full_model(value, n_cells, name):
    """Return a finite scalar or flattened full-grid model."""
    value = np.asarray(value, dtype=np.float64)
    if value.ndim == 0:
        value = np.full(n_cells, value.item())
    else:
        value = value.reshape(-1)
    if value.size != n_cells or not np.all(np.isfinite(value)):
        raise ValueError('%s must be finite and have n_cells entries' % name)
    return value


def solve_linear_gravity_tikhonov(operator, data, *, sigma=None,
                                  covariance=None, mask=None,
                                  fixed_density=None, prior_density=None,
                                  density_scale=300.0, alpha=1.0):
    """Solve a masked linear gravity inversion with a Gaussian prior.

    The unknown is a dimensionless perturbation of density parameters selected
    for inversion, ``q``:

    ``rho_inverted = prior_density_inverted + density_scale * q``.

    The solved objective is

    .. math::

       \frac{1}{2}\|C_g^{-1/2}(A_q q-y)\|_2^2
       +\frac{1}{2}\alpha^2\|q\|_2^2,

    where ``A_q = K_inverted * density_scale`` and ``y`` is observed gravity
    after subtraction of the fixed/prior background prediction.  ``alpha`` is
    dimensionless.  ``alpha=0`` gives the unregularized minimum-norm least-
    squares solution, which is generally non-unique for gravity data.

    Parameters
    ----------
    operator : InfiniteStrikeGravity2D
        Gravity operator defining ``K`` and its reference density.
    data : array_like, shape (n_receivers,)
        Observed gravity anomaly in the operator's output unit.
    sigma : float or array_like, optional
        Independent gravity standard deviations.  Supply this or
        ``covariance``.
    covariance : array_like, shape (n_receivers, n_receivers), optional
        Symmetric positive-definite gravity covariance matrix.
    mask : array_like of bool, shape (n_cells,), optional
        Density cells selected for inversion.  All cells are selected by
        default.
    fixed_density : float or array_like, optional
        Density values assigned to cells excluded from inversion.
    prior_density : float or array_like, optional
        Full-model density prior/starting model.  Regularisation penalizes
        departures from this model in cells selected for inversion.
    density_scale : float, optional
        Density perturbation corresponding to unit ``q``, in kg/m^3.
    alpha : float, optional
        Zero-order Tikhonov prior strength in scaled parameter space.

    Returns
    -------
    density_estimate : numpy.ndarray, shape (n_cells,)
        Full recovered density model in kg/m^3.
    diagnostics : dict
        Contains the inverted estimate, predicted data, residual, weighted data
        misfit, and the matrices used by the solve.
    """
    if density_scale <= 0.0 or alpha < 0.0:
        raise ValueError('density_scale must be positive and alpha non-negative')
    n_cells, n_data = operator.n_cells, operator.n_receivers
    data = np.asarray(data, dtype=np.float64).reshape(-1)
    if data.size != n_data or not np.all(np.isfinite(data)):
        raise ValueError('data must be finite and have n_receivers entries')

    if mask is None:
        mask = np.ones(n_cells, dtype=bool)
    mask = np.asarray(mask, dtype=bool).reshape(-1)
    if mask.size != n_cells or not np.any(mask):
        raise ValueError('mask must select at least one of n_cells entries')
    n_active = int(np.count_nonzero(mask))

    if fixed_density is None:
        fixed_density = operator.reference_density
    if prior_density is None:
        prior_density = operator.reference_density
    fixed_density = _as_full_model(fixed_density, n_cells, 'fixed_density')
    prior_density = _as_full_model(prior_density, n_cells, 'prior_density')

    # The baseline contains fixed cells plus the prior in inverted cells.
    baseline_density = fixed_density.copy()
    baseline_density[mask] = prior_density[mask]
    baseline_prediction = operator.forward(baseline_density)
    right_hand_side = data - baseline_prediction
    active_kernel = operator.sensitivity()[:, mask]
    scaled_kernel = active_kernel * density_scale

    if covariance is not None:
        if sigma is not None:
            raise ValueError('pass either sigma or covariance, not both')
        covariance = np.asarray(covariance, dtype=np.float64)
        if covariance.shape != (n_data, n_data):
            raise ValueError('covariance must have shape (n_receivers, n_receivers)')
        cholesky = np.linalg.cholesky(covariance)
        whitened_kernel = np.linalg.solve(cholesky, scaled_kernel)
        whitened_data = np.linalg.solve(cholesky, right_hand_side)
    else:
        if sigma is None:
            raise ValueError('provide sigma or covariance')
        sigma = np.asarray(sigma, dtype=np.float64)
        if sigma.ndim == 0:
            sigma = np.full(n_data, sigma.item())
        else:
            sigma = sigma.reshape(-1)
        if sigma.size != n_data or np.any(sigma <= 0.0) or not np.all(np.isfinite(sigma)):
            raise ValueError('sigma must be positive and scalar or have n_receivers entries')
        whitened_kernel = scaled_kernel / sigma[:, None]
        whitened_data = right_hand_side / sigma

    # Solve the augmented system by QR/SVD through lstsq, rather than forming
    # or inverting the potentially ill-conditioned normal-equation matrix.
    augmented_kernel = np.vstack((whitened_kernel, alpha * np.eye(n_active)))
    augmented_data = np.concatenate((whitened_data, np.zeros(n_active)))
    scaled_perturbation, _, _, _ = np.linalg.lstsq(
        augmented_kernel, augmented_data, rcond=None
    )

    density_estimate = baseline_density.copy()
    density_estimate[mask] += density_scale * scaled_perturbation
    prediction = operator.forward(density_estimate)
    residual = prediction - data
    if covariance is None:
        weighted_misfit = 0.5 * np.sum((residual / sigma)**2)
    else:
        weighted_residual = np.linalg.solve(cholesky.T, np.linalg.solve(cholesky, residual))
        weighted_misfit = 0.5 * np.dot(residual, weighted_residual)

    return density_estimate, {
        'scaled_perturbation': scaled_perturbation,
        'prediction': prediction,
        'residual': residual,
        'weighted_misfit': weighted_misfit,
        'baseline_density': baseline_density,
        'active_kernel': active_kernel,
    }


def main():
    rng = np.random.RandomState(7)
    operator = InfiniteStrikeGravity2D(
        nx=6, nz=4, dx=20.0, dz=20.0,
        receiver_x=np.linspace(10.0, 110.0, 6),
        receiver_z=np.full(6, -1.0),
        unit='mGal', reference_density=2100.0,
    )

    density_true = np.full((4, 6), 2100.0)
    density_true[1:3, 2:4] = 2300.0
    density_true = density_true.reshape(-1)
    gravity_true = operator.forward(density_true)

    sigma_g = 0.005  # mGal: approximately 5% of the peak anomaly.
    gravity_observed = gravity_true + rng.normal(0.0, sigma_g, gravity_true.shape)

    density_estimate, result = solve_linear_gravity_tikhonov(
        operator,
        gravity_observed,
        sigma=sigma_g,
        prior_density=2100.0,
        density_scale=300.0,
        alpha=1.0,
    )

    print('True gravity data [mGal]:      ', gravity_true)
    print('Observed gravity data [mGal]:  ', gravity_observed)
    print('Predicted gravity data [mGal]: ', result['prediction'])
    print('Weighted data misfit:          ', result['weighted_misfit'])
    print('True density [kg/m^3]:')
    print(density_true.reshape(operator.nz, operator.nx))
    print('Recovered density [kg/m^3]:')
    print(density_estimate.reshape(operator.nz, operator.nx))


if __name__ == '__main__':
    main()
