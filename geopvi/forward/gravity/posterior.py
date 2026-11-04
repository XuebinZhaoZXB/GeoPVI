"""PyTorch-compatible posterior interface for gravity inversion."""

import numpy as np
import torch
from torch.autograd import Function


class _GravityForwardModel(Function):
    """Bridge a NumPy gravity likelihood into PyTorch autograd."""

    @staticmethod
    def forward(ctx, input, function):
        loss, gradient = function(input)
        gradient_tensor = torch.as_tensor(
            gradient, dtype=input.dtype, device=input.device
        )
        ctx.save_for_backward(gradient_tensor)
        return torch.as_tensor(loss, dtype=input.dtype, device=input.device)

    @staticmethod
    def backward(ctx, grad_output):
        gradient, = ctx.saved_tensors
        return grad_output[..., None] * gradient, None


class GravityPosterior:
    """Gaussian gravity-data posterior over inverted absolute density values.

    This class wraps a NumPy gravity operator with a Gaussian likelihood and
    a PyTorch-compatible ``log_prob`` interface.  Its input parameters are
    absolute densities in kg/m^3 for cells selected for inversion, matching the current
    variable-density FWI parameterization.  They are not density perturbations
    unless the caller explicitly converts a perturbation parameterization to
    absolute density before calling this class.  It deliberately contains no
    seismic/FWI logic, so it can be used for gravity-only inversion, posterior
    predictive checks, or a separate seismic--gravity joint-posterior wrapper.

    Parameters
    ----------
    data : array_like, shape (n_receivers,)
        Observed gravity anomaly in the same unit and reference-frame
        convention as ``gravity.forward``.
    gravity : InfiniteStrikeGravity2D or compatible operator
        Operator exposing ``n_cells``, ``n_receivers``, ``forward_batch`` and
        ``adjoint_batch``.  Its density reference model defines the anomaly.
    sigma : float or array_like, optional
        Standard deviation(s) of independent gravity errors, in the same unit
        as ``data``.  A scalar specifies ``C_g=sigma^2 I``; a vector of
        length ``n_receivers`` specifies diagonal covariance.  Do not provide
        this together with a non-default ``covariance``.
    covariance : array_like, shape (n_receivers, n_receivers), optional
        Symmetric positive-definite data covariance matrix ``C_g``.  It
        represents correlated errors and is factorized once by Cholesky
        decomposition.  Supply either ``covariance`` or ``sigma``.
    log_prior : callable, optional
        Function accepting a PyTorch tensor of inverted density samples and
        returning one log-prior value per sample.  It is added in
        :meth:`log_prob`.
    mask : array_like of bool, shape (nx*nz,), optional
        ``True`` selects a density parameter to be inverted.  If omitted, all
        cells are inverted.  It can, for example, exclude a fixed water layer.
    fixed_density : float or array_like, optional
        Full density model in kg/m^3 used for cells not selected for inversion.
        If omitted,
        ``gravity.reference_density`` is used.

    Attributes
    ----------
    ndim : int
        Number of density parameters to be inverted in each sample.
    data : numpy.ndarray, shape (n_receivers,)
        Observed gravity anomaly.
    mask : numpy.ndarray of bool, shape (nx*nz,)
        Inversion mask in full-grid ordering.

    Notes
    -----
    Let ``rho_a`` be the vector of inverted *absolute* density values and let
    ``P`` inject it into the full grid.  Let ``rho_f`` contain known values in
    cells not selected for inversion, and let ``Q = I - P P.T`` select those
    cells.  The full
    density model assembled internally is

    .. math::

       \\rho_{full}=P\\rho_a+Q\\rho_f.

    Since the gravity operator uses ``g = K @ (rho_full - rho_ref)``, its
    likelihood forward model is linear in the inverted absolute density:

    .. math::

       d_g=A\\rho_a+b+e,\\qquad A=KP,
       \\qquad b=K(Q\\rho_f-\\rho_{ref}),
       \\qquad e\\sim\\mathcal N(0,C_g).

    Let ``r = A @ rho_a + b - data``.  This class evaluates

    .. math::

       \\Phi_g(rho)=\\frac{1}{2}r^T C_g^{-1}r,
       \\qquad
       \\nabla_{rho}\\Phi_g=K^T C_g^{-1}r.

    :meth:`gravity` returns ``Phi_g`` and the gradient restricted to inverted
    cells.  :meth:`log_prob` returns ``-Phi_g + log_prior`` and uses a custom
    PyTorch autograd function to pass the analytical gradient to a larger
    computation graph.

    Density-perturbation alternative
    -------------------------------
    If the inversion variables are explicitly defined as density perturbations

    .. math::

       \\delta\\rho_a=\\rho_a-P^T\\rho_{ref},

    the equivalent forward model becomes

    .. math::

       d_g=A\\,\\delta\\rho_a+KQ(\\rho_f-\\rho_{ref})+e.

    This perturbation form is often clearer for gravity-only inversion.  The
    present class retains absolute density inputs so its parameter vector can
    be passed directly from the density block of the existing FWI ``[v; rho]``
    vector.  A future explicit perturbation interface should be a separate,
    clearly named parameterization rather than silently changing this one.
    """

    def __init__(self, data, gravity, sigma=1.0, covariance=None,
                 log_prior=None, mask=None, fixed_density=None):
        if not hasattr(gravity, 'n_cells') or not hasattr(gravity, 'forward_batch'):
            raise TypeError('gravity must be a gravity operator with forward_batch')
        self.gravity_operator = gravity
        self.data = np.asarray(data, dtype=np.float64).reshape(-1)
        if self.data.size != gravity.n_receivers or not np.all(np.isfinite(self.data)):
            raise ValueError('data must be finite and have one value per gravity receiver')
        self._set_noise_model(sigma, covariance)
        self.log_prior = log_prior

        if mask is None:
            mask = np.ones(gravity.n_cells, dtype=bool)
        self.mask = np.asarray(mask, dtype=bool).reshape(-1)
        if self.mask.size != gravity.n_cells:
            raise ValueError('mask must have nx*nz entries')
        self.ndim = int(np.count_nonzero(self.mask))

        if fixed_density is None:
            fixed_density = gravity.reference_density
        fixed_density = np.asarray(fixed_density, dtype=np.float64)
        if fixed_density.ndim == 0:
            fixed_density = np.full(gravity.n_cells, fixed_density.item())
        else:
            fixed_density = fixed_density.reshape(-1)
        if fixed_density.size != gravity.n_cells or not np.all(np.isfinite(fixed_density)):
            raise ValueError('fixed_density must be finite and have nx*nz entries')
        self.fixed_density = fixed_density.copy()

    def _set_noise_model(self, sigma, covariance):
        """Prepare a diagonal or full Gaussian data covariance model."""
        ndata = self.gravity_operator.n_receivers
        if covariance is None:
            sigma = np.asarray(sigma, dtype=np.float64)
            if sigma.ndim == 0:
                sigma = np.full(ndata, sigma.item())
            else:
                sigma = sigma.reshape(-1)
            if sigma.size != ndata or not np.all(np.isfinite(sigma)) or np.any(sigma <= 0.0):
                raise ValueError('sigma must be positive and scalar or have one value per receiver')
            self.sigma = sigma.copy()
            self.covariance = None
            self._inverse_variance = 1.0 / self.sigma**2
            self._covariance_cholesky = None
            return

        sigma_array = np.asarray(sigma)
        if sigma_array.ndim != 0 or float(sigma_array) != 1.0:
            raise ValueError('pass either sigma or covariance, not both')
        covariance = np.asarray(covariance, dtype=np.float64)
        if covariance.shape != (ndata, ndata) or not np.all(np.isfinite(covariance)):
            raise ValueError('covariance must be finite with shape (n_receivers, n_receivers)')
        if not np.allclose(covariance, covariance.T, rtol=1e-12, atol=1e-14):
            raise ValueError('covariance must be symmetric')
        try:
            cholesky = np.linalg.cholesky(covariance)
        except np.linalg.LinAlgError:
            raise ValueError('covariance must be positive definite')
        self.sigma = None
        self.covariance = covariance.copy()
        self._inverse_variance = None
        self._covariance_cholesky = cholesky

    def _apply_inverse_covariance(self, residual):
        """Return ``C_g^{-1} residual`` for a batch of residual rows."""
        if self._covariance_cholesky is None:
            return residual * self._inverse_variance
        # C = L L.T.  Solve twice instead of explicitly forming C^{-1}.
        intermediate = np.linalg.solve(self._covariance_cholesky, residual.T)
        return np.linalg.solve(self._covariance_cholesky.T, intermediate).T

    def _unpack(self, samples):
        full_density = np.broadcast_to(self.fixed_density, (samples.shape[0], self.gravity_operator.n_cells)).copy()
        full_density[:, self.mask] = samples
        return full_density

    def _prepare_samples(self, samples):
        """Validate a batch of inverted absolute-density samples."""
        if not isinstance(samples, np.ndarray):
            samples = samples.detach().cpu().numpy()
        samples = np.asarray(samples, dtype=np.float64)
        if samples.ndim != 2 or samples.shape[1] != self.ndim:
            raise ValueError('samples must have shape (nsamples, %d)' % self.ndim)
        if not np.all(np.isfinite(samples)):
            raise ValueError('samples must contain only finite values')
        return samples

    def forward(self, samples):
        """Predict gravity anomalies for a batch of inverted density samples.

        This method expands each active/inverted density vector into a full
        model using :attr:`mask` and :attr:`fixed_density`, then evaluates the
        gravity operator.  It returns latent, noise-free anomalies; it does
        not add observational noise.

        Parameters
        ----------
        samples : numpy.ndarray or torch.Tensor, shape (n_samples, ndim)
            Batch of inverted absolute-density samples in kg/m^3.

        Returns
        -------
        numpy.ndarray, shape (n_samples, n_receivers)
            Noise-free predicted gravity anomalies in the operator's output
            unit, relative to its ``reference_density``.
        """
        samples = self._prepare_samples(samples)
        return self.gravity_operator.forward_batch(self._unpack(samples))

    def linear_gaussian_posterior(self, prior_mean, prior_std):
        """Compute the exact gravity-only Gaussian posterior.

        This method applies when the gravity forward model is linear, the data
        error is Gaussian, and the prior for inverted *absolute* density values
        is Gaussian.
        .. math::

           d = A\\rho_a + b + e,\\quad e\\sim\\mathcal N(0,C_g),
           \\qquad
           \\rho_a\\sim\\mathcal N(\\mu_0,C_m),
           \\quad C_m=\\operatorname{diag}(s_0^2).

        ``A`` is the subset of the gravity sensitivity matrix for density cells
        selected for inversion
        and ``b`` is the fixed-cell/reference-density contribution.  The exact
        posterior is

        .. math::

           C_{post}=(A^T C_g^{-1}A+C_m^{-1})^{-1},
           \\qquad
           \\mu_{post}=C_{post}
           (A^T C_g^{-1}(d-b)+C_m^{-1}\\mu_0).

        Parameters
        ----------
        prior_mean : float or array_like, shape (ndim,)
            Mean of the inverted absolute-density Gaussian prior in kg/m^3. A
            scalar is broadcast to every active cell.
        prior_std : float or array_like, shape (ndim,)
            Standard deviation of each inverted absolute-density prior component
            in kg/m^3.  A scalar is broadcast to every inverted cell.
            Components are assumed prior-independent; use a custom Gaussian
            formulation if a non-diagonal prior covariance is required.

        Returns
        -------
        posterior_mean : numpy.ndarray, shape (ndim,)
            Exact posterior mean for density cells selected for inversion,
            in kg/m^3.
        posterior_covariance : numpy.ndarray, shape (ndim, ndim)
            Exact posterior covariance in (kg/m^3)^2.

        Notes
        -----
        The dense covariance is useful for small diagnostic problems.  Its
        storage scales as ``ndim**2`` and its Cholesky factorization as
        ``ndim**3``; it is not suitable for a realistic high-dimensional FWI
        grid.  This exact calculation applies to gravity-only inference, not
        to the nonlinear seismic-plus-gravity posterior.
        """
        prior_mean = np.asarray(prior_mean, dtype=np.float64)
        prior_std = np.asarray(prior_std, dtype=np.float64)
        if prior_mean.ndim == 0:
            prior_mean = np.full(self.ndim, prior_mean.item())
        else:
            prior_mean = prior_mean.reshape(-1)
        if prior_std.ndim == 0:
            prior_std = np.full(self.ndim, prior_std.item())
        else:
            prior_std = prior_std.reshape(-1)
        if prior_mean.size != self.ndim or not np.all(np.isfinite(prior_mean)):
            raise ValueError('prior_mean must be finite and scalar or have ndim entries')
        if (prior_std.size != self.ndim or not np.all(np.isfinite(prior_std))
                or np.any(prior_std <= 0.0)):
            raise ValueError('prior_std must be positive and scalar or have ndim entries')

        # g = A rho_active + b.  The fixed-density model supplies a convenient
        # full-grid value for cells excluded from inversion; subtract its
        # inverted-cell contribution
        # to obtain the model-independent offset b.
        active_kernel = self.gravity_operator.sensitivity()[:, self.mask]
        fixed_prediction = self.gravity_operator.forward(self.fixed_density)
        offset = fixed_prediction - active_kernel @ self.fixed_density[self.mask]
        adjusted_data = self.data - offset

        # Apply C_g^{-1} without constructing an explicit inverse.  Passing
        # A.T as a batch uses the existing diagonal/Cholesky covariance path.
        inverse_covariance_kernel = self._apply_inverse_covariance(
            active_kernel.T
        ).T
        inverse_covariance_data = self._apply_inverse_covariance(
            adjusted_data[None, :]
        )[0]
        prior_precision = 1.0 / prior_std**2
        precision = (active_kernel.T @ inverse_covariance_kernel
                     + np.diag(prior_precision))
        right_hand_side = (active_kernel.T @ inverse_covariance_data
                           + prior_precision * prior_mean)

        # Cholesky is stable for the positive-definite posterior precision.
        cholesky = np.linalg.cholesky(precision)
        posterior_mean = np.linalg.solve(
            cholesky.T, np.linalg.solve(cholesky, right_hand_side)
        )
        identity = np.eye(self.ndim)
        posterior_covariance = np.linalg.solve(
            cholesky.T, np.linalg.solve(cholesky, identity)
        )
        return posterior_mean, posterior_covariance

    def gravity(self, samples):
        """Return Gaussian gravity negative-log-likelihood and gradient.

        For residual ``r = g_pred - data``, this returns
        ``0.5*r.T @ C_g^{-1} @ r`` and ``K.T @ C_g^{-1} @ r``.  ``sigma``
        defines diagonal ``C_g``; ``covariance`` supplies a full covariance.

        Parameters
        ----------
        samples : numpy.ndarray or torch.Tensor, shape (n_samples, ndim)
            Batch of inverted *absolute* density samples in kg/m^3.  Torch
            tensors are detached and evaluated by the NumPy operator.

        Returns
        -------
        loss : numpy.ndarray, shape (n_samples,)
            Gaussian gravity negative log-likelihood without its additive
            normalization constant.
        gradient : numpy.ndarray, shape (n_samples, ndim)
            Gradient of ``loss`` with respect to each inverted absolute-density
            sample.
        """
        samples = self._prepare_samples(samples)
        prediction = self.gravity_operator.forward_batch(self._unpack(samples))
        residual = prediction - self.data
        weighted_residual = self._apply_inverse_covariance(residual)
        loss = 0.5 * np.sum(residual * weighted_residual, axis=1)
        gradient = self.gravity_operator.adjoint_batch(weighted_residual)[:, self.mask]
        return loss, gradient
        
    def log_prob(self, samples):
        """Return unnormalised log posterior for a batch of density samples.

        Parameters
        ----------
        samples : torch.Tensor, shape (n_samples, ndim)
            Inverted absolute-density samples.  The output retains the input dtype and
            device, and supports ``backward()``.

        Returns
        -------
        torch.Tensor, shape (n_samples,)
            ``-Phi_g(samples) + log_prior(samples)``.  The Gaussian
            normalization constant is omitted because it is independent of
            density.
        """
        if not torch.isfinite(samples).all():
            raise FloatingPointError('Nonfinite gravity posterior input samples')
        loss = _GravityForwardModel.apply(samples, self.gravity)
        logp = -loss
        if self.log_prior is not None:
            logp = logp + self.log_prior(samples)
        return logp
