"""NumPy gravity forward operators.

This module deliberately contains no PyTorch or inversion-framework code.
It provides the physical forward operator and its adjoint.  The first
implementation is a 2-D infinite-strike rectangular-cell model; 1-D and 3-D
operators can be added here with the same ``forward``/``adjoint`` interface.
"""

import numpy as np


GRAVITATIONAL_CONSTANT = 6.67430e-11  # m^3 kg^-1 s^-2


class InfiniteStrikeGravity2D:
    """Vertical gravity anomaly for a 2-D infinite-strike density model.

    Each ``x-z`` cell is treated as a constant-density rectangular prism
    extending infinitely along the out-of-plane ``y`` direction.  The class
    implements the analytical rectangular-cell integral, not a point-mass or
    numerical-quadrature approximation.

    Parameters
    ----------
    nx, nz : int
        Number of density cells in the horizontal ``x`` and depth ``z``
        directions, respectively.
    dx, dz : float
        Cell widths in metres.
    receiver_x, receiver_z : array_like of float, shape (n_receivers,)
        Coordinates of gravity observation points in metres.  ``z`` is
        positive downwards.  For surface observations above a model whose top
        is ``z0=0``, use a negative ``receiver_z`` such as ``-1.0``.
    reference_density : float or array_like, optional
        Background density in kg/m^3.  A scalar is broadcast to all cells; an
        array must have ``nx*nz`` entries in flattened ``(z, x)`` order.
        Forward predictions are anomalies relative to this model.
    unit : {'m/s2', 'mGal'}, optional
        Unit of predicted gravity data.  The default is ``'mGal'``.
    x0, z0 : float, optional
        Coordinates in metres of the upper-left grid corner.  The default
        grid occupies ``x in [0, nx*dx]`` and ``z in [0, nz*dz]``.

    Attributes
    ----------
    kernel : numpy.ndarray, shape (n_receivers, nx*nz)
        Cached density sensitivity matrix ``K``.
    reference_density : numpy.ndarray, shape (nx*nz,)
        Flattened density model used to define anomalies.
    n_cells : int
        Number of density cells, equal to ``nx*nz``.
    n_receivers : int
        Number of gravity observation points.

    Notes
    -----
    Coordinates use ``x`` positive to the right and ``z`` positive downward;
    a positive prediction is therefore a downward gravitational acceleration.
    With density contrast ``delta_rho = rho - rho_ref``, the forward model is

    .. math::

       g = K\\,\\delta\\rho.

    For a receiver ``r`` and a cell ``j=[x_1,x_2] x [z_1,z_2]``, the kernel
    is the infinite-strike Newtonian integral

    .. math::

       K_{rj}=2G\\int_{z_1}^{z_2}\\int_{x_1}^{x_2}
       \\frac{z-z_r}{(x-x_r)^2+(z-z_r)^2}\\,dx\\,dz.

    This is a two-dimensional physical approximation: density is assumed
    invariant and infinitely extended in ``y``.  It is not equivalent to a
    finite three-dimensional body.
    """

    def __init__(self, nx, nz, dx, dz, receiver_x, receiver_z, *,
                 reference_density=0.0, unit='mGal', x0=0.0, z0=0.0):
        if nx < 1 or nz < 1 or dx <= 0.0 or dz <= 0.0:
            raise ValueError('nx, nz, dx, and dz must be positive')
        self.nx, self.nz = int(nx), int(nz)
        self.n_cells = self.nx * self.nz
        self.dx, self.dz = float(dx), float(dz)
        self.x0, self.z0 = float(x0), float(z0)

        self.receiver_x = np.asarray(receiver_x, dtype=np.float64).reshape(-1)
        self.receiver_z = np.asarray(receiver_z, dtype=np.float64).reshape(-1)
        if self.receiver_x.size == 0 or self.receiver_x.size != self.receiver_z.size:
            raise ValueError('receiver_x and receiver_z must be nonempty and have equal length')
        if not (np.all(np.isfinite(self.receiver_x)) and np.all(np.isfinite(self.receiver_z))):
            raise ValueError('receiver coordinates must be finite')
        self.n_receivers = self.receiver_x.size

        reference_density = np.asarray(reference_density, dtype=np.float64)
        if reference_density.ndim == 0:
            reference_density = np.full(self.n_cells, reference_density.item())
        else:
            reference_density = reference_density.reshape(-1)
        if reference_density.size != self.n_cells or not np.all(np.isfinite(reference_density)):
            raise ValueError('reference_density must be finite and have nx*nz entries')
        self.reference_density = reference_density.copy()

        if unit == 'm/s2':
            unit_scale = 1.0
        elif unit == 'mGal':
            unit_scale = 1.0e5
        else:
            raise ValueError("unit must be 'm/s2' or 'mGal'")
        self.unit = unit
        self.kernel = self._build_kernel(unit_scale)

    @staticmethod
    def _primitive(u, a):
        """Antiderivative of atan(u/a) with respect to ``a``.

        ``atan2`` supplies the correct quadrant.  The zero assignment treats
        the removable ``0*log(0)`` limit at a grid-cell corner.
        """
        radius2 = u*u + a*a
        value = a * np.arctan2(u, a)
        log_term = np.zeros_like(radius2, dtype=np.float64)
        valid = radius2 > 0.0
        log_term[valid] = 0.5 * u[valid] * np.log(radius2[valid])
        return value + log_term

    def _build_kernel(self, unit_scale):
        x_left = self.x0 + np.arange(self.nx) * self.dx
        z_top = self.z0 + np.arange(self.nz) * self.dz
        x_left, z_top = np.meshgrid(x_left, z_top, indexing='xy')
        x_left, z_top = x_left.reshape(-1), z_top.reshape(-1)
        x_right, z_bottom = x_left + self.dx, z_top + self.dz

        u_left = x_left[None, :] - self.receiver_x[:, None]
        u_right = x_right[None, :] - self.receiver_x[:, None]
        a_top = z_top[None, :] - self.receiver_z[:, None]
        a_bottom = z_bottom[None, :] - self.receiver_z[:, None]
        integral = (self._primitive(u_right, a_bottom)
                    - self._primitive(u_left, a_bottom)
                    - self._primitive(u_right, a_top)
                    + self._primitive(u_left, a_top))
        kernel = 2.0 * GRAVITATIONAL_CONSTANT * unit_scale * integral
        if not np.all(np.isfinite(kernel)):
            raise ValueError('receiver location produces a singular gravity kernel')
        return kernel

    def forward(self, density):
        """Predict gravity anomaly for one full density model.

        Parameters
        ----------
        density : array_like, shape (nx*nz,)
            Full density model in kg/m^3, flattened in ``(z, x)`` order.

        Returns
        -------
        numpy.ndarray, shape (n_receivers,)
            Predicted vertical gravity anomaly in :attr:`unit`.

        Raises
        ------
        ValueError
            If ``density`` has an invalid shape or contains non-finite values.
        """
        density = np.asarray(density, dtype=np.float64).reshape(-1)
        if density.size != self.n_cells or not np.all(np.isfinite(density)):
            raise ValueError('density must be finite and have nx*nz entries')
        return self.kernel @ (density - self.reference_density)

    def forward_batch(self, density):
        """Predict gravity anomalies for a batch of full density models.

        Parameters
        ----------
        density : array_like, shape (n_samples, nx*nz)
            Batch of full density models in kg/m^3.

        Returns
        -------
        numpy.ndarray, shape (n_samples, n_receivers)
            One gravity prediction per sample and receiver.
        """
        density = np.asarray(density, dtype=np.float64)
        if density.ndim != 2 or density.shape[1] != self.n_cells:
            raise ValueError('density must have shape (nsamples, nx*nz)')
        if not np.all(np.isfinite(density)):
            raise ValueError('density must contain only finite values')
        return (density - self.reference_density) @ self.kernel.T

    def sensitivity(self):
        """Return a copy of the density sensitivity/Jacobian matrix ``K``.

        ``K[r, j]`` is the vertical gravity anomaly at receiver ``r`` caused
        by a unit density contrast in cell ``j``.  A copy is returned so that
        external code cannot accidentally modify the operator's cached kernel.

        Returns
        -------
        numpy.ndarray, shape (n_receivers, nx*nz)
            The Jacobian ``dg/drho`` in units of :attr:`unit` per kg/m^3.
        """
        return self.kernel.copy()

    def adjoint(self, data_vector):
        """Apply the transpose sensitivity operator ``K.T`` to one vector.

        Parameters
        ----------
        data_vector : array_like, shape (n_receivers,)
            A data-space vector.  In a Gaussian likelihood this is normally
            the covariance-weighted residual, ``C_g^{-1}(g_pred - d_obs)``.

        Returns
        -------
        numpy.ndarray, shape (nx*nz,)
            Model-space backprojection ``K.T @ data_vector``.  This equals
            the full-density data-misfit gradient when ``data_vector`` is the
            covariance-weighted residual.
        """
        data_vector = np.asarray(data_vector, dtype=np.float64).reshape(-1)
        if data_vector.size != self.n_receivers or not np.all(np.isfinite(data_vector)):
            raise ValueError('data_vector must be finite and have one value per receiver')
        return self.kernel.T @ data_vector

    def adjoint_batch(self, data_vectors):
        """Apply ``K.T`` row-wise to a batch of data-space vectors.

        Parameters
        ----------
        data_vectors : array_like, shape (n_samples, n_receivers)
            Batch of data-space vectors, commonly weighted residuals.

        Returns
        -------
        numpy.ndarray, shape (n_samples, nx*nz)
            Batch of model-space backprojections.
        """
        data_vectors = np.asarray(data_vectors, dtype=np.float64)
        if data_vectors.ndim != 2 or data_vectors.shape[1] != self.n_receivers:
            raise ValueError('data_vectors must have shape (nsamples, n_receivers)')
        if not np.all(np.isfinite(data_vectors)):
            raise ValueError('data_vectors must contain only finite values')
        return data_vectors @ self.kernel
