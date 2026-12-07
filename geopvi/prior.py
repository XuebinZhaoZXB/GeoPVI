"""Prior distributions and optional spatial factors; see doc/priors.md for usage."""

import numpy as np
import torch
from torch.autograd import Function
from torch.autograd.function import once_differentiable
import scipy
import scipy.sparse as sparse
import scipy.sparse.linalg as linalg


class LogNormal(Function):
    @staticmethod
    def forward(ctx, input, mu, L):
        '''
        Estimate log-probability of normal distribution given a lower triangular matrix L
        input: input tensor (nsampls * ndim)
        mu: mean of Gaussian distribution
        L: a lower triangular matrix with cov = L@LT
        grad: gradient of logp w.r.t. input (nsamples * ndim)
        '''
        diag = L.diagonal()
        tmp = input.detach().numpy().T - mu[:,None]
        epsilons = linalg.spsolve_triangular(L.tocsr(), tmp, lower = True)
        logp = - np.log(diag).sum().repeat(input.shape[0]) - 0.5 * (epsilons**2).sum(axis = 0)
        grad = linalg.spsolve_triangular(L.T.tocsr(), -epsilons, lower = False)
        ctx.save_for_backward(input, torch.tensor(grad.T))
        return torch.tensor(logp)

    @staticmethod
    def backward(ctx, grad_output):
        '''
        this function returns the gradient w.r.t the input tensor in the forward function
        therefore, the return shape should be the same as the shape of input tensor
        '''
        input, grad = ctx.saved_tensors
        grad_input = (grad_output[...,None] * grad)
        return grad_input, None, None


class Smoothing(Function):
    """Quadratic log factor -0.5*||L m||**2 with gradient -L.T @ L @ m.

    NumPy/SciPy evaluates the value and gradient for CPU model batches;
    backward supplies the saved analytic gradient. First derivatives only.
    """

    @staticmethod
    def forward(ctx, input, smooth_matrix):
        '''
        Apply smooth matrix on model input
        input: input tensor (nsampls * ndim)
        smooth_matrix: a smooth matrix that performs spatial smooth
        grad: gradient of logp w.r.t. input (nsamples * ndim)
        '''
        tmp = smooth_matrix * input.detach().numpy().T
        logp = -0.5 * (tmp**2).sum(axis = 0)
        grad = (-smooth_matrix.transpose() * tmp).T
        ctx.save_for_backward(input, torch.tensor(grad))
        return torch.tensor(logp)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        '''
        this function returns the gradient w.r.t the input tensor in the forward function
        therefore, the return shape should be the same as the shape of input tensor
        '''
        input, grad = ctx.saved_tensors
        grad_input = (grad_output[...,None] * grad)
        return grad_input, None


class TVSmoothing(Function):
    """Isotropic TV factor with an analytic gradient, like Smoothing above.

    For each direction a, set g_a = D_a m and
        r_i = sqrt(sum_a g_a[i]**2 + epsilon**2).
    Then
        logp = -sum_i (r_i - epsilon) / b[i]
        grad = -sum_a D_a.T @ (g_a / (b * r)).

    At r=0 (exact TV on a flat site), use a zero subgradient. NumPy/SciPy
    evaluate the value and gradient on CPU; backward inserts the saved
    gradient into PyTorch's graph. This supports first derivatives only.
    """

    @staticmethod
    def forward(ctx, input, operators, b, epsilon):
        if not isinstance(input, torch.Tensor) or not input.is_floating_point():
            raise TypeError('x must be a floating PyTorch tensor')
        ndim = operators[0].shape[1]
        if input.ndim < 1 or input.shape[-1] != ndim:
            raise ValueError('x must have shape (..., {})'.format(ndim))
        # Put samples in columns, as in Smoothing.forward.
        models = input.detach().to(device='cpu', dtype=torch.float64).numpy()
        models = models.reshape(-1, input.shape[-1]).T

        # Directional differences and their common magnitude at each site.
        differences = [D.dot(models) for D in operators]
        squared_magnitude = np.zeros_like(differences[0])
        for difference in differences:
            squared_magnitude += difference ** 2
        magnitude = np.sqrt(squared_magnitude + epsilon ** 2)

        # One log-prior value per sample.
        logp = -((magnitude - epsilon) / b[:, None]).sum(axis=0)

        # Analytic gradient with respect to the model samples.
        grad = np.zeros_like(models)
        for D, difference in zip(operators, differences):
            direction = np.divide(difference, magnitude,
                                  out=np.zeros_like(difference), where=magnitude > 0)
            grad -= D.T.dot(direction / b[:, None])

        grad = torch.as_tensor(grad.T.reshape(input.shape), dtype=input.dtype, device=input.device)
        ctx.save_for_backward(grad)
        return torch.as_tensor(logp.reshape(input.shape[:-1]), dtype=input.dtype, device=input.device)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        # Chain rule, just as in Smoothing.backward.
        grad, = ctx.saved_tensors
        grad_input = grad_output[..., None] * grad
        return grad_input, None, None, None


def _prepare_tv(operators, b, epsilon):
    """Validate fixed Laplace scales and prepare sparse TV operators."""
    b = np.asarray(b, dtype=np.float64)
    if operators is None:
        return None, b, epsilon  # TV disabled; preserve the base prior.
    operators = tuple(sparse.csr_matrix(op, dtype=np.float64, copy=True) for op in operators)
    if not operators:
        raise ValueError('operators must contain at least one directional matrix')
    shape = operators[0].shape
    if min(shape) < 1 or any(op.shape != shape for op in operators):
        raise ValueError('operators must have the same nonempty (nsite, ndim) shape')
    for op in operators:
        op.sum_duplicates()
        if not np.all(np.isfinite(op.data)):
            raise ValueError('operators must contain finite values')
    nsite = shape[0]
    if b.ndim == 0:
        b = np.full(nsite, b.item())
    if b.shape != (nsite,) or np.any(np.isnan(b)) or np.any(b <= 0):
        raise ValueError('b must be positive and scalar or shape (nsite,); +inf disables a site')
    if not np.isscalar(epsilon) or not np.isfinite(epsilon) or epsilon < 0:
        raise ValueError('epsilon must be a finite nonnegative scalar')
    return operators, b.copy(), float(epsilon)


class Uniform():
    '''
    A class that defines Uniform prior distribution used for inversion
    '''
    def __init__(self, lower = np.array([0.]), upper = np.array([1.]), smooth_matrix = None, *,
                 tv_operators = None, tv_b = 1.0, tv_epsilon = 0.0):
        '''
        lower (numpy array): lower bound of the Uniform distribution 
        upper (numpy array): upper bound of the Uniform distribution
        smooth_matrix (scipy sparse): smooth matrix applied on model samples, used to define smooth prior pdf
        tv_operators (sequence of matrices, optional): first differences per direction,
            each with shape (nsite, ndim) and matching rows at the same locations
        tv_b (scalar or nsite array): positive Laplace gradient scale b (default 1).
            Smaller b gives stronger TV. +inf disables that site's penalty.
        tv_epsilon (float): 0 for exact TV; positive for a smooth approximation
        Smoothing and TV are additive if both are supplied. Their normalising
        constants are omitted for fixed hyperparameters. Bounds must still be
        enforced externally. TV uses the first-derivative-only TVSmoothing.
        '''
        if np.isscalar(upper):
            upper = np.array([upper])
        if np.isscalar(lower):
            lower = np.array([lower])
        self.lower = torch.from_numpy(lower)
        self.upper = torch.from_numpy(upper)
        # self.dim = lower.size
        self.smooth_matrix = smooth_matrix
        self.tv_operators, self.tv_b, self.tv_epsilon = _prepare_tv(
            tv_operators, tv_b, tv_epsilon)

    def log_prob(self, x):
        '''
        Return one log probability per model in x, shaped (nsamples, ndim).

        The base uniform density is constant within the externally enforced
        bounds, but is returned as a vector of shape (nsamples,), even when
        no smoothing or TV factor is enabled.
        '''
        logp = - torch.log(self.upper - self.lower).sum(axis = -1)
        logp = logp.expand(x.shape[:-1])

        if self.smooth_matrix is not None:
            logp_smooth = Smoothing.apply(x, self.smooth_matrix)
            logp = logp + logp_smooth
        if self.tv_operators is not None:
            logp_tv = TVSmoothing.apply(x, self.tv_operators, self.tv_b, self.tv_epsilon)
            logp = logp + logp_tv
        return logp


class Normal():
    '''
    A class that defines Normal prior distribution used for inversion, 
    parametrised by a mean vector and a covariance matrix
    '''
    def __init__(self, loc = np.array([0.]), std = np.array([1.]), covariance = None, scale_tril = None,
                    precision = None, inverse = False, smooth_matrix = None, *,
                    tv_operators = None, tv_b = 1.0, tv_epsilon = 0.0):
        '''
        loc (numpy array): mean vector
        std (numpy array): standard deviation - ignore parameter correlations (diagonal Gaussian)
        covariance (numpy array): covariance matrix
        scale_tril (numpy array): L - scale lower triangular matrix (cov = L * L.T)
        precision (numpy array): precision matrix
        inverse (Bool): calculate inverse of covariance/scale_tril, so that log_prob can be evaluated easily
        smooth_matrix (scipy sparse): smooth matrix applied on model samples, used to define smooth prior pdf
        tv_operators (sequence of matrices, optional): first differences per direction,
            each with shape (nsite, ndim) and matching rows at the same locations
        tv_b (scalar or nsite array): positive Laplace gradient scale b (default 1).
            Smaller b gives stronger TV. +inf disables that site's penalty.
        tv_epsilon (float): 0 for exact TV; positive for a smooth approximation
        Smoothing and TV are additive if both are supplied. Their normalising
        constants are omitted for fixed hyperparameters. TV uses the
        first-derivative-only TVSmoothing.
        Note: only one of std, covariance or precision or scale_tril can be specified
        '''
        self.loc = torch.from_numpy(loc)
        self.dim = loc.size
        self.inverse = inverse
        # check which option is provided as the second parameter of the Normal distribution
        if (covariance is not None) + (scale_tril is not None) + (precision is not None) + (std is not None) != 1:
            raise ValueError("Exactly one of std, covariance or precision or scale_tril may be specified.")
        if std is not None:
            self.param2 = std
            self.param2_type = 'std'
        elif covariance is not None:
            # if covariance matrix is provided, covert covariance matrix to either scale_tril or precision
            # so that log-probability value can be calculated easily
            self.param2 = np.linalg.cholesky(covariance)
            self.param2_type = 'scale_tril'
        elif scale_tril is not None:
            self.param2 = scale_tril
            self.param2_type = 'scale_tril'
        else:
            self.param2 = precision
            self.param2_type = 'precision'
            # If precision matrix is provided, logdet_cov is not easy to calculate, thus simply ignored
            self.logdet_cov = None  
        if self.param2_type == 'scale_tril' and inverse is True:
            diag = np.diagonal(self.param2)
            self.logdet_cov = np.log(diag).sum() * 2
            self.param2 = scipy.linalg.solve_triangular(self.param2, np.eye(self.dim), lower = True)
            self.param2 = self.param2.T @ self.param2
            self.param2_type = 'precision'
        self.param2 = torch.from_numpy(self.param2)

        self.smooth_matrix = smooth_matrix
        self.tv_operators, self.tv_b, self.tv_epsilon = _prepare_tv(
            tv_operators, tv_b, tv_epsilon)

    def log_prob(self, x):
        '''
        Compute log probability using PyTorch, such that the result can be back propagated
        '''
        x_minus_loc = x- self.loc
        if self.param2_type == 'std':
            logp = - 0.5 * torch.sum((x_minus_loc / self.param2)**2, axis = 1) \
                    - torch.log(self.param2).sum() - 0.5 * self.dim * np.log(2*np.pi)
        elif self.param2_type == 'precision':
            logp = - 0.5 * (torch.tensordot(x_minus_loc, self.param2, dims = 1) * x_minus_loc).sum(axis = -1) \
                    - 0.5 * self.logdet_cov - 0.5 * self.dim * np.log(2*np.pi) 
        elif self.param2_type == 'scale_tril':
            # For newer Pytorch version, torch.triangular_solve is deprecated 
            # thus use torch.linalg.solve_triangular()
            # epsilons = torch.linalg.solve_triangular(self.param2, x_minus_loc.T, upper = False).T
            epsilons = torch.triangular_solve(x_minus_loc.T, self.param2, upper = False)[0].T
            logp = - 0.5 * torch.sum(epsilons**2, axis = 1) \
                    - torch.log(self.param2.diagonal()).sum() - 0.5 * self.dim * np.log(2*np.pi)
            # logp = LogNormal.apply(x, self.loc.numpy(), self.param2)

        if self.smooth_matrix is not None:
            logp_smooth = Smoothing.apply(x, self.smooth_matrix)
            logp = logp + logp_smooth
        if self.tv_operators is not None:
            logp_tv = TVSmoothing.apply(x, self.tv_operators, self.tv_b, self.tv_epsilon)
            logp = logp + logp_tv
        return logp

class TotalVariation():
    """General isotropic total-variation log-prior factor for blocky models.
    This defines a radial Laplace-like factor on the spatial gradient Dm.

    Gaussian (Normal) and Uniform priors already implement TV through their
    tv_operators/tv_b/tv_epsilon options. Use those options for these bases;
    It is retained for future use with custom base distributions, or to evaluate a TV factor
    separately. All interfaces share the same TVSmoothing implementation.
    Wrapping a prior that already includes TV would add another TV penalty.

    For fixed directional operators D_a, this evaluates

        log p(x) = log p_base(x)
                   - sum_i (sqrt(sum_a (D_a x)_i**2 + epsilon**2) - epsilon) / b_i.

    Parameters
    ----------
    operators : sequence of scipy sparse matrices or 2D arrays
        One matrix per spatial direction, all with shape (nsite, ndim).
        Row i MUST represent the same location in every direction. Operators
        can describe any dimension, mesh, or linear transformation. For a
        regular grid use ``geopvi.utils.gradient_matrices``. The legacy
        ``smooth_matrix_2D/3D`` uses second differences, not standard TV.
    b : positive float or array of shape (nsite,), default 1
        Laplace-like gradient scale: smaller b gives stronger TV. +inf is a
        convention disabling a site, not a proper finite Laplace scale.
        There is no implicit averaging or cell-volume scaling.
    epsilon : nonnegative float, default 0
        Zero gives exact TV with the zero subgradient chosen at zero gradient.
        Positive values give a differentiable approximation, locally quadratic
        near zero. Units match the output of the directional operators.
    base_prior : object with log_prob(x), optional
        Additional amplitude/background prior, e.g. a future custom prior. It is
        evaluated on the original x, not its spatial differences. Its support
        and device/batch compatibility remain the caller's responsibility.

    Notes
    -----
    ``log_prob`` accepts floating PyTorch tensors of shape (..., ndim) and
    returns one value per model with the input dtype and device. TVSmoothing
    evaluates the factor and its analytic gradient using NumPy/SciPy on CPU,
    then supplies the gradient to PyTorch, as in the existing Smoothing class.
    GPU inputs incur CPU transfers. Only first derivatives are supported;
    Hessians/double backward through the TV factor are not supported.

    This is an UNNORMALISED density for FIXED hyperparameters. TV alone leaves
    the constant mode unconstrained and is generally improper. Supply bounds,
    an anchor, or a proper base prior. Normalising constants cannot be ignored
    when learning b/epsilon or comparing model evidence.

    Multiple physical fields need not share gradient magnitudes: put each
    field in a separate block of every directional operator and use separate
    row scales b. This yields a sum of independent field TV penalties rather
    than a vectorial TV coupling between fields.
    """

    def __init__(self, operators, *, b=1.0, epsilon=0.0, base_prior=None):
        if operators is None:
            raise ValueError('operators must contain at least one directional matrix')
        self.operators, self.b, self.epsilon = _prepare_tv(operators, b, epsilon)
        self.nsite, self.ndim = self.operators[0].shape
        if base_prior is not None and not callable(getattr(base_prior, 'log_prob', None)):
            raise TypeError('base_prior must provide log_prob(x)')
        self.base_prior = base_prior

    def log_prob(self, x):
        """Add the TV factor to the base distribution, like a smoothed prior."""
        if not isinstance(x, torch.Tensor) or not x.is_floating_point():
            raise TypeError('x must be a floating PyTorch tensor')
        if x.ndim < 1 or x.shape[-1] != self.ndim:
            raise ValueError('x must have shape (..., {})'.format(self.ndim))

        logp = 0.0
        if self.base_prior is not None:
            logp = self.base_prior.log_prob(x)
        logp_tv = TVSmoothing.apply(x, self.operators, self.b, self.epsilon)
        return logp + logp_tv


class User_defined_prior():
    '''
    A class that defines user-defined prior distribution used for inversion
    '''
    def __init__(self):
        pass

    def log_prob(self, x):
        '''
        Calculate log prior probability value for samples x
        The results should be back-propagated by PyTorch auto-grad engine.
        For example:
            logp = log_prob_of_prior_samples(x)
        '''
        pass
        return logp
