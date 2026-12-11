"""GeoPVI posterior: numerical tomography plus a PyTorch gradient registration."""
import torch
from torch.autograd.function import once_differentiable
from ._internal.inversion import InversionProblem


class ForwardModel(torch.autograd.Function):
    """Internal autograd adapter: save numerical loss gradients for backward.

    Users call Posterior.log_prob rather than this class. Forward evaluation
    runs outside the torch graph; backward applies its saved first derivatives.
    """
    @staticmethod
    def forward(ctx, x, posterior):
        loss, gradient, _ = posterior.evaluate(x)
        ctx.save_for_backward(torch.as_tensor(gradient,dtype=x.dtype,device=x.device))
        return torch.as_tensor(loss,dtype=x.dtype,device=x.device)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        gradient, = ctx.saved_tensors
        return grad_output[:,None]*gradient,None


class Posterior(InversionProblem):
    """GeoPVI interface for free model parameters and scalar-loss autograd.

    Fixed data, errors and baseline arrays are supplied once. Numerical work
    uses forward.BodyWaveForward; only log_prob registers a PyTorch graph.
    No Julia backend starts at construction. Coordinates are xyz in km,
    velocity is nodal km/s and times are seconds. z usually denotes depth.

    Parameters
    ----------
    data : array-like
        Observed times, shape (nsrc,nrec) for one phase, or
        (nsrc,nrec,nphase). With pairs, shape (npair,) in pair order.
        NaN marks missing data unless valid is explicitly supplied.
    config : mapping or configparser.ConfigParser / SectionProxy
        Required settings: nx, ny, nz (integer node counts >= 4) and spacing
        (positive km, dx=dy=dz). For ConfigParser use [tomo3d] or [TOMO3D].
        Optional: origin=(0,0,0) in km; phases=('P',); time_mode='travel_time';
        refine=True; refinement_factor=5; refinement_radius=3.
        In an INI section, origin/phases are comma- or whitespace-separated.
        ExtendedInterpolation is supported when enabled by the caller.
        In travel_time mode, observations are nonnegative propagation times
        and origin offsets stay zero. In arrival_offset mode, observations
        are picks minus fixed per-source reference times and prediction is
        T + origin_offsets. Projection and time conversion are caller tasks.
    src, rec : array-like, shapes (nsrc,3) and (nrec,3)
        Global source and station xyz coordinates in km. Geometry used in
        calculations must lie within the nodal model domain.
    velocity : scalar, ndarray or dict, required
        Baseline positive nodal km/s velocity. A scalar expands to
        (nx,ny,nz); an array must already have that shape. For multiple
        phases supply {'P': vp, 'S': vs}; values may be scalars or arrays.
        Dictionary keys must exactly match config phases.
    sigma : float or array-like, default 0.05
        Positive standard deviations in seconds, broadcastable to data.
        For P/S, a two-element vector follows config phase order.
    valid : bool array matching data, optional
        True selects a record; default selects non-NaN data. Selected data
        and errors must be finite, with positive sigma. At least one valid
        record is required. Values such as 0, -1 and 100 are not sentinels.
    pairs : integer array, shape (npair,3), optional
        Zero-based source/receiver/phase index triples for sparse data.
        Phase index refers to config phases; duplicate pairs are rejected.
    velocity_free : bool, bool array or dict, optional
        True selects velocity nodes to invert; default all nodes free.
        A scalar/array applies to every phase and broadcasts to the grid.
        For different phase masks, provide a dictionary with all phase keys.
    source_free : bool or bool array, optional
        Default False. A (nsrc,) mask selects whole source locations;
        (nsrc,3) selects individual xyz coordinates. Fixed entries keep src.
    origin_offsets : array-like, shape (nsrc,), optional
        Baseline source origin-time offsets in seconds, default zeros.
    origin_time_free : bool or bool array, shape (nsrc,), optional
        Default False. True selects origin offsets to invert; requires
        time_mode='arrival_offset'. At least one parameter must be free;
        an unobserved source cannot have free xyz or origin-time parameters.
    log_prior : callable, optional
        PyTorch function taking (batch,ndim) and returning (batch,).
        Added to -loss in log_prob; include any desired parameter-transform
        Jacobian explicitly in the caller's graph/prior. Default no prior.
    num_processes : int, default 1
        Number of persistent Python spawn workers when parallelism is used.
    parallel : {'auto', 'serial', 'models', 'source_groups'}, optional
        Default 'auto' if num_processes > 1, otherwise 'serial'. In auto mode,
        each evaluate/log_prob call uses one task per model when batch size
        is at least num_processes. For smaller batches, the worker budget is
        divided as evenly as possible among models, then each model's active
        sources are split into that many balanced, nonempty groups. For
        example, 5 models and 10 workers use 2 groups per model. All tasks
        share one pool; workers are not pinned to a model. Explicit 'models'
        and 'source_groups' retain their respective manual strategies.
        Applies to evaluate/log_prob; single-model solver/predict calls are
        direct evaluations. Julia remains serial inside each worker.
    source_group_size : positive int, optional
        Sources per task when splitting sources. Leave None for automatic
        balanced groups in auto mode. In explicit source_groups mode, None
        uses ceil(active_sources / num_processes) sources per task for each
        model. Ignored when using whole-model tasks or serial evaluation.

    Attributes
    ----------
    ndim : int
        Number of free scalar parameters.
    initial_model : ndarray, shape (ndim,)
        Copy of the baseline free vector. Order: free P velocity nodes,
        free S velocity nodes, free source xyz entries, free origin offsets.
        Within each block, masks are flattened in NumPy C order. Values
        are physical parameters, not logarithms or other transformations.
    gradient_modes : dict
        Automatically selected velocity/source/both/none mode for each
        phase, based on masks. Individual entries are packed after the
        requested upstream derivative blocks have been computed.

    Methods
    -------
    predict(m)
        (ndim,) model -> synthetic ndarray matching original data.shape.
    solver(m), loss_and_grad(m)
        (ndim,) model -> (synthetic, float loss, (ndim,) numerical gradient).
        Loss and gradient exclude the prior. No earlier predict is needed.
    predict_fields(m, phase='P')
        (ndim,) model -> TravelTimeFields for all sources, excluding offsets.
    evaluate(x)
        (batch,ndim) -> NumPy losses, gradients and detailed numerical results.
    log_prob(x)
        Floating torch (batch,ndim) -> differentiable torch (batch,) log values.
    close()
        Close/join the worker pool. A with block also closes the object.

    Notes
    -----
    Use log_prob for autograd. Other returned arrays are detached numerical
    outputs even when their input is a torch tensor. The loss is
    0.5*sum(((predicted-observed)/sigma)**2), with no likelihood normalization
    constant; fixed sigma is already applied and must not be applied again.
    Second derivatives are unsupported. Local gradient checks do not resolve
    known source-position discontinuities; see the README's numerical limits.
    Use an if __name__ == '__main__' guard for spawn in Python scripts.

    Examples
    --------
    >>> import numpy as np
    >>> import torch
    >>> config = dict(nx=13, ny=15, nz=11, spacing=0.5, phases=('P',))
    >>> src = np.array([[1.37, 1.23, 0.69]])
    >>> rec = np.array([[3.13, 2.21, 0.17], [2.87, 3.11, 0.31]])
    >>> observed = np.array([[0.42, 0.50]])  # illustrative data, seconds
    >>> with Posterior(observed, config, src, rec, velocity=5.0) as post:
    ...     m = post.initial_model
    ...     synthetic, loss, gradient = post.solver(m)
    ...     x = torch.tensor(m[None, :], dtype=torch.float64, requires_grad=True)
    ...     logp = post.log_prob(x)
    ...     (-logp.mean()).backward()

    For location-only inversion set velocity_free=False, source_free=True.
    For joint inversion leave velocity nodes free and set source_free=True.
    Origin-time inversion additionally needs arrival_offset mode and
    origin_time_free=True. Masks can fix active sources while relocating events.
    """
    def __init__(self, data, config=None, src=None, rec=None, *, velocity=None,
                 sigma=0.05, valid=None, pairs=None, velocity_free=None, source_free=None,
                 origin_offsets=None, origin_time_free=None, log_prior=None,
                 num_processes=1, parallel=None, source_group_size=None):
        """Store fixed inputs and prepare parameter masks; see Posterior parameters.

        Use data, config, src and rec plus a baseline velocity. This does not
        run a forward solve. The usual default inverts velocity only, with
        source positions and origin times fixed.
        """
        super().__init__(
            data, config, src, rec, velocity=velocity, sigma=sigma, valid=valid, pairs=pairs,
            velocity_free=velocity_free, source_free=source_free,
            origin_offsets=origin_offsets, origin_time_free=origin_time_free,
            num_processes=num_processes, parallel=parallel,
            source_group_size=source_group_size,
        )
        self.log_prior = log_prior

    @staticmethod
    def _numpy(x):
        if isinstance(x, torch.Tensor):
            return x.detach().to(device='cpu', dtype=torch.float64).numpy()
        return x

    def _single(self, x):
        return super()._single(self._numpy(x))

    def evaluate(self, x):
        """Evaluate numerical losses and gradients for a batch of free model vectors.

        Parameters
        ----------
        x : ndarray or torch.Tensor, shape (batch,ndim)
            Finite physical parameter vectors in initial_model order; batch >= 1.
            Torch inputs are detached and copied to CPU float64 for evaluation.

        Returns
        -------
        losses : ndarray, shape (batch,)
            Weighted least-squares losses, excluding the prior.
        gradients : ndarray, shape (batch,ndim)
            d(loss)/dx, in the same free-parameter order as x.
        results : list of BodyWaveResult
            One detailed result per model. Its data arrays are 1D, containing
            only the valid observations, in original input C order (or sparse
            pair order). Gradient blocks use full model shapes, with None for
            unrequested blocks. Single-model solver/predict instead restore
            the original data shape and missing entries.

        Notes
        -----
        Uses the configured serial/model/source-group strategy. Outputs do not
        carry autograd history. Call log_prob for PyTorch gradient registration.
        """
        return super().evaluate(self._numpy(x))

    def log_prob(self, x):
        """Return unnormalised log-posterior values with first-order torch autograd.

        Parameters
        ----------
        x : floating torch.Tensor, shape (batch,ndim)
            Finite physical parameter vectors in initial_model order. Use
            requires_grad=True when derivatives are needed. A single model
            still needs a batch dimension: m[None, :].

        Returns
        -------
        logp : torch.Tensor, shape (batch,)
            -0.5*sum(((predicted-observed)/sigma)**2) + log_prior(x), one
            value per model. Without a prior this is an unnormalised Gaussian
            log likelihood. The result retains x's dtype and device.

        Notes
        -----
        Numerical loss gradients are calculated on CPU and registered in the
        backward pass; a GPU input does not make the eikonal solver run on GPU.
        Prior derivatives follow the caller's torch graph. Do not divide by
        sigma again. Double backward/second derivatives are unsupported.
        """
        if not isinstance(x,torch.Tensor) or not x.is_floating_point():
            raise TypeError("log_prob expects a floating PyTorch tensor")
        loss = ForwardModel.apply(x,self)
        if self.log_prior is None:
            return -loss
        prior = self.log_prior(x)
        if prior.shape != loss.shape:
            raise ValueError("log_prior must return one scalar per sample")
        return -loss + prior

