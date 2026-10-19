import torch
import numpy as np


def real_2_const(x, lower = None, upper = None):
    if lower is not None:
        lower = torch.as_tensor(lower, dtype=x.dtype, device=x.device)
    if upper is not None:
        upper = torch.as_tensor(upper, dtype=x.dtype, device=x.device)

    if lower is None and upper is None:
        z = x
        log_det = 0
    elif lower is not None and upper is None:
        z = lower + torch.exp(x)
        log_det = x.sum(axis = -1)
    elif lower is None and upper is not None:
        z = upper - torch.exp(x)
        log_det = x.sum(axis = -1)
    else:    
        z = lower + (upper - lower) / (1 + torch.exp(-x))
        log_det = (torch.log(upper - lower) - x - 2 * torch.log(1 + torch.exp(-x))).sum(axis = -1)
    return z, log_det
    
def const_2_real(x, lower = None, upper = None):
    if lower is not None:
        lower = torch.as_tensor(lower, dtype=x.dtype, device=x.device)
    if upper is not None:
        upper = torch.as_tensor(upper, dtype=x.dtype, device=x.device)

    if lower is None and upper is None:
        z = x
        log_det = 0
    elif lower is not None and upper is None:
        z = torch.log(x - lower)
        log_det = torch.log(1 / (x - lower)).sum(axis = -1)
    elif lower is None and upper is not None:
        z = torch.log(upper - x)
        log_det = torch.log(1 / (upper - x)).sum(axis = -1)
    else:
        z = torch.log(x - lower) - torch.log(upper - x)
        log_det = torch.log(1 / (x - lower) + 1 / (upper - x)).sum(axis = -1)
    return z, log_det


class GaussianComponent():
    '''
    Define a Gaussian component distribution for Stein Mixture Variational Inference (SMVI)
    '''
    def __init__(self, dim, kernel = 'diagonal', mask = None, base = 'Normal', std_type = 1,
                        constrained = False, lower = None, upper = None):
        '''
        Input:
            dim: dimension of the model parameter space
            kernel: type of covariance matrix for Gaussian component, including 'fullrank', 'structured' and 'diagonal'
                    'fullrank': full rank covariance matrix, with no structure constraint
                    'diagonal': diagonal covariance matrix
                    'structured': a sparse lower-triangular Cholesky factor
                        specified by ``mask={'rows': ..., 'cols': ...}``.
            mask: for a structured kernel, the same modern sparse-pattern
                dictionary accepted by ``geopvi.nfvi.flows.Linear``: it must
                contain ``rows`` and ``cols`` arrays. ``rows[k], cols[k]``
                identifies one trainable entry L[rows[k], cols[k]].  Extra
                metadata fields are allowed and ignored.
            base: base distribution for reparameterisation, either standard normal N(0,1) or Uniform U(0,1)
            constrained: whether to apply constraints on the model parameters by transforming the unconstrained real space to a constrained space defined by lower and upper bounds
            lower: lower bound for constrained parameters, can be a scalar or a vector with shape (dim,)
            upper: upper bound for constrained parameters, can be a scalar or a vector with shape (dim,)
        '''
        self.dim = dim
        self.kernel = kernel
        self.std_type = std_type
        if base == 'Uniform' or base == 'Normal':
            self.base = base
        else:
            raise NotImplementedError("Base distribution provided not currently supported")

        self.constrained = constrained
        if constrained:
            if lower is None and upper is None:
                raise ValueError('Constrained Gaussian component, at least one of the lower and upper bounds should not be None!')
            if upper is None:
                self.upper = None
            else:
                if np.isscalar(upper):
                    upper = np.full((dim,), upper)
                self.upper = torch.from_numpy(upper)
            if lower is None:
                self.lower = None
            else:
                if np.isscalar(lower):
                    lower = np.full((dim,), lower)
                self.lower = torch.from_numpy(lower)
        if kernel == 'structured':
            if not isinstance(mask, dict) or 'rows' not in mask or 'cols' not in mask:
                raise ValueError("A structured Gaussian component requires mask={'rows': ..., 'cols': ...}")
            self.edge_rows = np.asarray(mask['rows'], dtype=np.int64).reshape(-1)
            self.edge_cols = np.asarray(mask['cols'], dtype=np.int64).reshape(-1)
            if self.edge_rows.size != self.edge_cols.size:
                raise ValueError('Structured Cholesky rows and cols must have the same length')
            if self.edge_rows.size == 0:
                raise ValueError('Structured Cholesky pattern must contain at least one off-diagonal entry')
            if (np.any(self.edge_rows < 0) or np.any(self.edge_rows >= dim)
                    or np.any(self.edge_cols < 0) or np.any(self.edge_cols >= dim)
                    or np.any(self.edge_cols >= self.edge_rows)):
                raise ValueError('Structured Cholesky edges must satisfy 0 <= col < row < dim')
            if np.unique(np.stack((self.edge_rows, self.edge_cols), axis=1), axis=0).shape[0] != self.edge_rows.size:
                raise ValueError('Structured Cholesky edges must not be duplicated')
            # A one-to-one target pattern can avoid scatter/index_add during
            # sampling.  This is a structural property of the edge list, not
            # of any particular inverse problem.
            self._unique_edge_targets = np.unique(self.edge_rows).size == self.edge_rows.size
            self._solve_levels = self._build_solve_levels()

    @property
    def num_parameters(self):
        """Number of trainable parameters in one Gaussian component."""
        if self.kernel == 'structured':
            return 2 * self.dim + self.edge_rows.size
        return 2 * self.dim

    def _stds(self, param):
        """Return the positive Cholesky diagonal, without a sample axis."""
        raw_stds = param[:, self.dim : 2*self.dim]
        if self.std_type == 1:
            return torch.log(torch.exp(raw_stds) + 1)
        if self.std_type == 2:
            return torch.exp(raw_stds)
        raise ValueError('std_type must be 1 (softplus) or 2 (exponential)')

    def _build_solve_levels(self):
        """Group a sparse triangular graph into independent solve levels."""
        parents = [[] for _ in range(self.dim)]
        for edge, row in enumerate(self.edge_rows):
            parents[row].append(self.edge_cols[edge])
        levels = np.zeros(self.dim, dtype=np.int64)
        for row, row_parents in enumerate(parents):
            if row_parents:
                levels[row] = 1 + max(levels[col] for col in row_parents)
        solve_levels = []
        for level in range(1, levels.max() + 1):
            row_group = np.flatnonzero(levels == level)
            edge_group = np.flatnonzero(levels[self.edge_rows] == level)
            # ``local_rows`` maps each edge target into row_group.  It lets
            # forward substitution accumulate only the R active target rows,
            # rather than allocating a full D-coordinate temporary tensor.
            local_rows = np.searchsorted(row_group, self.edge_rows[edge_group])
            # Sort edges by their local target.  When each target has exactly
            # one parent, this makes local_rows == [0, ..., R-1], enabling a
            # scatter-free vectorized solve for that level.
            edge_order = np.argsort(local_rows, kind='stable')
            edge_group = edge_group[edge_order]
            local_rows = local_rows[edge_order]
            single_parent = edge_group.size == row_group.size
            solve_levels.append((row_group, edge_group, local_rows, single_parent))
        return tuple(solve_levels)

    def _structured_log_prob(self, param, x, density_in_constrained_space, chunks=None):
        """Sample and evaluate a mixture with a sparse Cholesky factor.

        This routine only operates on an abstract lower-triangular edge list;
        it has no knowledge of the inverse problem or the meaning/order of
        model parameters.  The Mahalanobis term is obtained by sparse forward
        substitution, never by forming a covariance matrix or its inverse.
        """
        # param: (M, 2D + K); x: (M, S, D), where M is the number of
        # components, S is the Monte Carlo samples per component, D is dimension, and
        # K is the number of supplied sparse off-diagonal Cholesky entries.
        n_components = param.shape[0]
        if param.ndim != 2 or param.shape[1] != self.num_parameters:
            raise ValueError(
                f'structured kernel expects parameter shape (ncomponent, {self.num_parameters}), '
                f'got {tuple(param.shape)}'
            )

        if self.base == 'Uniform':
            x, _ = const_2_real(x, lower = 0, upper = 1)

        means = param[:, :self.dim]                 # (M, D)
        diagonal = self._stds(param)                # (M, D)
        non_diag = param[:, 2 * self.dim:]          # (M, K)
        rows = torch.as_tensor(self.edge_rows, dtype=torch.long, device=param.device)  # (K,)
        cols = torch.as_tensor(self.edge_cols, dtype=torch.long, device=param.device)  # (K,)

        # z = mu + L epsilon.  If every target has one parent, functional
        # index_copy avoids the considerably slower CPU scatter/index_add.
        samples = means[:, None, :] + x * diagonal[:, None, :]  # (M, S, D)
        offdiag_values = non_diag[:, None, :] * x[:, :, cols]  # (M, S, K)
        if self._unique_edge_targets:
            samples = samples.index_copy(-1, rows, samples[:, :, rows] + offdiag_values)  # (M, S, D)
        else:
            samples = samples + torch.zeros_like(x).index_add(-1, rows, offdiag_values)    # (M, S, D)

        # Evaluating q(z_i) requires all components j.  By default this is a
        # full component batch; pass a positive ``chunks`` value explicitly
        # to reduce the temporary-memory footprint.  The component axis is
        # dimension 1 below, while dimension 0 indexes sample source.
        chunk_size = n_components if chunks is None else int(chunks)
        if chunk_size < 1:
            raise ValueError('chunks must be a positive integer')
        log_terms = []
        constant = -0.5 * self.dim * np.log(2 * np.pi)
        for start in range(0, n_components, chunk_size):
            stop = min(start + chunk_size, n_components)
            n_eval = stop - start
            # Axis order below is (source component i, evaluated component j,
            # Monte-Carlo sample s, model coordinate d).
            delta = samples[:, None, :, :] - means[None, start:stop, None, :]  # (M, n_eval, S, D)
            y = delta / diagonal[None, start:stop, None, :]                    # (M, n_eval, S, D)
            if self.base == 'Normal':
                # Start with the diagonal solve, then replace only the rows
                # affected by each sparse level below.
                quadratic = y.square().sum(dim = -1)                           # (M, n_eval, S)
            # Solve L y = delta level by level.  At a given level all rows
            # depend only on values from earlier levels and are independent.
            n_levels = len(self._solve_levels)
            for level_index, (row_group_np, edge_group_np, local_rows_np, single_parent) in enumerate(self._solve_levels):
                row_group = torch.as_tensor(row_group_np, dtype=torch.long, device=param.device)  # (R,)
                edge_group = torch.as_tensor(edge_group_np, dtype=torch.long, device=param.device)  # (E,)
                local_rows = torch.as_tensor(local_rows_np, dtype=torch.long, device=param.device)  # (E,)
                level_cols = cols[edge_group]       # (E,)
                level_values = non_diag[start:stop, edge_group]  # (n_eval, E)
                parent_values = level_values[None, :, None, :] * y[:, :, :, level_cols]  # (M, n_eval, S, E)
                if single_parent:
                    contributions = parent_values     # (M, n_eval, S, R), E == R
                else:
                    contributions = torch.zeros(
                        (*y.shape[:-1], row_group.numel()), dtype=y.dtype, device=y.device
                    ).index_add(-1, local_rows, parent_values)  # (M, n_eval, S, R)
                previous = y[:, :, :, row_group]     # (M, n_eval, S, R)
                solved = ((delta[:, :, :, row_group] - contributions)
                          / diagonal[None, start:stop, None, row_group])  # (M, n_eval, S, R)
                if self.base == 'Normal':
                    quadratic = (quadratic - previous.square().sum(dim = -1)
                                 + solved.square().sum(dim = -1))          # (M, n_eval, S)
                # Later levels need the solved parent values.  The final
                # Normal-base level only contributes to the quadratic form,
                # so its full-D index_copy is unnecessary.
                if self.base == 'Uniform' or level_index < n_levels - 1:
                    y = y.index_copy(-1, row_group, solved)                # (M, n_eval, S, D)
            log_det = torch.log(diagonal[start:stop]).sum(dim = -1)        # (n_eval,)
            if self.base == 'Uniform':
                quadratic = y.square().sum(dim = -1)                        # (M, n_eval, S)
            log_component = constant - log_det[None, :, None] - 0.5 * quadratic  # (M, n_eval, S)
            if self.base == 'Uniform':
                # Match the existing diagonal-component treatment of a
                # Uniform base transformed into the real line.
                _, log_base_jacobian = real_2_const(y, lower = 0, upper = 1)  # (M, n_eval, S)
                log_component = log_component + log_base_jacobian             # (M, n_eval, S)
            log_terms.append(log_component)                                    # each: (M, n_eval, S)

        # log_terms has [source component, evaluated component, sample].
        log_q = torch.logsumexp(torch.cat(log_terms, dim = 1), dim = 1) - np.log(n_components)  # (M, S)

        if self.constrained:
            samples, log_det_real_2_const = real_2_const(
                samples, lower = self.lower, upper = self.upper
            )  # samples: (M, S, D); log_det_real_2_const: (M, S)
        else:
            log_det_real_2_const = torch.zeros(
                (n_components, samples.shape[1]), dtype=samples.dtype, device=samples.device
            )

        if density_in_constrained_space:
            # q_physical(m) = q_real(z) / |dm/dz|.
            log_q = log_q - log_det_real_2_const  # (M, S)
            return samples, log_q
        return samples, log_q, log_det_real_2_const

    def _atleast_2d(self, tensor):
        if len(tensor.shape) < 2:
            return tensor[None, :]
        return tensor

    def _create_lower_triangular(self, values, dim, diagonal=0):
        if values.dim() == 1:
            lower = torch.zeros((dim, dim))
            lower[np.tril_indices(dim, diagonal)] = values
            return lower
        elif values.dim() == 2:
            lower = torch.zeros((dim, dim, values.shape[0]))
            lower[np.tril_indices(dim, diagonal)] = values.T
            return torch.permute(lower, (2,0,1))

    def sample_from_base(self, nsamples):
        '''
        Sample from base distribution, either standard normal N(0,1) or Uniform U(0,1)
        '''
        if self.base == 'Normal':
            return torch.randn(nsamples, self.dim)
        elif self.base == 'Uniform':
            return torch.rand(nsamples, self.dim)

    def log_prob2(self, param, x, chunks = None):
        '''
        Calculate the log probability value for samples x under the Gaussian component with parameter param
        The difference between this function and log_prob is that this function calculates the log probability value 
        within the real space, rather than constrained space
        Input:
            param: parameters for a Gaussian component
            x: samples drawn from base distribution, with shape (ncomponents, nsamples, dim)
            chunks: chunk size used to calculate mixture density for all samples, 
                    if None, then calculate all samples together; otherwise, calculate in chunks to save memory
        Output:
            z: transformed samples given each component's parameter, with shape (ncomponents, nsamples, dim)
            log_prob: log probability values of mixture density for sample z, with shape (ncomponents, nsamples)
        '''
        if self.kernel == 'structured':
            return self._structured_log_prob(param, x, density_in_constrained_space=False, chunks=chunks)

        n_components = param.shape[0]
        # First, transfrom x based on component parameters to get samples distributed according to each component distribution
        if self.base == 'Uniform':
            x, _ = const_2_real(x, lower = 0, upper = 1)

        mus = param[:, :self.dim].unsqueeze(1)    # ncomponents * 1 * dim
        if self.std_type == 1:
            stds = torch.log(torch.exp(param[:, self.dim:2*self.dim]) + 1).unsqueeze(1)    # ncomponents * 1 * dim
        elif self.std_type == 2:
            stds = torch.exp(param[:, self.dim:2*self.dim]).unsqueeze(1)    # ncomponents * 1 * dim

        if self.kernel == 'fullrank':
            pass
        elif self.kernel == 'structured':
            non_diag = param[:, 2 * self.dim:].unsqueeze(1)    # ncomponents * 1 * num_non_diag
        elif self.kernel == 'diagonal':
            x = mus + x * stds  # ncomponents * nsamples * dim
        
        # Second, calculate log probability values for each sample under different component distributions
        # such that log probability values for the mixture distribution can be calculated
        if self.kernel == 'fullrank':
            pass
        elif self.kernel == 'structured':
            pass
        elif self.kernel == 'diagonal':
            '''TODO: chunk the number of samples to save memory'''
            theta = (x - mus.unsqueeze(1)) / stds.unsqueeze(1)   # ncomponents * ncomponents * nsamples * dim
        lg2 = - torch.log(stds.unsqueeze(1)).sum(axis = -1)     # ncomponents * 1 * 1

        if self.base == 'Uniform':
            _, lg3 = real_2_const(theta, lower = 0, upper = 1)   # ncomponents * ncomponents * nsamples
            log_base = 0.
        elif self.base == 'Normal':
            lg3 = torch.zeros_like(lg2)
            log_base = - 0.5 * self.dim * np.log(2*np.pi) - 0.5 * (theta**2).sum(axis = -1)   # ncomponents * ncomponents * nsamples

        # If the component distribution is defined on a constrained space, transform the samples back to the constrained space
        lg1 = torch.zeros([n_components, x.shape[1]])   # ncomponents * nsamples
        if self.constrained:
            x, lg1 = real_2_const(x, lower = self.lower, upper = self.upper)    
            # x: ncomponents * nsamples * dim, lg1: ncomponents * nsamples
            # lg1 = lg1.unsqueeze(0)    # 1 * ncomponents * nsamples
        
        log_gt = log_base + (lg2 + lg3)   # ncomponents * ncomponents * nsamples
        log_q = torch.logsumexp(log_gt, dim = 0) - np.log(n_components)   # ncomponents * nsamples

        return x, log_q, lg1

    def log_prob(self, param, x, chunks = None):
        '''
        Calculate the log probability value for samples x under the Gaussian component with parameter param
        Input:
            param: parameters for a Gaussian component
            x: samples drawn from base distribution 
            chunks: chunk size used to calculate mixture density for all samples, 
                    if None, then calculate all samples together; otherwise, calculate in chunks to save memory
        Output:
            z: transformed samples given each component's parameter, with shape (ncomponents, nsamples, dim)
            log_prob: log probability values of mixture density for sample z, with shape (ncomponents, nsamples)
        '''
        if self.kernel == 'structured':
            return self._structured_log_prob(param, x, density_in_constrained_space=True, chunks=chunks)

        n_components = param.shape[0]
        # First, transfrom x based on component parameters to get samples distributed according to each component distribution
        if self.base == 'Uniform':
            x, _ = const_2_real(x, lower = 0, upper = 1)

        mus = param[:, :self.dim].unsqueeze(1)    # ncomponents * 1 * dim
        if self.std_type == 1:
            stds = torch.log(torch.exp(param[:, self.dim:2*self.dim]) + 1).unsqueeze(1)    # ncomponents * 1 * dim
        elif self.std_type == 2:
            stds = torch.exp(param[:, self.dim:2*self.dim]).unsqueeze(1)    # ncomponents * 1 * dim

        if self.kernel == 'fullrank':
            pass
        elif self.kernel == 'structured':
            non_diag = param[:, 2 * self.dim:].unsqueeze(1)    # ncomponents * 1 * num_non_diag
        elif self.kernel == 'diagonal':
            x = mus + x * stds  # ncomponents * nsamples * dim
        
        # Second, calculate log probability values for each sample under different component distributions
        # such that log probability values for the mixture distribution can be calculated
        if self.kernel == 'fullrank':
            pass
        elif self.kernel == 'structured':
            pass
        elif self.kernel == 'diagonal':
            '''TODO: chunk the number of samples to save memory'''
            theta = (x - mus.unsqueeze(1)) / stds.unsqueeze(1)   # ncomponents * ncomponents * nsamples * dim
        lg2 = - torch.log(stds.unsqueeze(1)).sum(axis = -1)     # ncomponents * 1 * 1

        if self.base == 'Uniform':
            _, lg3 = real_2_const(theta, lower = 0, upper = 1)   # ncomponents * ncomponents * nsamples
            log_base = 0.
        elif self.base == 'Normal':
            lg3 = torch.zeros_like(lg2)
            log_base = - 0.5 * self.dim * np.log(2*np.pi) - 0.5 * (theta**2).sum(axis = -1)   # ncomponents * ncomponents * nsamples

        # If the component distribution is defined on a constrained space, transform the samples back to the constrained space
        if self.constrained:
            x, lg1 = real_2_const(x, lower = self.lower, upper = self.upper)
            # x: ncomponents * nsamples * dim, lg1: ncomponents * nsamples
            lg1 = - lg1.unsqueeze(0)    # 1 * ncomponents * nsamples
        else:
            lg1 = torch.zeros(x.shape[0], x.shape[1])  # (ncomponents, nsamples)
        
        log_gt = log_base + (lg1 + lg2 + lg3)   # ncomponents * ncomponents * nsamples
        log_q = torch.logsumexp(log_gt - torch.log(torch.tensor(n_components)), dim = 0)   # ncomponents * nsamples

        return x, log_q

