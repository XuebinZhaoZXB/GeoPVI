"""Batch and autograd smoke test for :class:`GravityPosterior`."""

import numpy as np
import torch

from geopvi.forward.gravity.gravity import InfiniteStrikeGravity2D
from geopvi.forward.gravity.posterior import GravityPosterior


def main():
    operator = InfiniteStrikeGravity2D(
        4, 3, 20.0, 20.0, receiver_x=[10.0, 30.0, 50.0, 70.0],
        receiver_z=[-1.0, -1.0, -1.0, -1.0], reference_density=2100.0,
    )
    truth = np.full(operator.n_cells, 2100.0)
    truth[5] += 100.0
    posterior = GravityPosterior(operator.forward(truth), operator, sigma=0.01)
    samples = np.vstack((truth, truth + 1.0))
    loss, gradient = posterior.gravity(samples)
    assert loss.shape == (2,) and gradient.shape == samples.shape
    np.testing.assert_allclose(loss[0], 0.0, atol=1e-20)
    np.testing.assert_allclose(
        posterior.forward(samples), operator.forward_batch(samples),
    )

    samples_torch = torch.tensor(samples, dtype=torch.float64, requires_grad=True)
    posterior.log_prob(samples_torch).sum().backward()
    assert samples_torch.grad.shape == samples_torch.shape
    assert torch.isfinite(samples_torch.grad).all()
    np.testing.assert_allclose(
        samples_torch.grad.detach().numpy(), -gradient, rtol=1e-13, atol=1e-13,
    )

    covariance = 1.0e-4 * np.array([
        [1.0, 0.2, 0.0, 0.0],
        [0.2, 1.0, 0.2, 0.0],
        [0.0, 0.2, 1.0, 0.2],
        [0.0, 0.0, 0.2, 1.0],
    ])
    posterior_full_covariance = GravityPosterior(
        operator.forward(truth), operator, covariance=covariance,
    )
    loss, gradient = posterior_full_covariance.gravity(samples[1:])
    direction = np.linspace(-1.0, 1.0, operator.n_cells)[None, :]
    epsilon = 1.0e-4
    plus, _ = posterior_full_covariance.gravity(samples[1:] + epsilon * direction)
    minus, _ = posterior_full_covariance.gravity(samples[1:] - epsilon * direction)
    np.testing.assert_allclose(
        (plus - minus) / (2.0 * epsilon), np.sum(gradient * direction, axis=1),
        rtol=1e-7, atol=1e-8,
    )

    prior_mean = np.full(operator.n_cells, 2100.0)
    prior_std = 300.0
    posterior_mean, posterior_covariance = posterior.linear_gaussian_posterior(
        prior_mean, prior_std
    )
    # At the posterior mean, likelihood and Gaussian-prior gradients cancel.
    _, likelihood_gradient = posterior.gravity(posterior_mean[None, :])
    total_gradient = likelihood_gradient[0] + (posterior_mean - prior_mean) / prior_std**2
    np.testing.assert_allclose(total_gradient, 0.0, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(posterior_covariance, posterior_covariance.T, rtol=1e-13, atol=1e-13)
    assert np.all(np.linalg.eigvalsh(posterior_covariance) > 0.0)

    # Independently construct A and b with an explicit injection matrix P.
    # This specifically verifies the mask/fixed-density offset used by the
    # exact Gaussian posterior, under a correlated data covariance.
    mask = np.ones(operator.n_cells, dtype=bool)
    mask[:4] = False
    fixed_density = np.linspace(1000.0, 2200.0, operator.n_cells)
    masked_truth = fixed_density.copy()
    masked_truth[mask] = np.linspace(1850.0, 2500.0, np.count_nonzero(mask))
    masked_posterior = GravityPosterior(
        operator.forward(masked_truth), operator, covariance=covariance,
        mask=mask, fixed_density=fixed_density,
    )
    expected_masked_forward = operator.forward_batch(
        masked_posterior._unpack(masked_truth[mask][None, :])
    )
    np.testing.assert_allclose(
        masked_posterior.forward(masked_truth[mask][None, :]),
        expected_masked_forward,
    )
    masked_prior_mean = np.full(np.count_nonzero(mask), 2100.0)
    masked_prior_std = 250.0
    mean_masked, covariance_masked = masked_posterior.linear_gaussian_posterior(
        masked_prior_mean, masked_prior_std
    )
    indices = np.flatnonzero(mask)
    injection = np.eye(operator.n_cells)[:, indices]
    forward_matrix = operator.kernel @ injection
    fixed_only = fixed_density.copy()
    fixed_only[mask] = 0.0
    offset = operator.kernel @ (fixed_only - operator.reference_density)
    covariance_inverse = np.linalg.solve(covariance, np.eye(operator.n_receivers))
    prior_precision = np.eye(np.count_nonzero(mask)) / masked_prior_std**2
    precision = forward_matrix.T @ covariance_inverse @ forward_matrix + prior_precision
    expected_covariance = np.linalg.solve(precision, np.eye(precision.shape[0]))
    expected_mean = expected_covariance @ (
        forward_matrix.T @ covariance_inverse @ (masked_posterior.data - offset)
        + prior_precision @ masked_prior_mean
    )
    np.testing.assert_allclose(mean_masked, expected_mean, rtol=1e-12, atol=1e-10)
    np.testing.assert_allclose(covariance_masked, expected_covariance, rtol=1e-12, atol=1e-10)
    print('gravity posterior batch/autograd test passed')


if __name__ == '__main__':
    main()
