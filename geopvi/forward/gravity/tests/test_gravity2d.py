"""Standalone numerical checks for the 2-D gravity forward operator.

Run from ``study/00_GeoPVI`` with:
    PYTHONPATH=. python geopvi/forward/gravity/tests/test_gravity2d.py
"""

import numpy as np

from geopvi.forward.gravity.gravity import InfiniteStrikeGravity2D


def main():
    rng = np.random.RandomState(7)
    operator = InfiniteStrikeGravity2D(
        nx=6, nz=4, dx=20.0, dz=20.0,
        receiver_x=np.linspace(10.0, 110.0, 7),
        receiver_z=np.full(7, -1.0),
        unit='mGal', reference_density=2100.0,
    )
    density = 2100.0 + rng.normal(0.0, 80.0, operator.n_cells)
    direction = rng.normal(size=operator.n_cells)
    data_direction = rng.normal(size=operator.n_receivers)

    lhs = np.dot(operator.kernel @ direction, data_direction)
    rhs = np.dot(direction, operator.adjoint(data_direction))
    np.testing.assert_allclose(lhs, rhs, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(operator.sensitivity(), operator.kernel)

    observed = operator.forward(density) + rng.normal(0.0, 0.02, operator.n_receivers)
    residual = operator.forward(density) - observed
    gradient = operator.adjoint(residual)
    epsilon = 1.0e-3
    plus = 0.5 * np.sum((operator.forward(density + epsilon * direction) - observed)**2)
    minus = 0.5 * np.sum((operator.forward(density - epsilon * direction) - observed)**2)
    np.testing.assert_allclose(
        (plus - minus) / (2.0 * epsilon), np.dot(gradient, direction),
        rtol=1e-8, atol=1e-10,
    )
    print('gravity2d adjoint and finite-difference tests passed')


if __name__ == '__main__':
    main()
