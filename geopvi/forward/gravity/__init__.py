"""Gravity forward operators and posterior interfaces.

The NumPy forward operator is kept importable on systems without PyTorch.
Import ``GravityPosterior`` explicitly from ``geopvi.forward.gravity.posterior``
when a PyTorch/GeoPVI likelihood interface is required.
"""

from .gravity import InfiniteStrikeGravity2D

__all__ = ['InfiniteStrikeGravity2D']
