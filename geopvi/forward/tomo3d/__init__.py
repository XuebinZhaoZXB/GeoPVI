"""3D body-wave forward operators. PyTorch is required only by posterior.py."""
from .forward import CartesianSolver, BodyWaveForward

__all__ = ['CartesianSolver', 'BodyWaveForward']
