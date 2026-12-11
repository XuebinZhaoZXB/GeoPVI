"""Owned field snapshots and diagnostic ray geometry (no cached adjoint state)."""
from dataclasses import dataclass
from itertools import product
import numpy as np


def readonly(value, dtype=float):
    value = np.array(value, dtype=dtype, copy=True)
    value.flags.writeable = False
    return value


def points(value, name):
    value = np.asarray(value, dtype=float)
    if value.ndim != 2 or value.shape[1] != 3 or not np.isfinite(value).all():
        raise ValueError(f"{name} must have finite shape (n,3)")
    return value


@dataclass
class LossResult:
    times: tuple
    loss: float
    grad_velocity: np.ndarray | None
    grad_sources: np.ndarray | None
    residuals: tuple
    standardized_residuals: tuple
    loss_per_datum: tuple
    fields: object = None


@dataclass
class Sensitivity:
    times: tuple
    grad_velocity: np.ndarray | None
    grad_sources: np.ndarray | None


@dataclass
class TravelTimeGradient:
    time: float
    grad_velocity: np.ndarray | None
    grad_source: np.ndarray | None
    grad_receiver: np.ndarray


@dataclass(frozen=True)
class TravelTimeFields:
    values: tuple
    sources: np.ndarray
    spacing: float
    origin: np.ndarray
    refine: bool = True
    refinement_factor: int = 5
    refinement_radius: int = 3

    def __post_init__(self):
        object.__setattr__(self, 'values', tuple(readonly(a) for a in self.values))
        object.__setattr__(self, 'sources', readonly(self.sources))
        object.__setattr__(self, 'origin', readonly(self.origin))

    def _interpolate(self, locations, derivative):
        if len(locations) != len(self.values):
            raise ValueError("one point array per retained source required")
        out = []
        for field, rec in zip(self.values, locations):
            rec = points(rec, 'sample points')
            q = (rec - self.origin) / self.spacing
            if (q < 0).any() or (q > np.array(field.shape)-1).any():
                raise ValueError("sample points outside grid")
            # Same cells as upstream: right cell at an internal face, left at far edge.
            base = np.minimum(np.floor(q+1).astype(int)-1, np.array(field.shape)-2)
            u = q-base
            value = np.zeros((len(rec), 3)) if derivative else np.zeros(len(rec))
            for corner in product((0, 1), repeat=3):
                c = np.array(corner)
                weights = np.where(c, u, 1-u)
                node = field[tuple((base+c).T)]
                if derivative:
                    for d in range(3):
                        others = [j for j in range(3) if j != d]
                        value[:, d] += node * (2*c[d]-1) * weights[:, others].prod(axis=1) / self.spacing
                else:
                    value += node * weights.prod(axis=1)
            out.append(value)
        return tuple(out)

    def sample(self, points_by_source):
        return self._interpolate(points_by_source, False)

    def spatial_gradient(self, points_by_source):
        """Derivative of trilinear sampling, s/km; also receiver-position derivative."""
        return self._interpolate(points_by_source, True)

    def trace_rays(self, receivers, *, step=0.01, max_steps=100000):
        """Upstream cubic-field gradient tracing; step is a fraction of grid spacing."""
        from ._internal.backend import backend, LOCK
        if not np.isfinite(step) or step <= 0 or not isinstance(max_steps, int) or max_steps < 1:
            raise ValueError("step > 0 and integer max_steps > 0 required")
        self.sample(receivers)  # validate coordinates before crossing the bridge
        result = []
        with LOCK:
            b = backend()
            for field, src, recs in zip(self.values, self.sources, receivers):
                rays = []
                for rec in recs:
                    path, status = b.ray(field, src, np.asarray(rec), self.spacing,
                                         self.origin, step, max_steps)
                    path = np.array(path, dtype=float, copy=True)[::-1].copy()
                    rays.append(RayResult(path, str(status), self.spacing, self.origin, field.shape))
                result.append(tuple(rays))
        return tuple(result)


@dataclass(frozen=True)
class RayResult:
    points: np.ndarray
    status: str
    spacing: float
    origin: np.ndarray
    node_shape: tuple

    def __post_init__(self):
        object.__setattr__(self, 'points', readonly(self.points))
        object.__setattr__(self, 'origin', readonly(self.origin))

    @property
    def length(self):
        return float(np.linalg.norm(np.diff(self.points, axis=0), axis=1).sum()) if self.status == 'ok' else np.nan

    @property
    def max_depth(self):
        return float(self.points[:, 2].max()) if len(self.points) else np.nan

    def _direction(self, end):
        delta = np.diff(self.points, axis=0)
        norm = np.linalg.norm(delta, axis=1)
        good = norm > 0
        return (delta[good] / norm[good, None])[end] if good.any() else np.full(3, np.nan)

    @property
    def takeoff_direction(self):
        return self._direction(0)

    @property
    def incidence_direction(self):
        return self._direction(-1)

    def cell_lengths(self):
        """Dict {(ix,iy,iz): length_km}; primal cells, not nodal sensitivities.

        A ray on an internal cell face belongs to the cell on the positive side.
        The outer boundary belongs to the last cell. Zero-length segments omitted.
        """
        if self.status != 'ok':
            raise ValueError(f"cannot measure failed ray: {self.status}")
        lengths = {}
        shape = np.asarray(self.node_shape)-1
        coords = (self.points-self.origin)/self.spacing
        for a, b in zip(coords[:-1], coords[1:]):
            d = b-a
            length = float(np.linalg.norm(d)*self.spacing)
            if length == 0:
                continue
            cuts = [0., 1.]
            for axis in range(3):
                if d[axis] != 0:
                    low, high = sorted((a[axis], b[axis]))
                    planes = np.arange(max(1, int(np.floor(low))+1), min(shape[axis], int(np.ceil(high))))
                    cuts.extend(((planes-a[axis])/d[axis]).tolist())
            cuts = np.unique(np.clip(cuts, 0, 1))
            for left, right in zip(cuts[:-1], cuts[1:]):
                mid = a + (left+right)*0.5*d
                cell = tuple(np.clip(np.floor(mid).astype(int), 0, shape-1))
                lengths[cell] = lengths.get(cell, 0.) + length*(right-left)
        return lengths


@dataclass
class FieldGroup:
    source_indices: np.ndarray
    observation_indices: tuple
    fields: object


@dataclass
class BodyWaveResult:
    propagation_times: np.ndarray
    predictions: np.ndarray
    loss: float
    grad_velocity: dict
    grad_sources: np.ndarray | None
    grad_origin_times: np.ndarray
    residuals: np.ndarray
    standardized_residuals: np.ndarray
    loss_per_datum: np.ndarray
    observation_indices: np.ndarray
    fields: object = None

    @property
    def times(self):
        """Synthetic arrivals, including any supplied origin offsets."""
        return self.predictions


