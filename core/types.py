from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True, slots=True)
class SpacetimeMetric:
    """Represents a full rank-2 metric tensor g_{\mu\nu} on a 4D manifold."""
    tensor: np.ndarray  # Shape (4, 4)

    def inverse(self) -> 'SpacetimeMetric':
        return SpacetimeMetric(tensor=np.linalg.inv(self.tensor))

    def contract_vector(self, v: np.ndarray) -> np.ndarray:
        """Contracts a vector with the metric: V_\mu = g_{\mu\nu} V^\nu"""
        return np.dot(self.tensor, v)

@dataclass(frozen=True, slots=True)
class QuantumSolitonState:
    """Immutable state carrying the quantum field, metric context, and coordinates."""
    field: np.ndarray
    metric: SpacetimeMetric
    coords: np.ndarray  # [t, x, y, z]
    hbar_eff: float
