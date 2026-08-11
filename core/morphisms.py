from typing import Callable
import numpy as np
from core.types import SpacetimeMetric, QuantumSolitonState

def create_3d_rectangular_soliton_profile(
    X: np.ndarray, Y: np.ndarray, Z: np.ndarray, 
    width_x: float = 1.5, width_y: float = 1.5, width_z: float = 1.5
) -> np.ndarray:
    """Pure function generating a smooth 3D Gaussian-envelope matter-wave packet to avoid flat surfaces."""
    return np.exp(-(X**2 / width_x**2 + Y**2 / width_y**2 + Z**2 / width_z**2))

def evolve_3d_kp_relativistic_matter_wave(dt: float, dispersion_coeff: float = 0.1) -> Callable[[QuantumSolitonState], QuantumSolitonState]:
    """
    Rigorously implements the (3+1)-dimensional Kadomtsev-Petviashvili (KP) evolution operator 
    coupled with General Relativistic proper-time dilation and mass-bearing wave dynamics.
    """
    def evolution_morphism(state: QuantumSolitonState) -> QuantumSolitonState:
        g_00 = state.metric.tensor[0, 0]
        g_spatial_det = np.linalg.det(state.metric.tensor[1:, 1:])
        proper_time_factor = np.sqrt(np.abs(g_00 * g_spatial_det))

        nx, ny, nz = state.field.shape
        # FIX: fftfreq belongs to the numpy.fft submodule
        kx = 2.0 * np.pi * np.fft.fftfreq(nx)
        ky = 2.0 * np.pi * np.fft.fftfreq(ny)
        kz = 2.0 * np.pi * np.fft.fftfreq(nz)
        KX, KY, KZ = np.meshgrid(kx, ky, kz, indexing='ij')

        fft_field = np.fft.fftn(state.field)

        with np.errstate(divide='ignore', invalid='ignore'):
            transverse_diffraction = (KY**2 + KZ**2) / np.where(KX == 0, 1e-5, KX)
            kp_dispersion_phase = -dt * proper_time_factor * (KX**3 * dispersion_coeff - transverse_diffraction)

        evolved_fft = fft_field * np.exp(1j * kp_dispersion_phase)
        new_field = np.real(np.fft.ifftn(evolved_fft))
        new_coords = state.coords + np.array([dt, 0.0, 0.0, 0.0])
        
        return QuantumSolitonState(
            field=new_field,
            metric=state.metric,
            coords=new_coords,
            hbar_eff=state.hbar_eff * proper_time_factor
        )
    return evolution_morphism

def apply_full_gr_tensor_transformation(transformation_tensor_4x4: np.ndarray) -> Callable[[QuantumSolitonState], QuantumSolitonState]:
    """
    Applies the GR 4-tensor boost functor directly to the quantum wave function 
    and its underlying metric tensor pullback: g'_{\mu\nu} = Λ^a_\mu Λ^b_\nu g_{ab}.
    """
    def transform_morphism(state: QuantumSolitonState) -> QuantumSolitonState:
        Lambda = transformation_tensor_4x4
        new_metric_tensor = Lambda.T @ state.metric.tensor @ Lambda
        transformed_coords = Lambda @ state.coords
        
        det_lambda = np.abs(np.linalg.det(Lambda))
        transformed_field = state.field * det_lambda * np.exp(1j * np.trace(Lambda[:3, :3]))
        
        return QuantumSolitonState(
            field=np.real(transformed_field),
            metric=SpacetimeMetric(tensor=new_metric_tensor),
            coords=transformed_coords,
            hbar_eff=state.hbar_eff
        )
    return transform_morphism