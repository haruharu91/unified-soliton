import numpy as np
from core.types import SpacetimeMetric, QuantumSolitonState
from core.morphisms import (
    evolve_3d_kp_relativistic_matter_wave,
    apply_full_gr_tensor_transformation,
    create_3d_rectangular_soliton_profile
)
from pipeline import compose
from visualization.black_hole_visualizer import create_black_hole_horizon_animation
import matplotlib.pyplot as plt

if __name__ == "__main__":
    # 1. Setup 3D volumetric spatial grid (64x64x64 lattice) for Schwarzschild Infall
    grid_size = 64
    x = np.linspace(-6, 6, grid_size)
    X, Y, Z = np.meshgrid(x, x, x, indexing='ij')
    
    # Initialize smooth 3D Gaussian matter-wave packet representing an atomic cluster near the horizon
    initial_field = create_3d_rectangular_soliton_profile(X, Y, Z, width_x=1.2, width_y=1.2, width_z=1.2)
    
    # 2. Define a strong-field Schwarzschild Black Hole metric tensor context (r -> r_s)
    # Mass parameter M set for stellar-mass black hole reference
    M_bh = 5.0
    r_coords = 3.5
    g_00 = -(1.0 - 2.0 * M_bh / r_coords)
    g_rr = 1.0 / (1.0 - 2.0 * M_bh / r_coords) if abs(1.0 - 2.0 * M_bh / r_coords) > 1e-3 else 10.0
    
    black_hole_tensor = np.diag([g_00, g_rr, 1.0, 1.0])
    bh_metric = SpacetimeMetric(tensor=black_hole_tensor)
    
    # Initialize infalling plasma state and tidal-stretched BEC quantum state
    state_infall_high = QuantumSolitonState(
        field=initial_field, 
        metric=bh_metric, 
        coords=np.array([0.0, r_coords, 0.0, 0.0]), 
        hbar_eff=1.0
    )
    state_infall_low = QuantumSolitonState(
        field=initial_field * 0.5, 
        metric=bh_metric, 
        coords=np.array([0.0, r_coords, 0.0, 0.0]), 
        hbar_eff=0.5
    )

    # 3. Compute exact Newtonian/GR Tidal Shear Tensor components: C^i_0j0 = -GM/r^3
    tidal_factor = M_bh / (r_coords**3)
    tidal_tensor_4x4 = np.array([
        [1.0 + 2.0*tidal_factor,  1.5*tidal_factor,  0.0,  0.0],
        [1.5*tidal_factor,        1.0 - 2.0*tidal_factor, 0.0,  0.0],
        [0.0,                     0.0,               1.0 + tidal_factor, 0.0],
        [0.0,                     0.0,               0.0,  1.0 - tidal_factor]
    ])

    print("--- Schwarzschild Black Hole Infall Diagnostics ---")
    print(f"Radial Infall Position (r): {r_coords}")
    print(f"Computed Tidal Shear Parameter (GM/r^3): {tidal_factor:.4f}")
    print(f"Metric Tensor g_00: {g_00:.4f}, g_rr: {g_rr:.4f}")

    gr_functor = apply_full_gr_tensor_transformation(tidal_tensor_4x4)
    horizon_high = gr_functor(state_infall_high)
    horizon_low = gr_functor(state_infall_low)

    # 4. Generate specialized classical black hole infall & horizon-crossing animation
    anim = create_black_hole_horizon_animation(
        initial_state_high=horizon_high,
        initial_state_low=horizon_low,
        frames=150
    )
    
    output_filename = "blackhole_simulation.gif"
    print(f"Exporting dynamic Black Hole simulation animation to {output_filename}...")
    anim.save(output_filename, writer="pillow", fps=30)
    print("Export complete!")

    plt.tight_layout()
    plt.show()