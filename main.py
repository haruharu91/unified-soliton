import numpy as np
from core.types import SpacetimeMetric, QuantumSolitonState
from core.morphisms import (
    evolve_3d_kp_relativistic_matter_wave,
    apply_full_gr_tensor_transformation,
    create_3d_rectangular_soliton_profile
)
from pipeline import compose
from visualization.visualizer import create_four_panel_3d_animation
import matplotlib.pyplot as plt

if __name__ == "__main__":
    # 1. Setup 3D volumetric spatial grid (64x64x64 lattice) representing sodium/rubidium matter-wave space
    grid_size = 64
    x = np.linspace(-5, 5, grid_size)
    X, Y, Z = np.meshgrid(x, x, x, indexing='ij')
    
    # Initialize smooth 3D Gaussian matter-wave packet profile
    initial_field = create_3d_rectangular_soliton_profile(X, Y, Z, width_x=1.5, width_y=1.5, width_z=1.5)
    
    # 2. Define background General Relativistic metric tensor g_{\mu\nu} (Schwarzschild-like core)
    schwarzschild_tensor = np.diag([-0.8, 1.25, 1.25, 1.25])
    schwarzschild_metric = SpacetimeMetric(tensor=schwarzschild_tensor)
    
    # Initialize high-energy plasma matter wave and low-energy BEC matter wave states
    state_high = QuantumSolitonState(
        field=initial_field, 
        metric=schwarzschild_metric, 
        coords=np.array([0.0, 0.0, 0.0, 0.0]), 
        hbar_eff=1.0
    )
    state_low = QuantumSolitonState(
        field=initial_field * 0.5, 
        metric=schwarzschild_metric, 
        coords=np.array([0.0, 0.0, 0.0, 0.0]), 
        hbar_eff=0.5
    )

    # 3. Construct categorical functional pipeline with GR 4-tensor boost functors
    boost_tensor_4x4 = np.array([
        [1.25, -0.5,  0.0,  0.0],
        [-0.5,  1.25,  0.0,  0.0],
        [ 0.0,  0.0,  1.0,  0.0],
        [ 0.0,  0.0,  0.0,  1.0]
    ])

    gr_functor = apply_full_gr_tensor_transformation(boost_tensor_4x4)
    
    # Apply GR metric tensor pullback and wave function transformations
    transformed_high = gr_functor(state_high)
    transformed_low = gr_functor(state_low)

    print("--- 4-Panel 3D GR Matter-Wave Pipeline Initialized ---")
    print(f"High-Energy Plasma Transformed Coords: {transformed_high.coords}")
    print(f"Low-Energy BEC Transformed Coords: {transformed_low.coords}")

    # 4. Generate 4-panel animation with rotating 3D surface projections and quantum phase views
    anim = create_four_panel_3d_animation(
        initial_state_high=transformed_high,
        initial_state_low=transformed_low,
        frames=150
    )
    
    # 5. Automatically export animation to an animated GIF
    output_filename = "quantum_soliton_4panel_simulation.gif"
    print(f"Exporting 4-panel animation to {output_filename}...")
    anim.save(output_filename, writer="pillow", fps=30)
    print("Export complete!")

    # 6. Display the interactive plot window
    plt.tight_layout()
    plt.show()