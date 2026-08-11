import matplotlib.pyplot as plt
import matplotlib.animation as animation
import numpy as np
from typing import Callable, List, Tuple
from core.types import QuantumSolitonState
from core.morphisms import evolve_3d_kp_relativistic_matter_wave

def create_four_panel_3d_animation(
    initial_state_high: QuantumSolitonState,
    initial_state_low: QuantumSolitonState,
    frames: int = 150
) -> animation.FuncAnimation:
    """
    4-Panel Animation with properly curved 3D wave packet surface projections:
    - Top-Left: High-Energy Plasma Wave (3D Surface topography with smooth curvature).
    - Top-Right: High-Energy Quantum Phase ($\psi$).
    - Bottom-Left: Low-Energy BEC Soliton (3D Surface thermal expansion).
    - Bottom-Right: Low-Energy Quantum Phase ($\psi$).
    """
    dt = 0.05
    evo_high = evolve_3d_kp_relativistic_matter_wave(dt=dt, dispersion_coeff=0.1)
    evo_low = evolve_3d_kp_relativistic_matter_wave(dt=dt, dispersion_coeff=0.05)

    states_high, states_low = [initial_state_high], [initial_state_low]
    for _ in range(frames - 1):
        states_high.append(evo_high(states_high[-1]))
        states_low.append(evo_low(states_low[-1]))

    fig = plt.figure(figsize=(14, 10))
    
    ax_h_3d = fig.add_subplot(2, 2, 1, projection='3d')
    ax_h_ph = fig.add_subplot(2, 2, 2)
    ax_l_3d = fig.add_subplot(2, 2, 3, projection='3d')
    ax_l_ph = fig.add_subplot(2, 2, 4)

    grid_size = initial_state_high.field.shape[0]
    mid_z = grid_size // 2
    x_min, x_max = -4.0, 4.0
    x_plot = np.linspace(x_min, x_max, grid_size)
    X_plot, Y_plot = np.meshgrid(x_plot, x_plot)

    slice_h_init = states_high[0].field[:, :, mid_z]
    slice_l_init = states_low[0].field[:, :, mid_z]

    # Initial 3D Surface Plots with explicit viewing elevation and azimuth
    ax_h_3d.view_init(elev=35, azim=45)
    surf_h = [ax_h_3d.plot_surface(X_plot, Y_plot, slice_h_init, cmap='inferno', vmin=0.0, vmax=1.2, rstride=2, cstride=2, linewidth=0.0, antialiased=True)]
    ax_h_3d.set_title("Top: High-Energy Plasma Wave (3D KP Curvature)")
    ax_h_3d.set_zlim(-0.2, 1.5)

    psi_h = slice_h_init.astype(complex) * np.exp(1j * np.angle(np.fft.fftn(states_high[0].field)[..., mid_z]))
    im_h_ph = ax_h_ph.imshow(np.angle(psi_h), cmap='twilight', origin='lower', vmin=-np.pi, vmax=np.pi)
    ax_h_ph.set_title("High-Energy Quantum Phase ($\psi$)")

    ax_l_3d.view_init(elev=35, azim=45)
    surf_l = [ax_l_3d.plot_surface(X_plot, Y_plot, slice_l_init, cmap='viridis', vmin=0.0, vmax=1.2, rstride=2, cstride=2, linewidth=0.0, antialiased=True)]
    ax_l_3d.set_title("Bottom: Low-Energy BEC Wave (Thermal Dispersion)")
    ax_l_3d.set_zlim(-0.2, 1.5)

    psi_l = slice_l_init.astype(complex) * np.exp(1j * np.angle(np.fft.fftn(states_low[0].field)[..., mid_z]))
    im_l_ph = ax_l_ph.imshow(np.angle(psi_l), cmap='twilight', origin='lower', vmin=-np.pi, vmax=np.pi)
    ax_l_ph.set_title("BEC Quantum Phase ($\psi$)")

    def frame_updater(frame_idx: int):
        sh = states_high[frame_idx]
        sl = states_low[frame_idx]
        
        # Smooth rotational panning angle for the 3D surface
        azim_angle = 45 + frame_idx * (360.0 / frames)

        # Update High-Energy 3D Surface
        ax_h_3d.clear()
        ax_h_3d.view_init(elev=35, azim=azim_angle)
        slice_h = sh.field[:, :, mid_z]
        surf_h[0] = ax_h_3d.plot_surface(X_plot, Y_plot, slice_h, cmap='inferno', vmin=0.0, vmax=1.2, rstride=2, cstride=2, linewidth=0.0, antialiased=True)
        ax_h_3d.set_title(f"High-Energy Plasma (t={sh.coords[0]:.2f})")
        ax_h_3d.set_zlim(-0.2, 1.5)

        c_psi_h = slice_h.astype(complex) * np.exp(1j * (sh.coords[0] + np.angle(np.fft.fftn(sh.field)[..., mid_z])))
        im_h_ph.set_array(np.angle(c_psi_h))

        # Update Low-Energy BEC 3D Surface
        ax_l_3d.clear()
        ax_l_3d.view_init(elev=35, azim=azim_angle)
        slice_l = sl.field[:, :, mid_z]
        surf_l[0] = ax_l_3d.plot_surface(X_plot, Y_plot, slice_l, cmap='viridis', vmin=0.0, vmax=1.2, rstride=2, cstride=2, linewidth=0.0, antialiased=True)
        ax_l_3d.set_title(f"Low-Energy BEC (hbar_eff={sl.hbar_eff:.3f})")
        ax_l_3d.set_zlim(-0.2, 1.5)

        c_psi_l = slice_l.astype(complex) * np.exp(1j * (sl.coords[0] + np.angle(np.fft.fftn(sl.field)[..., mid_z])))
        im_l_ph.set_array(np.angle(c_psi_l))

        return [im_h_ph, im_l_ph]

    return animation.FuncAnimation(fig, frame_updater, frames=frames, interval=40, blit=False)