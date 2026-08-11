import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from core.morphisms import evolve_3d_kp_relativistic_matter_wave

def compute_spatial_entropy(field: np.ndarray) -> float:
    """Computes the Shannon entropy of the normalized probability distribution of the wave field[cite: 2]."""
    prob_density = np.abs(field)**2
    total_sum = np.sum(prob_density)
    if total_sum == 0:
        return 0.0
    p = prob_density / total_sum
    p_nonzero = p[p > 1e-12]
    return float(-np.sum(p_nonzero * np.log2(p_nonzero)))

def compute_heat_dissipation(field: np.ndarray, hbar_eff: float) -> float:
    """Computes an effective thermal/dissipation metric based on kinetic energy and gradient variance."""
    grad_x, grad_y, grad_z = np.gradient(field)
    kinetic_energy = np.mean(np.abs(grad_x)**2 + np.abs(grad_y)**2 + np.abs(grad_z)**2)
    return float(kinetic_energy * hbar_eff)

def create_four_panel_3d_animation(initial_state_high, initial_state_low, frames=150):
    fig = plt.figure(figsize=(14, 10))
    
    # 4-panel layout setup
    ax_high_3d = fig.add_subplot(2, 2, 1, projection='3d')
    ax_high_phase = fig.add_subplot(2, 2, 2)
    ax_low_3d = fig.add_subplot(2, 2, 3, projection='3d')
    ax_low_phase = fig.add_subplot(2, 2, 4)

    grid_size = initial_state_high.field.shape[0]
    x = np.linspace(-5, 5, grid_size)
    X, Y, Z = np.meshgrid(x, x, x, indexing='ij')

    evo_high = evolve_3d_kp_relativistic_matter_wave(dt=0.04, dispersion_coeff=0.1)
    evo_low = evolve_3d_kp_relativistic_matter_wave(dt=0.04, dispersion_coeff=0.05)

    states_high = [initial_state_high]
    states_low = [initial_state_low]

    for _ in range(frames - 1):
        states_high.append(evo_high(states_high[-1]))
        states_low.append(evo_low(states_low[-1]))

    def update(frame):
        ax_high_3d.clear()
        ax_high_phase.clear()
        ax_low_3d.clear()
        ax_low_phase.clear()

        sh = states_high[frame]
        sl = states_low[frame]

        # High-Energy 3D Surface with live Shannon entropy & heat dissipation metrics
        z_data_high = sh.field[:, :, grid_size // 2]
        ax_high_3d.plot_surface(X[:, :, grid_size // 2], Y[:, :, grid_size // 2], z_data_high, cmap='inferno', edgecolor='none')
        entropy_high = compute_spatial_entropy(sh.field)
        heat_high = compute_heat_dissipation(sh.field, sh.hbar_eff)
        ax_high_3d.set_title(f"High-Energy Plasma (t={frame*0.04:.2f})\nEntropy: {entropy_high:.2f} bits | Heat: {heat_high:.3f}[cite: 2]")
        ax_high_3d.set_zlim(0, 1.5)

        # Low-Energy BEC 3D Surface with live Shannon entropy & heat dissipation metrics
        z_data_low = sl.field[:, :, grid_size // 2]
        ax_low_3d.plot_surface(X[:, :, grid_size // 2], Y[:, :, grid_size // 2], z_data_low, cmap='plasma', edgecolor='none')
        entropy_low = compute_spatial_entropy(sl.field)
        heat_low = compute_heat_dissipation(sl.field, sl.hbar_eff)
        ax_low_3d.set_title(f"Low-Energy BEC (hbar_eff={sl.hbar_eff:.3f})\nEntropy: {entropy_low:.2f} bits | Heat: {heat_low:.3f}[cite: 2]")
        ax_low_3d.set_zlim(0, 1.5)

        # Fourier Phase Matrix Visualizations using raw strings to prevent warnings
        phase_high = np.angle(np.fft.fftn(sh.field)[grid_size // 2, :, :])
        ax_high_phase.imshow(phase_high, cmap='twilight', origin='lower', extent=[-5, 5, -5, 5])
        ax_high_phase.set_title(r"High-Energy Quantum Phase ($\psi$)[cite: 2]")

        phase_low = np.angle(np.fft.fftn(sl.field)[grid_size // 2, :, :])
        ax_low_phase.imshow(phase_low, cmap='twilight', origin='lower', extent=[-5, 5, -5, 5])
        ax_low_phase.set_title(r"BEC Quantum Phase ($\psi$)[cite: 2]")

        for ax in [ax_high_3d, ax_low_3d]:
            ax.set_xlim([-4, 4])
            ax.set_ylim([-4, 4])

    anim = animation.FuncAnimation(fig, update, frames=frames, interval=30)
    return anim