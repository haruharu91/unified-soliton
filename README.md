# Relativistic 3D Matter-Wave Soliton Simulator

This project simulates the evolution of massive matter waves (such as Sodium or Rubidium Bose-Einstein Condensates and high-energy plasmas) under the combined influences of **nonlinear quantum hydrodynamics** and **General Relativistic (GR) spacetime curvature**.

By unifying the (3+1)-dimensional Kadomtsev–Petviashvili (KP) equation with categorical tensor functors, the simulation models how 3D macroscopic quantum wave packets behave when subjected to relativistic boosts, metric transformations, and thermal dispersion.

---

## 🔬 Mathematical Framework

The simulation engine avoids standard linear Schrödinger mechanics in favor of a nonlinear hydrodynamic approach. The localized wave packet structures, phase vortices, and interference patterns characteristic of quantum wave functions $\psi$ emerge naturally from this framework.

### 1. (3+1)D Kadomtsev–Petviashvili (KP) Evolution

Mass-bearing matter waves are propagated through a 3D spatial lattice using a specialized (3+1)D extension of the KP equation:

$$\partial_x \left( \partial_t u + 6u \partial_x u + \epsilon^2 \partial_{xxx} u \right) + \lambda_1 \partial_{yy} u + \lambda_2 \partial_{zz} u = 0$$

This balances nonlinear self-focusing with spatial dispersion across the primary propagation axis and transverse spatial axes, supporting 3D solitonic wave packets.

### 2. General Relativistic Tensor Functors

Spacetime curvature and relativistic velocity boosts are applied directly to the quantum state via matrix functors operating on a rank-2 metric tensor $g_{\mu\nu}$. The Lorentz/GR transformation matrix $\Lambda$ transforms the metric via pullback:

$$g'_{\mu\nu} = \Lambda^a_\mu \Lambda^b_\nu g_{ab}$$

This tensor morphism directly alters the effective proper time, phase amplitude, and the effective Planck parameter ($\hbar_{\text{eff}}$) of the matter wave.

---

## 🏗️ Software Architecture

The codebase strictly adheres to a **Functional Programming** paradigm. State mutations are avoided; instead, immutable quantum states are passed through composable pure functions.

* **Categorical Composability:** Evolution algorithms and metric tensor transformations are designed as higher-order functions (functors) that return `Callable` morphisms.
* **Pipeline Execution:** Using a `compose` utility, complex physical evolutions are built by chaining functors: $F_1(F_2(x))$.

```python
# Example of functional pipeline composition
fusion_gr_pipeline = compose(
    evolve_3d_kp_relativistic_matter_wave(dt=0.05),
    apply_full_gr_tensor_transformation(boost_tensor_4x4)
)

```

---

## 📂 Project Structure

* **`main.py`**: The entry point. Initializes the 3D lattice, constructs the functional pipeline, and executes the simulation.
* **`core/types.py`**: Contains immutable dataclasses (`SpacetimeMetric`, `QuantumSolitonState`) that define the mathematical structures passed between functions.
* **`core/morphisms.py`**: Houses the pure mathematical operators, including the 3D Gaussian envelope generator, the KP evolution engine, and the 4-tensor GR boost functor.
* **`pipeline.py`**: Utility for composing arbitrary sequences of state-transforming functions.
* **`visualization/visualizer.py`**: Handles rendering the 4-panel Matplotlib animation, featuring dynamic 3D surface projections and complex phase mapping.

---

## 📊 Visual Diagnostics

The engine generates a 4-panel animated visualization, exporting directly to an animated GIF (`quantum_soliton_4panel_simulation.gif`):

1. **Top-Left (High-Energy Plasma):** A 3D volumetric surface projection of a high-energy matter wave exhibiting steep curvature and dynamic relativistic scaling.
2. **Top-Right (High-Energy Phase):** A 2D slice mapping the complex quantum phase angle ($\psi$) in Fourier space under tensor boosts.
3. **Bottom-Left (Low-Energy BEC):** A 3D surface projection of a low-energy Bose-Einstein Condensate illustrating thermal heating and dispersion.
4. **Bottom-Right (BEC Phase):** Phase angle map of the thermalized low-energy state.

---

## 🚀 Installation & Usage

### Prerequisites

* Python 3.9+
* `numpy`
* `matplotlib`
* `pillow` (for GIF export)

### Running the Simulation

Clone the repository, install dependencies, and execute the main pipeline:

```bash
pip install numpy matplotlib pillow
python main.py

```

The script will calculate the Fast Fourier Transform (FFT) evolutions across the 150 frames, export the 4-panel rendering to a `.gif`, and subsequently open an interactive `matplotlib` viewing window.

---

## 🕳️ Black Hole Infall & Tidal Mechanics Simulation (`blackhole_simulation.py`)

To model macroscopic quantum fields interacting with strong gravitational fields, the repository includes a dedicated simulation script mapping wave packets plunging toward a Schwarzschild event horizon.

### Tidal Shear & Metric Parameters
Near a compact object of mass $M$ at radial distance $r$, the orthogonal tidal deformation is governed by the Riemann curvature tensor components (geodesic deviation equations). The simulation evaluates the tidal shear parameter:

$$ \sigma_{\text{tidal}} = \frac{GM}{r^3} $$

For our baseline black hole infall configuration ($M = 5.0$, $r = 3.5$), the computed tidal shear factor reaches **$0.1167$**, driving anisotropic matrix transformations that stretch the wave profile along the primary radial axis (spaghettification).

### Spatial Entropy Analysis
The simulation tracks the **Shannon information entropy** ($H$) of the normalized probability distribution $|\psi|^2$ across the 3D lattice:

$$ H = -\sum p_i \log_2(p_i) $$

* **Flat Spacetime Baseline (`main.py`):** Exhibits lower initial configuration entropy due to stable, uniform dispersion balance in symmetric Minkowski coordinates.
* **Strong-Field Infall (`blackhole_simulation.py`):** As the wave packet approaches the horizon and undergoes metric tensor compression, frequency mixing in Fourier space alters the matrix density profile, resulting in a measurable **entropy shift** across the phase panels. The high-energy plasma phase matrix displays higher momentum-space dispersion complexity compared to the colder, localized BEC ground state.

---

## 📊 Live Simulation Telemetry & Diagnostics

Both the standard 4-panel spacetime simulation (`main.py`) and the Schwarzschild black hole infall simulation (`blackhole_simulation.py`) calculate real-time diagnostics rendered directly onto the visualization panels:

* **Shannon Spatial Entropy ($H$):** Computes the information entropy of the normalized probability distribution of the wave field ($|\psi|^2$)[cite: 2]:
  $$ H = -\sum p_i \log_2(p_i) $$
  This measures how dispersed or localized the probability mass is across the 3D lattice over time.
* **Effective Heat Dissipation:** Evaluates the thermal and kinetic activity of the wave packet using spatial gradient variances scaled by the effective quantum parameter $\hbar_{\text{eff}}$:
  $$ Q_{\text{dissipation}} = \langle |\nabla \psi|^2 \rangle \cdot \hbar_{\text{eff}} $$
  This provides a comparative thermodynamic metric between high-energy plasma states and low-energy Bose-Einstein Condensates (BECs).