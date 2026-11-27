# Flux-Form Neural Hydrodynamics for the 1D Classical XXZ Spin Chain

Data-driven learning of emergent nonlinear hydrodynamic closures from ensemble-averaged microscopic dynamics in the 1D classical XXZ spin chain.

## Mathematical Formulation

### Microscopic System
Consider $L$ classical unit spins $\vec{S}_i \in S^2$ ($|\vec{S}_i| = 1$, $L$ even) on a periodic ring with Hamiltonian
$$H = -\sum_{i=0}^{L-1} \left( S_i^x S_{i+1}^x + S_i^y S_{i+1}^y + \Delta\, S_i^z S_{i+1}^z \right),$$
evolving under Hamiltonian Poisson dynamics
$$\frac{d\vec{S}_i}{dt} = \vec{S}_i \times \vec{H}_{\text{eff}, i}, \qquad \vec{H}_{\text{eff}, i} = \left(S_{i-1}^x + S_{i+1}^x,\; S_{i-1}^y + S_{i+1}^y,\; \Delta(S_{i-1}^z + S_{i+1}^z)\right).$$

Total $z$-magnetization $M^z = \sum_i S_i^z$ and energy $H = \sum_i e_i$ are locally conserved, with site-symmetric energy density $e_i = \frac{1}{2}(h_{i-1} + h_i)$ and microscopic spin current $J^z_{i+1/2} = S_i^y S_{i+1}^x - S_i^x S_{i+1}^y$ satisfying $\partial_t S_i^z + (J^z_{i+1/2} - J^z_{i-1/2}) = 0$.

### Inhomogeneous Local Gibbs Ensembles & Coarse-Graining
To probe nonlinear coupled spin–energy transport beyond linear response, initial microstates are sampled from large-amplitude inhomogeneous Local Gibbs states:
$$P(\{\vec{S}_i\}) \propto \exp\!\left(-\sum_{i=0}^{L-1} \beta_i h_i + \sum_{i=0}^{L-1} B_i S_i^z\right),$$
parameterized by smooth periodic profiles $(\beta_i, B_i)$ across three families (`fourier`, `domain_wall`, `pulse`) and anisotropy $\Delta \in [0.5, 2.5]$. Ensembles of $N_{\text{ens}}$ trajectories are evolved microscopically, ensemble-averaged, and block-averaged (block size $b$) into macroscopic conserved fields $\mathbf{u}(x, t) = [m^z(x, t), e(x, t)] \in \mathbb{R}^{2 \times N_x}$ ($N_x = L/b$).

### Target Operator Learning Problem *(In Progress)*
The objective is to learn a flux-form 1D Fourier Neural Operator $\mathbf{j}_\theta$ predicting macroscopic inter-cell currents from history windows of $\mathbf{u}$ and $\Delta$, updated via the discrete continuity equation
$$\mathbf{u}_i(t + \Delta t_{\text{macro}}) = \mathbf{u}_i(t) - \frac{\Delta t_{\text{macro}}}{\Delta x}\Big(\mathbf{j}_{\theta, i+1/2} - \mathbf{j}_{\theta, i-1/2}\Big),$$
preserving $\sum_x m^z$ and $\sum_x e$ to floating-point precision by construction.

---

## Numerical Implementation

* **Symplectic Integrator (`src/simulator.py`):** Batched even–odd sublattice splitting using exact Rodrigues rotations, composed to 4th order via Yoshida weights (`yoshida4`). Preserves $|\vec{S}_i| = 1$ and total energy $H$ to machine precision, and $M^z$ (plus $\vec{M}$ at $\Delta = 1$) to $\mathcal{O}(\delta t^4)$.
* **Gibbs Sampler (`src/simulator.py`):** Exact even–odd Heat-Bath sampler drawing from the $S^2$ von Mises–Fisher conditional distribution.
* **Data Pipeline (`src/data.py`, `scripts/generate_data.py`):** Generates train/val/test splits and three fixed physical benchmarks (`isotropic_pulse` at $\Delta=1.0$, `easy_axis_pulse` at $\Delta=2.0$, `nonlinear_domain_wall` at $\Delta=1.6$).

---

## Repository Structure

```text
├── src/
│   ├── simulator.py         # Batched Yoshida4 XXZ integrator & Heat-Bath Gibbs sampler
│   └── data.py              # Local Gibbs profile generators, coarse-graining, Dataset class
├── scripts/
│   └── generate_data.py     # Dataset & benchmark generation CLI
├── tests/
│   ├── test_physics.py      # Conservation, O(dt^4) scaling, continuity, Langevin, Gibbs stationarity
│   └── test_data.py         # Coarse-graining & dataset slicing tests
└── requirements.txt