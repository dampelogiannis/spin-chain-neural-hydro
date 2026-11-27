# Flux-Form Neural Hydrodynamics for the 1D Classical XXZ Spin Chain

Learning emergent nonlinear coupled spin–energy hydrodynamics directly from ensemble-averaged microscopic Hamiltonian dynamics, with exact discrete conservation laws enforced by construction.

> **Project Status:** Stage 1 (symplectic simulator & physics tests) and Stage 2 (Local Gibbs data pipeline) complete; Stage 3 (Flux-Form 1D FNO training) and Stage 4 (benchmarks & plots) in progress.

## Problem & Physical Motivation

Consider a periodic ring of $`L`$ classical unit spins $`\vec{S}_i \in S^2`$ ($`|\vec{S}_i| = 1`$, $`L`$ even) governed by the XXZ Hamiltonian and Poisson equations of motion:

```math
H = -\sum_{i=0}^{L-1} \left( S_i^x S_{i+1}^x + S_i^y S_{i+1}^y + \Delta\, S_i^z S_{i+1}^z \right), \qquad \frac{d\vec{S}_i}{dt} = \vec{S}_i \times \vec{H}_{\text{eff}, i}
```

where total $`z`$-magnetization $`M^z = \sum_i S_i^z`$ and total energy $`H = \sum_i e_i`$ are conserved.

* **Why inhomogeneous Local Gibbs quenches:** Linear-response perturbations around $`\beta = 0`$ trivially reduce to constant-coefficient diffusion. Sampling large-amplitude Local Gibbs initial states $`P(\{\vec{S}_i\}) \propto \exp(-\sum_i \beta_i h_i + \sum_i B_i S_i^z)`$ across $`\Delta \in [0.5, 2.5]`$ probes nonlinear diffusivity $`D_{\alpha\beta}(m^z, e)`$ and off-diagonal Onsager spin–heat coupling where no closed-form PDE is known.
* **Target neural operator:** Train a flux-form 1D Fourier Neural Operator $`\mathbf{j}_\theta(\mathbf{u}; \Delta)`$ on ensemble- and block-averaged fields $`\mathbf{u}(x, t) = [m^z(x, t), e(x, t)]`$, evolving states via the finite-volume continuity layer:

```math
\mathbf{u}_i(t + \Delta t_{\text{macro}}) = \mathbf{u}_i(t) - \frac{\Delta t_{\text{macro}}}{\Delta x}\Big(\mathbf{j}_{\theta, i+1/2} - \mathbf{j}_{\theta, i-1/2}\Big)
```

which preserves total $`M^z`$ and $`E`$ to floating-point precision by construction.

## Numerical Verification (Implemented)

* **Symplectic Integrator (`src/simulator.py`):** Batched even–odd sublattice Rodrigues rotations with 4th-order Yoshida splitting (`yoshida4`). Preserves $`|\vec{S}_i|=1`$ and $`H`$ to machine precision (`< 1e-12`), and $`M^z`$ (plus $`\vec{M}`$ at $`\Delta=1`$) to $`\mathcal{O}(\delta t^4)`$.
* **Exact Gibbs Sampler (`src/simulator.py`):** Even–odd Heat-Bath sampler drawing from the conditional $`S^2`$ von Mises–Fisher distribution; verified against the analytical Langevin limit and Gibbs measure stationarity under Hamiltonian flow.
* **Data Pipeline (`src/data.py`, `scripts/generate_data.py`):** Generates `fourier`, `domain_wall`, and `pulse` quenches plus three canonical benchmarks (`isotropic_pulse` at $`\Delta=1.0`$, `easy_axis_pulse` at $`\Delta=2.0`$, `nonlinear_domain_wall` at $`\Delta=1.6`$).

## Quickstart

```bash
pip install -r requirements.txt
python -m pytest -v                              # 9 physics & data verification tests
python scripts/generate_data.py --smoke-test    # ~2s CPU sanity check
python scripts/generate_data.py                 # Full dataset (L=128, N_ens=1024; CUDA recommended)
```

## Repository Layout

```text
├── src/
│   ├── simulator.py       # Batched Yoshida4 XXZ integrator & Heat-Bath Gibbs sampler
│   └── data.py            # Inhomogeneous Local Gibbs profiles, coarse-graining, Dataset
├── scripts/
│   └── generate_data.py   # Train/val/test & canonical benchmark generation
├── tests/
│   ├── test_physics.py    # Conservation, O(dt^4) scaling, continuity, Langevin, Gibbs tests
│   └── test_data.py       # Coarse-graining & trajectory windowing tests
└── requirements.txt