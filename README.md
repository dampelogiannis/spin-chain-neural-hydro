# spin-chain-neural-hydro

Testing where two-field local-equilibrium hydrodynamics holds—and where memory or extra slow modes break it—in the 1D classical XXZ spin chain, using conservative neural operators trained on ensemble-averaged Hamiltonian dynamics.

## Problem & Approach

On a periodic ring of $L$ classical unit spins $\vec{S}_i \in S^2$ ($L$ even, summed over nearest-neighbour bonds $\langle i, j \rangle$):

$$
H = -\sum_{\langle i, j \rangle} \big( S_i^x S_j^x + S_i^y S_j^y + \Delta\, S_i^z S_j^z \big), \qquad \frac{d\vec{S}_i}{dt} = \vec{S}_i \times \vec{H}_{\text{eff}, i}
$$

Total $z$-magnetization $M^z = \sum_i S_i^z$ and total energy $H = \sum_i e_i$ are conserved.

In equilibrium, coarse-grained densities $\mathbf{u}(x, t) = [m^z(x, t), e(x, t)]$ fix the local conjugate parameters $(\beta, B)$. Dynamically, a Markovian two-field PDE closure does not hold uniformly across $\Delta \in [0.5, 2.5]$: at low temperature, easy-plane chains ($\Delta < 1$) support an almost-conserved in-plane twist mode, the isotropic ferromagnet ($\Delta = 1$) exhibits superdiffusive transients, and easy-axis chains ($\Delta > 1$) display slow kink relaxation.

We train 1D flux-form operators $`\mathbf{j}_{\theta, i+1/2}(\mathbf{u}_{t-M+1:t}; \Delta)`$ on coarse-grained ensembles initialised from inhomogeneous local Gibbs states $`P \propto \exp(-\sum_i \beta_i h_i + \sum_i B_i S_i^z)`$, advancing densities via finite-volume continuity:

$$
\mathbf{u}_i(t + \Delta t_{\text{macro}}) = \mathbf{u}_i(t) - \frac{\Delta t_{\text{macro}}}{\Delta x}\Big(\mathbf{j}_{\theta, i+1/2} - \mathbf{j}_{\theta, i-1/2}\Big)
$$

### Data & Baselines
* **Finite-ensemble SNR & noise floor:** Every trajectory averages $`N_{\text{ens}} = 16{,}384`$ chains split into $R=2$ independent replicas. While coarse-grained densities have high signal-to-noise, single-step increments, local currents, and small model-to-model closure gaps operate at much lower SNR; comparing the two replicas gives an exact empirical estimate of the irreducible Monte Carlo noise floor per channel ($m^z$ and $e$), separating true closure error from finite-sample variance.
* **Baseline ladder:** Every model is evaluated between a zero-dynamics `persistence` baseline and the empirical replica `noise_floor`, alongside a closed-form linear Fickian fit $`\mathbf{j} = -D(\Delta)\partial_x\mathbf{u}`$, a strictly local neural constitutive PDE (`LocalConstitutiveNet`, $`\mathbf{j} = -D_\theta(\mathbf{u}, \Delta)\partial_x\mathbf{u}`$), an unconstrained FNO, a mean-projected FNO (global-only conservation), and `FluxFormFNO1D` ($M=1$ vs. $M=4$).
* **Out-of-distribution generalisation:** Training and validation draw $\Delta \in [0.6, 2.2]$ (spanning easy-plane, $\Delta=1$, and easy-axis); `ood_test.pt` holds out $\Delta \in [0.5, 0.6) \cup (2.2, 2.5]$, alongside small-amplitude linear-response pulses and a nonlinear domain-wall benchmark.

## Usage

```bash
pip install -r requirements.txt
python -m pytest -v

# Local CPU smoke pipeline
python scripts/generate_data.py --smoke-test
python scripts/train.py --smoke-test --model flux --history-steps 1 --seed 0
python scripts/train.py --smoke-test --model flux --history-steps 4 --seed 0
python scripts/train.py --smoke-test --model local --history-steps 1 --seed 0

# Full CUDA dataset and 3-seed training
python scripts/generate_data.py
for seed in 0 1 2; do
  python scripts/train.py --model flux --history-steps 1 --seed $seed
  python scripts/train.py --model flux --history-steps 4 --seed $seed
  python scripts/train.py --model local --history-steps 1 --seed $seed
  python scripts/train.py --model projected --history-steps 1 --seed $seed
  python scripts/train.py --model unconstrained --history-steps 1 --seed $seed
done
```

## Layout

```text
├── src/
│   ├── simulator.py       # Yoshida4 XXZ integrator, spin/energy currents, Heat-Bath sampler
│   ├── thermo.py          # Exact S^2 transfer-operator expectations, susceptibility, equilibration
│   ├── data.py            # Local Gibbs profiles, state/flux coarse-graining, Dataset
│   ├── models.py          # FluxFormFNO1D, Unconstrained/ProjectedFNO1D, LocalConstitutiveNet, LinearFick
│   └── losses.py          # Channel-scaled Sobolev H^1 + flux loss, noise floor, persistence
├── scripts/
│   ├── generate_data.py   # Train/val/test, OOD delta split, and benchmark generation
│   └── train.py           # Multi-step rollout + flux-supervised training
├── tests/
│   ├── test_physics.py    # Conservation, O(dt^4) scaling, spin/energy continuity, Gibbs stationarity
│   ├── test_thermo.py     # Transfer operator, adaptive equilibration, replica noise floor
│   ├── test_data.py       # Coarse-graining, windowing, continuity-preserving augmentation
│   └── test_models.py     # Shapes, conservation, locality, flux-gauge pinning, Fick recovery
└── requirements.txt
```

## references

* A. Das, K. Damle, A. Dhar, D. A. Huse, M. Kulkarni, C. B. Mendl, H. Spohn, *Nonlinear fluctuating hydrodynamics for the classical XXZ spin chain*, J. Stat. Phys. **180**, 292 (2020).
* A. J. McRoberts, T. Bilitewski, M. Haque, R. Moessner, *Anomalous dynamics and equilibration in the classical Heisenberg chain*, Phys. Rev. B **105**, L100403 (2022).
* J. De Nardis, S. Gopalakrishnan, R. Vasseur, B. Ware, *Subdiffusive hydrodynamics of nearly integrable anisotropic spin chains*, PNAS **119**, e2202823119 (2022).
* Y. Kharkov et al., *Discovering hydrodynamic equations of many-body quantum systems*, arXiv:2111.02385 (2021).
* Z. Li et al., *Fourier Neural Operator for parametric partial differential equations*, ICLR (2021).
* H. Yu, X. Tian, W. E, Q. Li, *OnsagerNet: Learning stable and interpretable dynamics using a generalized Onsager principle*, Phys. Rev. Fluids **6**, 114402 (2021).
* N. McGreivy, A. Hakim, *Weak baselines and reporting biases lead to overoptimism in machine learning for fluid-related partial differential equations*, Nat. Mach. Intell. **6**, 1256 (2024).
