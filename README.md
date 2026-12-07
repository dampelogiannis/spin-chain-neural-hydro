# spin-chain-neural-hydro

Learning effective coarse-grained dynamics from noisy microscopic simulations — and testing when neural operators genuinely beat simple PDE baselines in the 1D classical XXZ spin chain.

## Overview

A guiding principle of emergent hydrodynamics is a drastic reduction of degrees of freedom: fast microscopic fluctuations relax locally on short timescales, leaving the slow, long-wavelength evolution governed by a handful of effective macro-variables. In statistical mechanics, these are the extensive conserved quantities. We consider the 1D classical XXZ spin chain, where only two densities are conserved: $z$-magnetization $m^z(x, t)$ and energy $e(x, t)$. When local thermal equilibrium holds, $\mathbf{u}(x, t) = [m^z, e]$ obeys a closed conservation law $\partial_t \mathbf{u} + \partial_x \mathbf{j}(\mathbf{u}) = 0$. Across anisotropy $\Delta \in [0.5, 2.5]$, omitted slow modes, superdiffusive transients, and steep gradients can break that two-field reduction.

We generate microscopic ground truth from `16,384`-chain ensembles ($L = 128$ spins, with a replica `noise_floor`), coarse-grain to `64` fluid cells, train on 8-step windows ($\Delta t_{\text{macro}} = 0.5$), and benchmark conservative neural flux operators ($M = 1$ vs. $M = 4$ history steps) against linear and local PDE baselines over **77 autoregressive steps** ($t = 1.5 \to 40.0$), **231-step ($3\times$ horizon)** stability checks, and independent equilibrium **Green–Kubo** transport tests.

### Results at a Glance (77-Step Rollouts, 3 Seeds `mean ± std`)

| Model | Params | In-Dist Mean MSE | In-Dist Median MSE | OOD $\Delta$ Mean MSE | Nonlinear Wall MSE | Max $\lvert\Delta\langle\mathbf{u}\rangle\rvert$ |
|---|---:|---:|---:|---:|---:|---:|
| `noise_floor` *(MC floor)* | — | `8.32e-06` | `8.32e-06` | `9.20e-06` | `2.89e-06` | `0.00e+00` |
| `persistence` *(no change)* | 0 | `4.70e-03` | `3.72e-03` | `4.64e-03` | `5.41e-03` | `0.00e+00` |
| `linear_fick` *(linear PDE)* | 12 | `1.13e-03` | `6.48e-04` | `2.86e-03` | `3.45e-03` | `2.38e-07` |
| `local_M1` *(local neural PDE)* | 8.8k | `2.58e-04 ± 1.2e-05` | `1.60e-04 ± 9.6e-06` | `4.81e-04 ± 6.3e-05` | `4.21e-04 ± 4.5e-05` | `2.38e-07` |
| `unconstrained_M1` *(FNO)* | 113k | `2.02e-04 ± 2.9e-05` | `1.21e-04 ± 3.1e-05` | `2.83e-04 ± 1.5e-05` | `1.42e-04 ± 6.3e-05` | `1.92e-02` |
| `projected_M1` *(mean-proj FNO)* | 113k | `1.88e-04 ± 3.7e-05` | `9.12e-05 ± 2.4e-06` | `2.67e-04 ± 6.7e-05` | `1.31e-04 ± 5.6e-05` | `2.38e-07` |
| `flux_M1` *(flux FNO, M=1)* | 113k | `1.72e-04 ± 3.7e-05` | `9.39e-05 ± 3.8e-05` | **`2.00e-04 ± 2.0e-05`** | `1.22e-04 ± 3.8e-05` | `2.38e-07` |
| **`flux_M4`** *(flux FNO, M=4)* | 113k | **`1.55e-04 ± 4.5e-05`** | **`7.41e-05 ± 1.2e-05`** | `2.11e-04 ± 4.6e-05` | **`8.71e-05 ± 5.4e-05`** | `2.38e-07` |

![Linearized dispersion and canonical physics benchmarks](figures/dispersion_and_benchmarks.png)

![Training curves and extended horizon rollout stability](figures/training_and_stability.png)

### Main Results (3 Seeds, `mean ± std`)
* **When simple/local PDEs beat large neural operators — and when they don't:** On weak near-equilibrium perturbations, a **12-parameter linear diffusion fit** (`linear_fick`, running **3.5× faster** than FNO) and an **8.8k-parameter local neural PDE** (`local_M1`) sit within `1.3×–1.4×` of the Monte Carlo `noise_floor`, outperforming `113k`-parameter FNOs. On smooth long-wavelength waves, `local_M1` and FNOs tie. `FluxFormFNO1D` earns its capacity specifically on **steep coupled shocks, localized pulses, and out-of-distribution $\Delta$**, cutting rollout MSE by **4.8× vs. `local_M1`** and **40× vs. `linear_fick`** on nonlinear domain walls and by **2.4× vs. `local_M1`** on unseen $\Delta$ (while running **~77×–92× faster** than the `16,384`-chain microscopic ensemble).
* **Where short-term memory ($M = 4$ vs. $M = 1$) helps:** Conditioning on 4 past frames (`flux_M4`) beats the memoryless operator (`flux_M1`) on **24 of 30 (`80%`)** held-out in-distribution trajectories, lowering **median trajectory MSE by 21%** (`-24%` on domain walls, `-23%` on pulses),  while tying statistically on smooth waves and unseen $\Delta$ extrapolation.
* **Catching noise-floor overfitting & stabilizing long rollouts:** Monitoring 8-step vs. 77-step validation curves reveals that `113k`-parameter FNOs cross below the Monte Carlo sampling `noise_floor` on training windows after ~Epoch 6; without local flux conservation (`projected_M1`), late-epoch noise fitting causes **11.8× rollout degradation**, whereas flux continuity (`flux_M1`/`flux_M4`) suppresses compounding (`1.5×–2.4×`) and keeps conservation drift at float32 rounding (`~2.4e-7`) across **231 autoregressive steps** ($t \to 117$).
* **Independent physics verification (Green–Kubo & Onsager):** Tested on uniform equilibrium states never seen in training — with zero thermodynamic constraints in the loss — linearized models recover **Onsager reciprocity to 1.2%–5.2%** across isotropic and easy-plane states, decouple spin and heat at zero field ($B = 0$), and capture the counter-intuitive **negative spin diffusivity diagonal ($D_{mm}^{\text{GK}} = -0.55$)** in magnetized easy-axis states (`local_M1`: `-0.59`, `flux_M1`: `-0.30`).

### How It Works & Model Ladder
1. **Microscopic ground truth & noise floor:** Sample `16,384` independent 128-spin chains from verified local-equilibrium Gibbs states (checked against exact $S^2$ transfer operators) and evolve for `800` symplectic steps ($\mathrm{d}t = 0.05$). Splitting into $R = 2$ independent `8,192`-chain replicas measures the irreducible Monte Carlo sampling variance (`noise_floor`) for both states and currents.
2. **Coarse-graining:** Block-average pairs of spins into `64` fluid cells ($\Delta x = 2$) every 10 microscopic steps ($\Delta t_{\text{macro}} = 0.5$, `80` steps total), recording conserved densities $[m^z, e]$ and exact time-averaged inter-cell currents $[j^z, j^E]$.
3. **Structured baseline ladder:** Every model is bracketed between `persistence` (predict no change) and `noise_floor` (theoretical optimum), isolating one design choice per step:
   * **`linear_fick`** *(12 params)*: Constant coupled diffusion $\mathbf{j} = -D(\Delta)\partial_x\mathbf{u}$ (quadratic in $\Delta$), fit by closed-form least squares and evolved with 4 finite-volume sub-steps.
   * **`local_M1`** (`LocalConstitutiveNet`, *8.8k params*): Strictly local nonlinear PDE $\mathbf{j} = -D_\theta(\mathbf{u}, \Delta)\partial_x\mathbf{u}$ using the same 4-substep integrator and an eigenvalue-bounded $2 \times 2$ parameterization that freely permits negative diagonals ($D_{mm} < 0$) while guaranteeing parabolic stability.
   * **`unconstrained_M1` & `projected_M1`** (`UnconstrainedFNO1D`, *113k params*): Global 1D FNOs predicting cell tendencies directly, without conservation or with global spatial-mean subtraction only.
   * **`flux_M1` & `flux_M4`** (`FluxFormFNO1D`, *113k params*): Conservative staggered-flux 1D FNOs predicting inter-cell currents from $M = 1$ vs. $M = 4$ past frames, trained on 8-step rollouts and selected by channel-balanced 77-step validation error.

---

## Microscopic Model & Mesoscopic Closure

On a periodic ring of $L = 128$ classical unit spins $\vec{S}_i \in S^2$ with nearest-neighbour interaction $\langle i, j \rangle$:

$$
H = -\sum_{\langle i, j \rangle} \big( S_i^x S_j^x + S_i^y S_j^y + \Delta\, S_i^z S_j^z \big), \qquad \frac{d\vec{S}_i}{dt} = \vec{S}_i \times \vec{H}_{\text{eff}, i}
$$

Total magnetization $M^z = \sum_i S_i^z$ and total energy $H = \sum_i e_i$ are conserved. Under global spin reflection $(S_i^x, S_i^y, S_i^z) \mapsto (S_i^x, -S_i^y, S_i^z)$, both $H$ and $M^z$ are even whereas microscopic spin and energy currents are odd; expectation values of both currents therefore vanish in any homogeneous Gibbs state, so two-field hydrodynamics has no Euler term and starts at diffusive order.

Varying $\Delta \in [0.5, 2.5]$ spans three distinct dynamical regimes of this non-integrable chain:
* **Easy-plane ($\Delta < 1$):** At low temperatures, in-plane phase twist acts as an almost-conserved third slow field supporting propagating spin-wave ("sound") modes before crossing over to diffusion at higher temperatures (Das et al., 2020).
* **Isotropic ferromagnet ($\Delta = 1$):** Exhibits anomalous spin superdiffusion or an unusually slow crossover toward normal diffusion (McRoberts et al., 2022).
* **Easy-axis ($\Delta > 1$):** Bulk transport at moderate temperatures is diffusive (Das et al., 2020), while steep domain walls relax slowly and finite magnetization ($B \neq 0$) induces strong thermomagnetic cross-coupling between $m^z$ and $e$.

Trajectories start from inhomogeneous local Gibbs states $P \propto \exp(-\sum_i \beta_i h_i + \sum_i B_i S_i^z)$ — verified for equilibration ($\chi^2/\text{dof} < 2$) against exact finite-ring $S^2$ transfer operators — and are coarse-grained into $N_x = 64$ cells ($\Delta x = 2$). Conservative models predict staggered inter-cell fluxes $\mathbf{j}_{\theta, i+1/2}$ and step forward via exact finite-volume continuity:

$$
\mathbf{u}_i(t + \Delta t_{\text{macro}}) = \mathbf{u}_i(t) - \frac{\Delta t_{\text{macro}}}{\Delta x}\Big(\mathbf{j}_{\theta, i+1/2} - \mathbf{j}_{\theta, i-1/2}\Big)
$$

---

## Detailed Results (Tesla T4 GPU, 3 Seeds `mean ± std`)

All models receive ground-truth history up to $t_0 = 1.5$ and roll forward **77 macroscopic steps** ($t = 2.0 \to 40.0$) autoregressively without access to microscopic data. Error bars report unbiased sample standard deviations across 3 training seeds.

### 1. Held-Out In-Distribution & Out-of-Distribution Rollouts

Training and validation draw $\Delta \in [0.6, 2.2]$ across Fourier waves, localized pulses, and sharp domain walls; `ood_test` evaluates extrapolation to unseen anisotropy bands $\Delta \in [0.5, 0.6) \cup (2.2, 2.5]$. `Flux MSE` scores predicted currents directly against held-out microscopic inter-cell currents.

#### In-Distribution Test ($\Delta \in [0.6, 2.2]$, 30 trajectories, 77 steps)

| Model | Seeds | MSE ($m^z$) | MSE ($e$) | Mean MSE | Median MSE | Flux MSE | Max $\lvert\Delta\langle\mathbf{u}\rangle\rvert$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `noise_floor` | — | `8.913e-06` | `7.730e-06` | `8.322e-06` | `8.322e-06` | `8.263e-06` | `0.00e+00` |
| `persistence` | — | `6.080e-03` | `3.310e-03` | `4.695e-03` | `3.718e-03` | `1.124e-03` | `0.00e+00` |
| `linear_fick` | 1 | `1.205e-03` | `1.046e-03` | `1.125e-03` | `6.481e-04` | `3.696e-04` | `2.38e-07` |
| `local_M1` | 3 | `3.250e-04 ± 2.1e-05` | `1.920e-04 ± 9.0e-06` | `2.585e-04 ± 1.2e-05` | `1.605e-04 ± 9.6e-06` | `1.977e-04 ± 1.1e-06` | `2.38e-07` |
| `unconstrained_M1` | 3 | `2.972e-04 ± 5.5e-05` | `1.058e-04 ± 1.5e-05` | `2.015e-04 ± 2.9e-05` | `1.208e-04 ± 3.1e-05` | — | `1.92e-02` |
| `projected_M1` | 3 | `2.997e-04 ± 7.4e-05` | `7.721e-05 ± 5.8e-06` | `1.885e-04 ± 3.7e-05` | `9.120e-05 ± 2.4e-06` | — | `2.38e-07` |
| `flux_M1` | 3 | `2.697e-04 ± 5.5e-05` | `7.375e-05 ± 1.9e-05` | `1.717e-04 ± 3.7e-05` | `9.387e-05 ± 3.8e-05` | `7.869e-05 ± 1.2e-05` | `2.38e-07` |
| **`flux_M4`** | 3 | **`2.473e-04 ± 8.5e-05`** | **`6.345e-05 ± 8.0e-06`** | **`1.554e-04 ± 4.5e-05`** | **`7.410e-05 ± 1.2e-05`** | **`7.853e-05 ± 1.4e-05`** | `2.38e-07` |

#### Out-of-Distribution $\Delta$ Extrapolation ($\Delta \in [0.5, 0.6) \cup (2.2, 2.5]$, 30 trajectories, 77 steps)

| Model | Seeds | MSE ($m^z$) | MSE ($e$) | Mean MSE | Median MSE | Flux MSE | Max $\lvert\Delta\langle\mathbf{u}\rangle\rvert$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `noise_floor` | — | `7.904e-06` | `1.050e-05` | `9.204e-06` | `9.204e-06` | `9.356e-06` | `0.00e+00` |
| `persistence` | — | `6.234e-03` | `3.052e-03` | `4.643e-03` | `3.533e-03` | `1.625e-03` | `0.00e+00` |
| `linear_fick` | 1 | `3.480e-03` | `2.232e-03` | `2.856e-03` | `6.182e-04` | `6.031e-04` | `2.38e-07` |
| `local_M1` | 3 | `4.245e-04 ± 1.6e-05` | `5.383e-04 ± 1.2e-04` | `4.814e-04 ± 6.3e-05` | `2.492e-04 ± 4.9e-06` | `3.365e-04 ± 1.4e-05` | `2.38e-07` |
| `unconstrained_M1` | 3 | `3.920e-04 ± 3.0e-05` | `1.740e-04 ± 3.1e-05` | `2.830e-04 ± 1.5e-05` | `2.259e-04 ± 4.8e-05` | — | `2.78e-02` |
| `projected_M1` | 3 | `3.952e-04 ± 1.1e-04` | `1.392e-04 ± 2.8e-05` | `2.672e-04 ± 6.7e-05` | `1.975e-04 ± 2.9e-05` | — | `2.38e-07` |
| `flux_M4` | 3 | `3.125e-04 ± 7.8e-05` | **`1.094e-04 ± 1.5e-05`** | `2.110e-04 ± 4.6e-05` | `1.813e-04 ± 2.1e-05` | `1.343e-04 ± 3.5e-05` | `2.38e-07` |
| **`flux_M1`** | 3 | **`2.837e-04 ± 5.2e-05`** | `1.172e-04 ± 1.9e-05` | **`2.005e-04 ± 2.0e-05`** | **`1.723e-04 ± 1.4e-05`** | **`1.275e-04 ± 9.4e-06`** | `1.99e-07` |

In physical root-mean-square (`RMS`) units (`m^z` in `[-1, 1]`, `e` in `[-2, 0]`), `flux_M4` tracks 77-step in-distribution trajectories to **`0.0157` RMS on $m^z$** and **`0.0080` RMS on $e$** (vs. `0.078` / `0.058` for `persistence` and `0.0030` / `0.0028` for `noise_floor`), while reducing physical current `Flux MSE` by **93%** (`7.85e-5` vs. `1.12e-3`). Breaking errors down by profile family clarifies *where* non-local operators help: on smooth `fourier` waves, `local_M1` (`2.32e-4`) and `flux_M1` (`2.40e-4`) tie; `flux_M4` wins specifically on steep `domain_wall` (`1.26e-4` vs. `3.47e-4` for `local_M1`) and localized `pulse` (`8.44e-5` vs. `1.96e-4`) trajectories.

![Memory improvement across anisotropy and inverse temperature](figures/closure_gap_map.png)

> **Reading Figure 1:** Each point is one 77-step held-out trajectory (outside gray dashed lines = OOD $\Delta$), colored by the MSE reduction of 4-frame history (`M=4`) over memoryless (`M=1`) in units of the Monte Carlo noise floor $(\mathrm{MSE}_{M=1} - \mathrm{MSE}_{M=4}) / \sigma_{\mathrm{MC}}^2$. Within `[0.6, 2.2]`, `flux_M4` outperforms `flux_M1` on **24 of 30 trajectories (`80%` win rate; `+17.9%` trimmed mean gain)**, peaking near the cold isotropic point ($\Delta \approx 1.0, \bar{\beta} \approx 1.65$) where spin transport relaxes anomalously slowly. Outside the training $\Delta$ band, `M=1` and `M=4` perform comparably (`13/30` wins).

---

### 2. Canonical Benchmarks: Weak Linear Pulses vs. Nonlinear Domain Walls

We evaluate four controlled test cases at double ensemble size ($N_{\text{ens}} = 32{,}768$): three **small-amplitude linear-response spin pulses** ($\delta B = 0.15 \ll T$, 3×–15× weaker than training amplitudes) and one **large-amplitude coupled spin–temperature domain wall** ($\Delta = 1.6$):

| Benchmark ($\Delta$) | `noise_floor` | `persistence` | `linear_fick` | `local_M1` | `flux_M1` | `flux_M4` | `projected_M1` | `unconstrained_M1` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `linear_easy_plane` (`0.7`) | `4.96e-06` | `9.52e-05` | **`7.07e-06`** | `7.72e-06 ± 1e-07` | `1.54e-05 ± 7e-07` | `1.38e-05 ± 1.0e-06` | `1.10e-05 ± 5e-07` | `2.37e-05 ± 1.1e-05` |
| `linear_isotropic` (`1.0`) | `4.10e-06` | `7.88e-05` | `7.98e-06` | **`5.23e-06 ± 3e-07`** | `1.32e-05 ± 2.7e-06` | `1.12e-05 ± 9e-07` | `1.40e-05 ± 5.2e-06` | `3.57e-05 ± 2.0e-05` |
| `linear_easy_axis` (`2.0`) | `9.95e-06` | `1.35e-05` | `7.85e-06` | `1.21e-05 ± 7e-07` | **`6.81e-06 ± 1.2e-06`** | `7.03e-06 ± 1.0e-06` | `8.16e-06 ± 7e-07` | `2.60e-05 ± 2.6e-05` |
| `nonlinear_domain_wall` (`1.6`) | `2.89e-06` | `5.41e-03` | `3.45e-03` | `4.21e-04 ± 4.5e-05` | `1.22e-04 ± 3.8e-05` | **`8.71e-05 ± 5.4e-05`** | `1.31e-04 ± 5.6e-05` | `1.42e-04 ± 6.3e-05` |

> **Reading the Benchmark Plot (top, first figure) — Linear Regime Boundary (Middle) vs. Nonlinear Shock (Right):**
> * **Left (3-Seed Linearized Dispersion):** Mode decay rate vs. wavenumber $\tilde{k}$ around uniform magnetized equilibrium ($\beta = 1.2, B = 0.4$). Long-wavelength modes follow diffusive $k^2$ scaling near $\Delta = 1.0$ ($z_{\text{eff}} = 1.97 \pm 0.06$), while the sharp dip at $\tilde{k} \approx 0.52$ ($m = 12$) marks the 12-mode Fourier cutoff where `SpectralConv1d` hands off to its pointwise path.
> * **Middle (Weak cold pulses, $\delta B = 0.15, \beta = 1.8$):** Because training profiles only use larger field swings ($\ge 0.5$), `local_M1` (`-.`, whose $-\!D_\theta\partial_x\mathbf{u}$ form automatically scales linearly with small slopes) tracks closer to the microscopic curves and achieves near-noise-floor MSE (`5.2e-6`–`7.7e-6`), whereas FNOs (`--` `M=1`, `:` `M=4`) over-smooth weak pulses. At cold easy-plane $\Delta = 0.7$ (solid blue), true width grows quadratically ($\propto t^2$) due to ballistic XY spin waves omitted by any two-field $[m^z, e]$ closure.
> * **Right (Coupled nonlinear domain wall, $\Delta = 1.6$, 3-seed mean at $T = 40.0$):** Heat rushing into the cold magnetized plateau partially demagnetizes it (`0.84 -> 0.79`, black solid). Constant-$D$ `Linear Fick` (`3.45e-3`) misses plateau relaxation completely; `Local MLP` (`4.21e-4`, red `-.`) captures half the drop; `Flux FNO` (`flux_M1` `1.22e-4`, `flux_M4` **`8.71e-5`** — **4.8× lower MSE** than `local_M1` and **40× lower** than `linear_fick`) matches the full profile closely.

---

### 3. Independent Physics Verification: Equilibrium Green–Kubo & Onsager Symmetry

To verify that models learned genuine transport laws rather than curve-fitting rollout shapes, we linearize each trained operator around uniform equilibria ($\beta = 1.2$, both unmagnetized $B = 0$ and magnetized $B = 0.4$) to extract its $2 \times 2$ diffusivity matrix $D_{\text{eff}}$ and implied Onsager matrix $L = D_{\text{eff}}\chi$, and compare against independent equilibrium **Green–Kubo** current-correlation integrals ($t_{\max} = 15$, `4,096` chains × 4 replicas):

| Equilibrium State ($\beta = 1.2$) | Model (`flux_M1` / `flux_M4` / `local_M1`) | Green–Kubo Rel. Err. $\lVert D_{\text{eff}} - D^{\text{GK}}\rVert_F / \lVert D^{\text{GK}}\rVert_F$ | Onsager Reciprocity Err. $\lvert L_{01} - L_{10}\rvert / \lVert L\rVert_F$ | Min Sym. Eig. $\lambda_{\min}(L_{\text{sym}})$ |
|---|---|---:|---:|---:|
| Unmagnetized ($\Delta = 1.00, B = 0.0$) | `flux_M1` / `flux_M4` / `local_M1` | `31.6%` / `24.7%` / **`11.9%`** | `4.5%` / **`4.3%`** / `4.9%` | `+0.93` / `+0.86` / `+0.64` |
| Easy-plane ($\Delta = 0.75, B = 0.4$) | `flux_M1` / `flux_M4` / `local_M1` | `54.6%` / `51.8%` / **`15.2%`** | `3.3%` / `3.4%` / **`1.3%`** | `+0.63` / `+0.62` / `+0.44` |
| Isotropic ($\Delta = 1.00, B = 0.4$) | `flux_M1` / `flux_M4` / `local_M1` | `24.6%` / `25.7%` / **`14.6%`** | `1.7%` / `5.2%` / **`1.2%`** | `+0.66` / `+0.67` / `+0.44` |
| Easy-axis ($\Delta = 1.80, B = 0.4$) | `flux_M1` / `flux_M4` / `local_M1` | **`17.3%`** / `20.3%` / `23.8%` | `8.8%` / **`4.9%`** / `9.2%` | `+0.07` / `+0.10` / `+0.01` |

![Onsager and Green-Kubo transport matrix comparison](figures/onsager_consistency.png)

> **Reading Figure 3:** Blue bars show equilibrium **Green–Kubo** diffusivities ($D_{mm}, D_{me}, D_{em}, D_{ee}$); orange/green (`Flux FNO`) and red (`Local MLP`) come from tiny $10^{-5}$ perturbations of the trained models around flat equilibrium (`mean ± std` over 3 seeds).
> * **Unmagnetized symmetry ($B = 0$, far left):** Exact spin-inversion symmetry requires vanishing spin–heat cross-drag ($D_{me} = D_{em} = 0$), which all models recover cleanly from symmetry-augmented data.
> * **Near-equilibrium precision ($\Delta \le 1$, middle panels):** Because `local_M1` enforces $\mathbf{j} = -D_\theta(\mathbf{u})\partial_x\mathbf{u}$ structurally, it matches equilibrium Green–Kubo within **12%–15%** and satisfies Onsager reciprocity to **1.2%–1.3%** without thermodynamic constraints, whereas FNOs trained only on large-amplitude waves overestimate $D_{mm}$ in the zero-slope limit.
> * **Negative diagonal spin diffusivity ($\Delta = 1.8$, far right):** Strong spin–energy coupling drives the diagonal spin entry **negative** ($D_{mm}^{\text{GK}} = -0.55 \pm 0.01$, while matrix eigenvalues stay positive at `+0.29, +3.95`). Both `Local MLP` (`-0.59 ± 0.10`) and `Flux FNO` (`-0.30 ± 0.02`) discover this negative diagonal and all four matrix signs purely from trajectory data.

---

### 4. Overfitting Diagnostics, Passivity Scan & $3\times$ Horizon Stability

> **Reading the Training & Stability Plot (top, second figure) — Detecting Noise-Floor Memorization & Long-Time Stability:**
> * **Left & Middle (8-Step vs. 77-Step Learning Curves):** Around **Epoch 5–7**, the `113k`-parameter FNOs' 8-step training error (dashed) drops **below the `8.2e-6` Monte Carlo noise floor**, meaning additional epochs fit sampling noise rather than signal. On 77-step rollouts (middle), fitting that noise causes global-mean `projected_M1` (purple) to **degrade 11.8×** by Epoch 30, whereas local flux continuity (`flux_M1` `2.4×`, `flux_M4` `1.5×`) strongly damps error accumulation, and `8.8k`-parameter `local_M1` (red) exhibits **zero overfitting** (`train/val = 1.01`). Selecting checkpoints via 77-step validation error (`val.pt`) halts FNO training right at Epoch 4–8 before noise memorization begins.
> * **Right ($3\times$ Horizon Free-Flight Rollout, `231` steps to $t = 117$):** Unrolled **3× beyond the $t = 40$ dataset window** (nearly **30× longer** than the 8-step training horizon), **100% of test trajectories across all seeds stay finite**, conserve total spin and energy to float32 precision (`2.4e-7`–`8.7e-7`), and relax smoothly toward spatial uniformity.
> * **27-State Thermodynamic Passivity Scan:** Linearizing across a $3 \times 3 \times 3$ grid of $(\beta, B, \Delta)$ equilibria shows `local_M1` guarantees decaying modes ($\mathrm{Re}\,\omega(k) > 0$) on **100% (`27/27`)** of states, while unconstrained `flux_M1`/`flux_M4` emerge passive on **90.1%–92.6% (`~25/27`)** of states (with mild linear anti-diffusion $\mathrm{Re}\,\omega \approx -0.002$ confined to strongly magnetized $B = 1.0$ corners).

---

### 5. Wall-Clock Runtime Benchmarks (Tesla T4 GPU, 77 Macroscopic Steps)

| Solver ($L = 128 \to N_x = 64$, $t = 2.0 \to 40.0$) | Wall-Clock Time | Speedup vs. Microscopic MC | Speed vs. Coarse FVM PDE |
|---|---:|---:|---:|
| Microscopic Yoshida4 MC ($N_{\text{ens}} = 16{,}384$, `770` microscopic steps, post-equilibration) | `21,095 ms` | `1.0×` | `0.0038×` |
| Coarse 64-cell `LinearFickBaseline` FVM PDE (`substeps = 4`) | `79.4 ms` | `266×` | `1.0×` |
| Coarse 64-cell `FluxFormFNO1D` ($M = 4$, single macro step) | `230.3 ms` | `91.6×` | `0.34×` (`2.9×` slower) |
| Coarse 64-cell `FluxFormFNO1D` ($M = 1$, single macro step) | `274.6 ms` | `76.8×` | `0.29×` (`3.5×` slower) |
| Coarse 64-cell `LocalConstitutiveNet` (`local_M1`, `substeps = 4`) | `420.7 ms` | `50.1×` | `0.19×` (`5.3×` slower) |

Consistent with McGreivy & Hakim (2024), neural operators on a 64-cell 1D grid are **2.9×–3.5× slower** than a lightweight constant-coefficient finite-volume PDE (`79 ms`) — while remaining **~77×–92× faster** than evolving the `16,384`-chain microscopic ensemble (`21.1 s`, excluding initial Gibbs equilibration) and faster than the 4× sub-stepped neural PDE (`local_M1`, `421 ms`). Their value lies in **closure accuracy on steep nonlinear shocks and out-of-distribution regimes**, not raw speed over a linear PDE.

---

## Limitations

1. **Finite ring & horizon ($L = 128$, $t \le 40$):** Resolving asymptotic KPZ ($z = 3/2$) vs. normal diffusion ($z = 2$) scaling in classical spin chains requires $L \sim 10^3\text{–}10^4$ and $t \sim 10^3$ (Das et al., 2020; McRoberts et al., 2022); this dataset probes finite-size mesoscopic dynamics rather than thermodynamic-limit scaling exponents.
2. **Deterministic ensemble-mean closure:** Models forecast ensemble expectations $\langle \mathbf{u}(x, t) \rangle$ rather than the stochastic thermal noise currents of nonlinear fluctuating hydrodynamics.
3. **Training-set amplitude bias on weak linear ripples:** Because training profiles use $O(1)$ field variations ($\ge 0.5$), `113k`-parameter FNOs over-smooth weak linear perturbations ($\delta B = 0.15$) compared to `linear_fick` and `local_M1`, whose $-\!D\partial_x\mathbf{u}$ structure scales linearly as $\partial_x\mathbf{u} \to 0$.
4. **Soft vs. hard thermodynamic passivity:** Without an explicit Onsager-symmetric entropy structure in the FNO flux head, `flux_M1`/`flux_M4` emerge passive across `90%–93%` of equilibrium states but exhibit minor linear anti-diffusion ($\mathrm{Re}\,\omega \approx -0.002$) in strongly magnetized ($B = 1.0$) corners, whereas `local_M1` enforces $\mathrm{Re}\,\lambda_i(D_\theta) > 0$ everywhere.
5. **Box-size coupling of Fourier modes:** Because `SpectralConv1d` indexes integer ring modes $m$, evaluating a trained FNO on a different physical ring length $L' \neq L$ shifts physical wavenumbers $k_m = 2\pi m / L'$ unless spectral weights are rescaled (verified in `tests/test_diagnostics.py`), whereas `local_M1` is strictly invariant to ring length $L$.

---

## Usage

```bash
pip install -r requirements.txt
python -m pytest -v   # 48 unit tests

# Fast local CPU smoke pipeline
python scripts/generate_data.py --smoke-test
python scripts/train.py --smoke-test --model flux --history-steps 1 --seed 0
python scripts/train.py --smoke-test --model flux --history-steps 4 --seed 0
python scripts/train.py --smoke-test --model local --history-steps 1 --seed 0
python scripts/evaluate.py --smoke-test

# Full CUDA dataset, 3-seed training (15 checkpoints), and evaluation
python scripts/generate_data.py
for seed in 0 1 2; do
  python scripts/train.py --model flux --history-steps 1 --epochs 30 --seed $seed
  python scripts/train.py --model flux --history-steps 4 --epochs 30 --seed $seed
  python scripts/train.py --model local --history-steps 1 --epochs 30 --seed $seed
  python scripts/train.py --model projected --history-steps 1 --epochs 30 --seed $seed
  python scripts/train.py --model unconstrained --history-steps 1 --epochs 30 --seed $seed
done
python scripts/evaluate.py
```

## Layout

```text
├── figures/
│   ├── closure_gap_map.png           # Memory gain (M=1 vs M=4) across (Delta, beta)
│   ├── dispersion_and_benchmarks.png # 3-seed dispersion omega(k), weak pulses, nonlinear domain wall
│   ├── onsager_consistency.png       # Learned D_eff vs equilibrium Green-Kubo (B=0 and B=0.4)
│   └── training_and_stability.png    # 8-step vs 77-step learning curves & 3x-horizon rollout check
├── src/
│   ├── simulator.py       # Yoshida4 XXZ integrator, spin/energy currents, Heat-Bath sampler
│   ├── thermo.py          # Exact S^2 transfer-operator expectations, susceptibility, equilibration
│   ├── data.py            # Local Gibbs profiles, state/flux coarse-graining, Dataset
│   ├── models.py          # FluxFormFNO1D, Unconstrained/ProjectedFNO1D, LocalConstitutiveNet, LinearFick
│   ├── losses.py          # Channel-scaled Sobolev H^1 + flux loss, noise floor, persistence
│   └── diagnostics.py     # Equilibrium Green-Kubo, Onsager metrics, dispersion, passivity scan
├── scripts/
│   ├── generate_data.py   # Train/val/test, OOD delta split, and canonical benchmark generation
│   ├── train.py           # Multi-step rollout + flux-supervised training with full-rollout val selection
│   └── evaluate.py        # Multi-seed test/OOD/benchmark eval, Onsager, overfitting & stability checks
├── tests/
│   ├── test_physics.py      # Conservation, O(dt^4) scaling, spin/energy continuity, Gibbs stationarity
│   ├── test_thermo.py       # Transfer operator, adaptive equilibration, replica noise floor
│   ├── test_data.py         # Coarse-graining, windowing, continuity-preserving augmentation
│   ├── test_models.py       # Shapes, conservation, locality, negative-D_mm stability, flux-gauge pinning
│   └── test_diagnostics.py  # Susceptibility, Green-Kubo reciprocity, M>1 dispersion, passivity scan
└── requirements.txt
```

## References

* A. Das, K. Damle, A. Dhar, D. A. Huse, M. Kulkarni, C. B. Mendl, H. Spohn, *Nonlinear fluctuating hydrodynamics for the classical XXZ spin chain*, J. Stat. Phys. **180**, 292 (2020).
* A. J. McRoberts, T. Bilitewski, M. Haque, R. Moessner, *Anomalous dynamics and equilibration in the classical Heisenberg chain*, Phys. Rev. B **105**, L100403 (2022).
* J. De Nardis, S. Gopalakrishnan, R. Vasseur, B. Ware, *Subdiffusive hydrodynamics of nearly integrable anisotropic spin chains*, PNAS **119**, e2202823119 (2022).
* Y. Kharkov, O. Shtanko, A. Seif, P. Bienias, M. Van Regemortel, M. Hafezi, A. V. Gorshkov, *Discovering hydrodynamic equations of many-body quantum systems*, arXiv:2111.02385 (2021).
* Z. Li et al., *Fourier Neural Operator for parametric partial differential equations*, ICLR (2021).
* H. Yu, X. Tian, W. E, Q. Li, *OnsagerNet: Learning stable and interpretable dynamics using a generalized Onsager principle*, Phys. Rev. Fluids **6**, 114402 (2021).
* N. McGreivy, A. Hakim, *Weak baselines and reporting biases lead to overoptimism in machine learning for fluid-related partial differential equations*, Nat. Mach. Intell. **6**, 1256 (2024).