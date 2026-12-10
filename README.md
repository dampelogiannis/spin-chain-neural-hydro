# spin-chain-neural-hydro

Learning effective coarse-grained dynamics from noisy microscopic simulations — and testing when neural operators genuinely beat analytical and local PDE baselines in the 1D classical XXZ spin chain.

## Overview

A guiding principle of emergent hydrodynamics is a drastic reduction of degrees of freedom: fast microscopic fluctuations relax locally on short timescales, leaving the slow, long-wavelength evolution governed by a handful of effective macro-variables. In statistical mechanics, these are the extensive conserved quantities. We consider the 1D classical XXZ spin chain, where only two densities are conserved: $z$-magnetization $m^z(x, t)$ and energy $e(x, t)$. When local thermal equilibrium holds, $\mathbf{u}(x, t) = [m^z, e]$ obeys a closed conservation law $\partial_t \mathbf{u} + \partial_x \mathbf{j}(\mathbf{u}) = 0$. Across anisotropy $\Delta \in [0.5, 2.5]$, omitted slow modes, superdiffusive transients, and steep gradients can break that two-field reduction.

We generate microscopic ground truth from `16,384`-chain ensembles ($L = 128$ spins, split into $R = 2$ independent `8,192`-chain replicas for leave-one-out cross-replica `noise_floor` scoring), coarse-grain to `64` fluid cells, train on 8-step windows ($\Delta t_{\text{macro}} = 0.5$), and benchmark conservative neural flux operators ($M = 1$ vs. $M = 4$ history steps; global FNO vs. parameter-matched local stencil CNN) against constant-coefficient, zero-parameter **Green–Kubo**, and learned local nonlinear PDE baselines over **77 autoregressive steps** ($t = 1.5 \to 40.0$), **231-step ($3\times$ horizon)** stability checks, and independent equilibrium **Onsager / Green–Kubo** transport tests.

### Results at a Glance (77-Step Rollouts, 5 Seeds `mean ± std`)

| Model | Params | In-Dist Mean MSE | In-Dist Median MSE | OOD $\Delta$ Mean MSE | Nonlinear Wall MSE | Max $\lvert\Delta\langle\mathbf{u}\rangle\rvert$ |
|---|---:|---:|---:|---:|---:|---:|
| `noise_floor` *(cross-replica MC)* | — | `1.66e-05` | `1.66e-05` | `1.84e-05` | `5.79e-06` | `0.00e+00` |
| `persistence` *(no change)* | 0 | `4.72e-03` | `3.74e-03` | `4.67e-03` | `5.41e-03` | `0.00e+00` |
| `linear_fick` *(linear PDE)* | 12 | `1.14e-03` | `6.62e-04` | `2.87e-03` | `3.46e-03` | `2.38e-07` |
| `gk_pde` *(0-param Green–Kubo PDE)* | 0 | `3.67e-04` | `1.64e-04` | `1.17e-03` | `1.12e-03` | `2.38e-07` |
| `local_M1` *(local neural PDE, M=1)* | 8.8k | `2.76e-04 ± 1.0e-05` | `1.70e-04 ± 7.6e-06` | `4.80e-04 ± 4.4e-05` | `5.32e-04 ± 1.7e-04` | `2.38e-07` |
| `local_M4` *(local neural PDE, M=4)* | 9.2k | `2.61e-04 ± 6.4e-06` | `1.77e-04 ± 1.1e-05` | `4.52e-04 ± 3.8e-05` | `4.62e-04 ± 1.1e-04` | `2.38e-07` |
| `projected_M1` *(mean-proj FNO)* | 113k | `2.46e-04 ± 8.1e-05` | `1.17e-04 ± 1.4e-05` | `3.41e-04 ± 1.4e-04` | `1.39e-04 ± 4.2e-05` | `1.91e-07` |
| `unconstrained_M1` *(FNO)* | 113k | `2.29e-04 ± 2.6e-05` | `1.41e-04 ± 2.5e-05` | `3.11e-04 ± 2.1e-05` | `1.46e-04 ± 4.5e-05` | `1.89e-02` |
| `flux_M1` *(flux FNO, M=1)* | 113k | `1.89e-04 ± 3.0e-05` | `1.11e-04 ± 3.1e-05` | **`2.18e-04 ± 1.4e-05`** | `1.66e-04 ± 8.3e-05` | `2.38e-07` |
| `stencil_M1` *(flux stencil CNN, M=1)* | 108k | `1.76e-04 ± 1.3e-05` | **`6.04e-05 ± 5.7e-06`** | `5.16e-04 ± 1.8e-04` | **`6.24e-05 ± 1.2e-05`** | `2.15e-07` |
| **`flux_M4`** *(flux FNO, M=4)* | 114k | **`1.55e-04 ± 3.7e-05`** | `8.36e-05 ± 1.3e-05` | `2.25e-04 ± 3.3e-05` | `8.30e-05 ± 4.5e-05` | `1.91e-07` |

![Linearized dispersion and canonical physics benchmarks](figures/dispersion_and_benchmarks.png)

![Training curves and extended horizon rollout stability](figures/training_and_stability.png)

### Main Results (5 Seeds, `mean ± std`)
* **Textbook Green–Kubo & 1st-order local PDEs vs. higher-order stencils vs. global FNOs:** Near homogeneous equilibrium (weak pulses), a **zero-parameter equilibrium Green–Kubo PDE** (`gk_pde`) and **1st-order local neural PDE** (`local_M1`) achieve the lowest errors in the benchmark (`1.08e-5`–`1.56e-5`), and `gk_pde` cuts constant-$D$ `linear_fick` error by **67.8% in-distribution** (`28/30` wins, $p = 8.7 \times 10^{-7}$). Far from equilibrium, adding a parameter-matched **strictly local 10-cell stencil CNN** (`stencil_M1`, `108k` params, zero global Fourier modes) cuts `local_M1` median ID MSE by **63.3%** (`6.04e-5` vs. `1.70e-4`, `25/30` wins, $p = 3.2 \times 10^{-4}$) and `gk_pde` error by **17.9×** on the canonical nonlinear domain wall (`6.24e-5` vs. `1.12e-3`) — proving that **higher-order local spatial gradients**, not global non-locality, explain most of the Markovian spatial closure gap on smooth profiles. Global `FluxFormFNO1D` earns its spectral representation on **random steep domain walls** (`flux_M4` `1.33e-4` vs. `stencil_M1` `3.08e-4`), **physical current accuracy** (`8.42e-5` vs. `1.18e-4`), **overall ID Mean MSE** (`1.55e-4`), and **out-of-distribution $\Delta$ extrapolation**, cutting `stencil_M1` OOD MSE by **57.8%** (`2.18e-4` vs. `5.16e-4`, permutation $p = 0.0012$) while running **13.7×–16.1× faster** (`stencil_M1`: **21.2×–25.0× faster**) than an equal-accuracy `982`-chain microscopic ensemble (**83×–128× faster** than the full `16,384`-chain reference ensemble).
* **Where short-term memory ($M = 4$ vs. $M = 1$) helps:** Conditioning on 4 past frames (`flux_M4`) beats the memoryless FNO (`flux_M1`) on **24 of 30 (`80%`)** held-out in-distribution trajectories (exact sign test $p = 0.0014$, paired permutation test $p = 0.0024$), lowering **mean MSE by 17.8%** (95% bootstrap CI `[+6.0%, +31.8%]`) and **median MSE by 28.3%** (95% CI `[+11.6%, +44.3%]`). By contrast, giving 4-step history to a 1st-order diffusivity (`local_M4` vs. `local_M1`) yields only a non-significant `5.3%` ID gain ($p = 0.20$), and `M = 4` vs. `M = 1` ties on unseen $\Delta$ extrapolation (`15/30` wins, $p = 1.00$).
* **Catching noise-floor overfitting & stabilizing long rollouts:** Full 30-epoch 8-step vs. 77-step curves show that `113k`-parameter FNOs drop below the single-mean training sampling variance around Epoch 4–8; without local flux continuity (`projected_M1`), late-epoch noise fitting triggers a **47.0× full-horizon validation blowup** by Epoch 30, whereas staggered flux divergence (`flux_M1` `2.22×`, `flux_M4` `1.48×`) and local convolutions (`stencil_M1` `1.06×`, `local_M1`/`local_M4` `1.03×`–`1.04×`) suppress compounding and keep conservation drift at float32 rounding (`~2.4e-7`) across **231 autoregressive steps** ($t \to 117$).
* **Independent physics verification (Green–Kubo & Onsager):** Linearized around uniform equilibrium states never seen in training — with zero thermodynamic constraints in the loss — all 5 conservative neural models decouple spin and heat at zero field ($B = 0$), satisfy magnetized Frobenius **Onsager reciprocity to 1.5%–11.9%** (`2.5%–18.8%` off-diagonal normalized reciprocity across local/FNO models; `2.0%` Frobenius / `3.0%` off-diagonal for `stencil_M1` in easy-axis), and independently recover the counter-intuitive **negative diagonal spin diffusivity ($D_{mm}^{\text{GK}} = -0.57 \pm 0.01$)** in magnetized easy-axis states (`local_M4`: `-0.58`, `local_M1`: `-0.57`, `stencil_M1`: `-0.51`, `flux_M4`: `-0.26`, `flux_M1`: `-0.23`).

### How It Works & Model Ladder
1. **Microscopic ground truth & cross-replica noise floor:** Sample `16,384` independent 128-spin chains from verified local-equilibrium Gibbs states (initialized via an exact finite-ring transfer-matrix Markov bridge for cold zero-field states and checked against exact $S^2$ transfer operators) and evolve for `800` symplectic steps ($\mathrm{d}t = 0.05$). Splitting into $R = 2$ independent `8,192`-chain replicas enables **leave-one-replica-out evaluation**: rolling out from replica $r$ and scoring against independent replica $r' \neq r$ prevents models from artificially "beating" the noise floor by propagating $t_0$ sampling fluctuations (setting the unbiased cross-replica `noise_floor` at $2\sigma_{\text{MC}}^2 \approx 1.66 \times 10^{-5}$).
2. **Coarse-graining:** Block-average pairs of spins into `64` fluid cells ($\Delta x = 2$) every 10 microscopic steps ($\Delta t_{\text{macro}} = 0.5$, `80` steps total), recording conserved densities $[m^z, e]$ and exact time-averaged inter-cell currents $[j^z, j^E]$.
3. **Structured baseline ladder:** Every model is bracketed between `persistence` (predict no change) and `noise_floor` (theoretical cross-replica optimum), isolating one physical or architectural assumption per step:
   * **`linear_fick`** *(12 params)*: Constant coupled diffusion $\mathbf{j} = -D(\Delta)\partial_x\mathbf{u}$ (quadratic in $\Delta$), fit by closed-form least squares and evolved with 4 finite-volume sub-steps.
   * **`gk_pde`** (`GreenKuboPDEBaseline`, *0 trainable params*): Analytical nonlinear hydrodynamic PDE $\mathbf{j} = -D_{\text{GK}}(\beta(\mathbf{u}), B(\mathbf{u}), \Delta)\partial_x\mathbf{u}$ combining exact $S^2$ transfer-operator thermodynamic inversion $(m^z, e) \mapsto (\beta, B)$ with a precomputed `175`-state equilibrium Green–Kubo transport table, $\mathbb{Z}_2$ spin-flip parity, and 8 finite-volume sub-steps.
   * **`local_M1` & `local_M4`** (`LocalConstitutiveNet`, *8.8k / 9.2k params*): Strictly local 1st-order nonlinear neural PDEs $\mathbf{j} = -D_\theta(\mathbf{u}_{t-M+1:t}, \Delta)\partial_x\mathbf{u}_t$ using 4 sub-steps and an eigenvalue-bounded $2 \times 2$ parameterization that permits negative diagonals ($D_{mm} < 0$) while guaranteeing explicit-Euler Von Neumann stability.
   * **`stencil_M1`** (`FluxFormStencilCNN1D`, *108k params*): Strictly local conservative CNN (4 residual `kernel_size=3` blocks, 10-cell receptive field, zero global Fourier modes) matching FNO parameter count to isolate higher-order local gradient terms from global spatial non-locality.
   * **`unconstrained_M1` & `projected_M1`** (`UnconstrainedFNO1D`, *113k params*): Global 1D FNOs predicting cell tendencies directly, without conservation or with global spatial-mean subtraction only.
   * **`flux_M1` & `flux_M4`** (`FluxFormFNO1D`, *113k / 114k params*): Conservative staggered-flux 1D FNOs predicting inter-cell currents from $M = 1$ vs. $M = 4$ past frames, trained on 8-step rollouts and selected by channel-balanced 77-step validation error.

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

## Detailed Results (Tesla T4 GPU, 5 Seeds `mean ± std`)

All models receive ground-truth history up to $t_0 = 1.5$ ($t_{\text{start}} = 4$) and roll forward **77 macroscopic steps** ($t = 2.0 \to 40.0$) autoregressively without access to microscopic data. Primary errors use leave-one-replica-out cross-replica scoring (`R = 2` independent `8,192`-chain replicas); error bars report unbiased sample standard deviations across 5 training seeds.

### 1. Held-Out In-Distribution & Out-of-Distribution Rollouts

Training and validation draw $\Delta \in [0.6, 2.2]$ across Fourier waves, localized pulses, and sharp domain walls; `ood_test` evaluates extrapolation to unseen anisotropy bands $\Delta \in [0.5, 0.6) \cup (2.2, 2.5]$. `Flux MSE` scores predicted currents directly against held-out cross-replica microscopic inter-cell currents.

#### In-Distribution Test ($\Delta \in [0.6, 2.2]$, 30 trajectories, 77 steps)

| Model | Seeds | MSE ($m^z$) | MSE ($e$) | Mean MSE | Median MSE | Flux MSE | Max $\lvert\Delta\langle\mathbf{u}\rangle\rvert$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `noise_floor` | — | `1.783e-05` | `1.546e-05` | `1.664e-05` | `1.664e-05` | `1.653e-05` | `0.00e+00` |
| `persistence` | — | `6.102e-03` | `3.328e-03` | `4.715e-03` | `3.741e-03` | `1.132e-03` | `0.00e+00` |
| `linear_fick` | 1 | `1.220e-03` | `1.057e-03` | `1.139e-03` | `6.622e-04` | `3.782e-04` | `2.38e-07` |
| `gk_pde` | 1 | `4.415e-04` | `2.928e-04` | `3.671e-04` | `1.639e-04` | `2.402e-04` | `2.38e-07` |
| `local_M1` | 5 | `3.536e-04 ± 2.2e-05` | `1.974e-04 ± 1.6e-05` | `2.755e-04 ± 1.0e-05` | `1.695e-04 ± 7.6e-06` | `2.067e-04 ± 1.4e-06` | `2.38e-07` |
| `local_M4` | 5 | `3.440e-04 ± 1.5e-05` | `1.781e-04 ± 5.6e-06` | `2.611e-04 ± 6.4e-06` | `1.767e-04 ± 1.1e-05` | `2.090e-04 ± 1.8e-06` | `2.38e-07` |
| `projected_M1` | 5 | `3.893e-04 ± 1.4e-04` | `1.030e-04 ± 2.0e-05` | `2.461e-04 ± 8.1e-05` | `1.174e-04 ± 1.4e-05` | — | `1.91e-07` |
| `unconstrained_M1` | 5 | `3.420e-04 ± 5.3e-05` | `1.158e-04 ± 1.2e-05` | `2.289e-04 ± 2.6e-05` | `1.412e-04 ± 2.5e-05` | — | `1.89e-02` |
| `flux_M1` | 5 | `2.832e-04 ± 4.2e-05` | `9.495e-05 ± 2.3e-05` | `1.891e-04 ± 3.0e-05` | `1.106e-04 ± 3.1e-05` | `9.135e-05 ± 1.4e-05` | `2.38e-07` |
| `stencil_M1` | 5 | `2.885e-04 ± 2.6e-05` | **`6.368e-05 ± 3.6e-06`** | `1.761e-04 ± 1.3e-05` | **`6.042e-05 ± 5.7e-06`** | `1.182e-04 ± 5.9e-06` | `2.15e-07` |
| **`flux_M4`** | 5 | **`2.385e-04 ± 6.9e-05`** | `7.231e-05 ± 7.0e-06` | **`1.554e-04 ± 3.7e-05`** | `8.357e-05 ± 1.3e-05` | **`8.424e-05 ± 1.1e-05`** | `1.91e-07` |

#### Out-of-Distribution $\Delta$ Extrapolation ($\Delta \in [0.5, 0.6) \cup (2.2, 2.5]$, 30 trajectories, 77 steps)

| Model | Seeds | MSE ($m^z$) | MSE ($e$) | Mean MSE | Median MSE | Flux MSE | Max $\lvert\Delta\langle\mathbf{u}\rangle\rvert$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `noise_floor` | — | `1.581e-05` | `2.101e-05` | `1.841e-05` | `1.841e-05` | `1.871e-05` | `0.00e+00` |
| `persistence` | — | `6.254e-03` | `3.079e-03` | `4.666e-03` | `3.559e-03` | `1.634e-03` | `0.00e+00` |
| `linear_fick` | 1 | `3.492e-03` | `2.249e-03` | `2.870e-03` | `6.261e-04` | `6.128e-04` | `2.38e-07` |
| `gk_pde` | 1 | `6.925e-04` | `1.655e-03` | `1.174e-03` | `2.542e-04` | `4.023e-04` | `8.34e-07` |
| `stencil_M1` | 5 | `7.821e-04 ± 3.0e-04` | `2.501e-04 ± 9.0e-05` | `5.161e-04 ± 1.8e-04` | `2.491e-04 ± 1.3e-04` | `3.003e-04 ± 6.6e-05` | `2.38e-07` |
| `local_M1` | 5 | `4.404e-04 ± 3.4e-05` | `5.194e-04 ± 7.0e-05` | `4.799e-04 ± 4.4e-05` | `2.639e-04 ± 3.0e-05` | `3.434e-04 ± 8.9e-06` | `2.62e-07` |
| `local_M4` | 5 | `4.013e-04 ± 1.0e-05` | `5.020e-04 ± 7.3e-05` | `4.516e-04 ± 3.8e-05` | `2.398e-04 ± 8.9e-06` | `3.405e-04 ± 8.2e-06` | `2.62e-07` |
| `projected_M1` | 5 | `5.170e-04 ± 2.6e-04` | `1.652e-04 ± 2.4e-05` | `3.411e-04 ± 1.4e-04` | `2.254e-04 ± 3.2e-05` | — | `2.38e-07` |
| `unconstrained_M1` | 5 | `4.361e-04 ± 4.9e-05` | `1.863e-04 ± 2.5e-05` | `3.112e-04 ± 2.1e-05` | `2.489e-04 ± 3.6e-05` | — | `2.62e-02` |
| `flux_M4` | 5 | `3.237e-04 ± 5.5e-05` | **`1.268e-04 ± 1.3e-05`** | `2.253e-04 ± 3.3e-05` | **`1.967e-04 ± 1.4e-05`** | `1.457e-04 ± 2.5e-05` | `2.38e-07` |
| **`flux_M1`** | 5 | **`2.911e-04 ± 3.9e-05`** | `1.448e-04 ± 2.3e-05` | **`2.180e-04 ± 1.4e-05`** | `1.984e-04 ± 1.0e-05` | **`1.403e-04 ± 1.4e-05`** | `2.38e-07` |

In physical root-mean-square (`RMS`) units (`m^z` in `[-1, 1]`, `e` in `[-2, 0]`), `flux_M4` tracks 77-step in-distribution trajectories to **`0.0154` RMS on $m^z$** and **`0.0085` RMS on $e$** (vs. `0.078` / `0.058` for `persistence` and `0.0042` / `0.0039` for cross-replica `noise_floor`), while reducing physical current `Flux MSE` by **92.6%** (`8.42e-5` vs. `1.13e-3`). Breaking errors down by profile family separates higher-order local derivatives from global modes: on smooth ID `fourier` waves (`1.61e-4`) and localized `pulse` profiles (`5.93e-5`), the 10-cell local `stencil_M1` matches or beats FNOs (`flux_M4`: `2.44e-4` on `fourier`, `8.92e-5` on `pulse`; `local_M1`: `2.56e-4` and `2.10e-4`), whereas `flux_M4` (`1.33e-4`) and `flux_M1` (`1.87e-4`) outperform `stencil_M1` (`3.08e-4`), `local_M1` (`3.60e-4`), and `gk_pde` (`6.36e-4`) on steep random `domain_wall` interfaces and across all three OOD profile families (`domain_wall`: `3.04e-4` vs. `9.33e-4` for `stencil_M1` and `2.30e-3` for `gk_pde`).

![Memory improvement across anisotropy and inverse temperature](figures/closure_gap_map.png)

> **Reading Figure 1:** Each point is one 77-step held-out trajectory (outside gray dashed lines = OOD $\Delta$), colored by the MSE reduction of 4-frame history (`M=4`) over memoryless (`M=1`) in units of the cross-replica Monte Carlo noise floor $(\mathrm{MSE}_{M=1} - \mathrm{MSE}_{M=4}) / \sigma_{\mathrm{MC}}^2$. Within `[0.6, 2.2]`, `flux_M4` outperforms `flux_M1` on **24 of 30 trajectories (`80%` win rate; `+17.8%` mean MSE reduction, 95% bootstrap CI `[+6.0%, +31.8%]`; `+28.3%` median reduction, 95% CI `[+11.6%, +44.3%]`; sign test $p = 0.0014$, permutation $p = 0.0024$)**, peaking near the cold isotropic point ($\Delta \approx 1.0, \bar{\beta} \approx 1.65$) where spin transport relaxes anomalously slowly. Outside the training $\Delta$ band, `M=1` and `M=4` tie (`15/30` wins, $p = 1.00$).

---

### 2. Canonical Benchmarks: Weak Linear Pulses vs. Nonlinear Domain Walls

We evaluate four controlled test cases at double ensemble size ($N_{\text{ens}} = 32{,}768$, scored leave-one-replica-out across $R = 2$ independent `16,384`-chain replicas): three **small-amplitude linear-response spin pulses** ($\delta B = 0.15 \ll T$, 3×–15× weaker than training amplitudes) and one **large-amplitude coupled spin–temperature domain wall** ($\Delta = 1.6$):

| Benchmark ($\Delta$) | `noise_floor` | `persistence` | `linear_fick` | `gk_pde` | `local_M1` | `local_M4` | `stencil_M1` | `flux_M1` | `flux_M4` | `projected_M1` | `unconstrained_M1` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `linear_easy_plane` (`0.7`) | `9.92e-06` | `1.08e-04` | `1.53e-05` | **`1.50e-05`** | `1.56e-05 ± 2e-07` | `1.58e-05 ± 3e-07` | `2.72e-05 ± 1.9e-06` | `2.28e-05 ± 9e-07` | `2.23e-05 ± 1.4e-06` | `1.91e-05 ± 9e-07` | `3.47e-05 ± 7.9e-06` |
| `linear_isotropic` (`1.0`) | `8.20e-06` | `8.88e-05` | `1.38e-05` | **`1.08e-05`** | `1.10e-05 ± 3e-07` | `1.18e-05 ± 7e-07` | `1.61e-05 ± 2.4e-06` | `2.08e-05 ± 5.0e-06` | `1.68e-05 ± 1.0e-06` | `2.13e-05 ± 3.6e-06` | `4.01e-05 ± 1.6e-05` |
| `linear_easy_axis` (`2.0`) | `1.99e-05` | `4.62e-05` | `3.46e-05` | `3.42e-05` | `3.95e-05 ± 6e-07` | `3.91e-05 ± 4e-07` | **`2.95e-05 ± 2e-07`** | `3.31e-05 ± 1.0e-06` | `3.15e-05 ± 9e-07` | `3.71e-05 ± 3.4e-06` | `5.61e-05 ± 1.9e-05` |
| `nonlinear_domain_wall` (`1.6`) | `5.79e-06` | `5.41e-03` | `3.46e-03` | `1.12e-03` | `5.32e-04 ± 1.7e-04` | `4.62e-04 ± 1.1e-04` | **`6.24e-05 ± 1.2e-05`** | `1.66e-04 ± 8.3e-05` | `8.30e-05 ± 4.5e-05` | `1.39e-04 ± 4.2e-05` | `1.46e-04 ± 4.5e-05` |

> **Reading the Benchmark Plot (top, first figure) — Linear Regime Boundary (Middle) vs. Nonlinear Shock (Right):**
> * **Left (5-Seed Linearized Dispersion):** Mode decay rate vs. wavenumber $\tilde{k}$ around uniform magnetized equilibrium ($\beta = 1.2, B = 0.4$). Long-wavelength modes follow diffusive $k^2$ scaling near $\Delta = 1.0$ ($z_{\text{eff}} = 1.93 \pm 0.08$; `1.83 ± 0.09` at $\Delta = 0.75$, `1.60 ± 0.28` at $\Delta = 1.8$), while the sharp dip at $\tilde{k} \approx 0.52$ ($m = 12$) marks the 12-mode Fourier cutoff where `SpectralConv1d` hands off to its pointwise path.
> * **Middle (Weak cold pulses, $\delta B = 0.15, \beta = 1.8$):** Every model sits strictly above the cross-replica `noise_floor`. Because training profiles only use larger field swings ($\ge 0.5$), `gk_pde` (`1.08e-5`–`1.50e-5`) and `local_M1` (`-.`, `1.10e-5`–`1.56e-5`, whose $-\!D\partial_x\mathbf{u}$ form scales linearly with small slopes) track closest to the microscopic curves on $\Delta \in \{0.7, 1.0\}$, whereas higher-capacity operators (`flux_M1`, `flux_M4`, `stencil_M1`) slightly over-smooth weak pulses. At cold easy-plane $\Delta = 0.7$ (solid blue), true variance grows quadratically ($\propto t^2$) due to ballistic XY spin waves omitted by any two-field $[m^z, e]$ closure.
> * **Right (Coupled nonlinear domain wall, $\Delta = 1.6$, 5-seed mean at $T = 40.0$):** Heat rushing into the cold magnetized plateau partially demagnetizes it (`0.84 -> 0.79`, black solid). Constant-$D$ `Linear Fick` (`3.46e-3`) misses plateau relaxation completely; zero-parameter `GK PDE` (`1.12e-3`, purple `:`) and `Local MLP` (`5.32e-4`, red `-.`) capture roughly half the nonlinear shoulder relaxation; `Stencil CNN` (**`6.24e-5`**) and `Flux FNO` (`flux_M4` **`8.30e-5`**, `flux_M1` `1.66e-4` — **13.5×–17.9× lower MSE** than `gk_pde` and **6.4×–8.5× lower** than `local_M1`) match the full profile closely.

---

### 3. Independent Physics Verification: Equilibrium Green–Kubo & Onsager Symmetry

To verify that models learned genuine transport laws rather than curve-fitting rollout shapes, we linearize each trained operator around uniform equilibria ($\beta = 1.2$, both unmagnetized $B = 0$ and magnetized $B = 0.4$) to extract its $2 \times 2$ diffusivity matrix $D_{\text{eff}}$ and implied Onsager matrix $L = D_{\text{eff}}\chi$, and compare against independent equilibrium **Green–Kubo** current-correlation integrals ($t_{\max} = 15$, `4,096` chains × 4 replicas; finite-cutoff drift between $\frac{2}{3}t_{\max} = 10$ and $t_{\max} = 15$ is `8.9%` unmagnetized, `18.0%` easy-plane, `11.6%` isotropic, and `10.2%` easy-axis):

| Equilibrium State ($\beta = 1.2$) | Models (`flux_M1` / `flux_M4` / `stencil_M1` / `local_M1`) | Green–Kubo Rel. Err. $\lVert D_{\text{eff}} - D^{\text{GK}}\rVert_F / \lVert D^{\text{GK}}\rVert_F$ | Frobenius Reciprocity $\lvert L_{01} - L_{10}\rvert / \lVert L\rVert_F$ | Off-Diag Reciprocity $\lvert L_{01} - L_{10}\rvert / (\lvert L_{01}\rvert + \lvert L_{10}\rvert)$ | Min Sym. Eig. $\lambda_{\min}(L_{\text{sym}})$ |
|---|---|---:|---:|---:|---:|
| Unmagnetized ($\Delta = 1.00, B = 0.0$) | `flux_M1` / `flux_M4` / `stencil_M1` / `local_M1` | `36.6%` / `23.2%` / `26.6%` / **`11.0%`** | `3.7%` / `3.7%` / **`3.3%`** / `3.6%` | — *($B = 0$)* | `+0.92` / `+0.84` / `+0.84` / `+0.64` |
| Easy-plane ($\Delta = 0.75, B = 0.4$) | `flux_M1` / `flux_M4` / `stencil_M1` / `local_M1` | `54.6%` / `48.8%` / `58.5%` / **`14.9%`** | `3.4%` / `3.8%` / `11.9%` / **`2.6%`** | `11.3%` / `14.9%` / `63.8%` / **`9.9%`** | `+0.62` / `+0.61` / `+0.51` / `+0.44` |
| Isotropic ($\Delta = 1.00, B = 0.4$) | `flux_M1` / `flux_M4` / `stencil_M1` / `local_M1` | `28.1%` / `23.9%` / `21.9%` / **`13.1%`** | `2.5%` / `6.1%` / `5.5%` / **`1.6%`** | `4.7%` / `11.6%` / `9.4%` / **`2.8%`** | `+0.67` / `+0.66` / `+0.60` / `+0.44` |
| Easy-axis ($\Delta = 1.80, B = 0.4$) | `flux_M1` / `flux_M4` / `stencil_M1` / `local_M1` | `22.7%` / `20.4%` / **`9.5%`** / `24.3%` | `10.8%` / `6.6%` / **`2.0%`** / `7.4%` | `14.8%` / `9.2%` / **`3.0%`** / `18.8%` | `+0.06` / `+0.09` / `+0.09` / `+0.01` |

![Onsager and Green-Kubo transport matrix comparison](figures/onsager_consistency.png)

> **Reading Figure 3:** Blue bars show equilibrium **Green–Kubo** diffusivities ($D_{mm}, D_{me}, D_{em}, D_{ee}$); orange (`Flux FNO M=1`), green (`Flux FNO M=4`), red (`Stencil CNN M=1`), and purple (`Local MLP M=1`) come from $10^{-5}$ perturbations of the trained models around flat equilibrium (`mean ± std` over 5 seeds).
> * **Unmagnetized symmetry ($B = 0$, far left):** Exact spin-inversion symmetry requires vanishing spin–heat cross-drag ($D_{me} = D_{em} = 0$); all models suppress $D_{em}$ to $\le 0.024$ and keep residual $|D_{me}| \le 0.18$ (`~3%–5%` of diagonal norm).
> * **Near-equilibrium precision ($\Delta \le 1$, middle panels):** Because `local_M1` (`11.0%–14.9%` GK error; `local_M4`: `8.6%–12.3%`) enforces $\mathbf{j} = -D_\theta(\mathbf{u})\partial_x\mathbf{u}$ structurally with exact $z_{\text{eff}} = 2.00$, it matches equilibrium Green–Kubo closest in the $k \to 0$ limit and satisfies off-diagonal Onsager reciprocity to **`2.8%–9.9%`** (`local_M4`: **`2.5%–3.6%`**), whereas high-capacity operators trained on finite-amplitude rollouts up to $T = 40$ predict higher effective $D_{mm}$ in the slowly converging easy-plane/isotropic regimes.
> * **Negative diagonal spin diffusivity ($\Delta = 1.8$, far right):** Strong spin–energy coupling drives the diagonal spin entry **negative** ($D_{mm}^{\text{GK}} = -0.57 \pm 0.01$, while matrix eigenvalues stay positive at `+0.30, +3.95`). All five conservative neural models (`local_M4` `-0.58 ± 0.04`, `local_M1` `-0.57 ± 0.08`, `stencil_M1` `-0.51 ± 0.06`, `flux_M4` `-0.26 ± 0.05`, `flux_M1` `-0.23 ± 0.13`) discover this negative diagonal and all four matrix signs purely from trajectory data, with `stencil_M1` matching the full $2 \times 2$ easy-axis tensor within **`9.5%`**.

---

### 4. Overfitting Diagnostics, Passivity Scan & $3\times$ Horizon Stability

> **Reading the Training & Stability Plot (top, second figure) — Detecting Noise-Floor Memorization & Long-Time Stability:**
> * **Left & Middle (8-Step vs. 77-Step Learning Curves across 30 Epochs):** Around **Epoch 4–8**, the `113k`-parameter FNOs' 8-step training MSE (dashed) drops **below the `8.2e-6` single-ensemble sampling variance**, meaning later epochs fit finite-ensemble noise rather than physical signal. On 77-step validation rollouts (middle), fitting that noise causes global-mean `projected_M1` (purple) to **blow up 47.0×** by Epoch 30 (`unconstrained_M1`: `4.05×`), whereas local staggered flux continuity (`flux_M1` `2.22×`, `flux_M4` `1.48×`) strongly damps compounding, and strictly local `stencil_M1` (cyan, `1.06×`), `local_M4` (pink, `1.04×`), and `local_M1` (red, `1.03×`, `train/val = 1.01`) converge smoothly across all 30 epochs without late-epoch instability. Selecting checkpoints via 77-step validation error (`val.pt`) halts FNO training at Epoch 4–8 before noise memorization sets in.
> * **Right ($3\times$ Horizon Free-Flight Rollout, `231` steps to $t = 117$):** Unrolled **3× beyond the $t = 40$ dataset window** (nearly **30× longer** than the 8-step training horizon), **100% of test trajectories across all models and all 5 seeds stay finite**, conserve total spin and energy to float32 precision (`2.4e-7`–`2.3e-6` vs. `3.8e-2` drift for `unconstrained_M1`), and relax smoothly toward spatial uniformity.
> * **27-State Thermodynamic Passivity Scan (Unified Companion-Mode & Entropy-Production Criterion):** Linearizing across a $3 \times 3 \times 3$ grid of $(\beta, B, \Delta)$ equilibria — checking **both** mode decay across all $2M$ companion eigenvalues ($\lvert\lambda\rvert < 1$) **and** positive Onsager entropy production ($\lambda_{\min}(L_{\text{sym}}) > 0$) on the same yardstick — yields joint passivity on **`100%`** of states for `gk_pde` (`100%` mode-stable, `100%` entropy-positive), **`98.5%`** for `stencil_M1` (`99.3%` mode-stable, `98.5%` entropy-positive), **`92.6%`** for `flux_M1` (`93.3%` / `93.3%`) and `local_M4` (`100%` / `92.6%`), and **`91.9%`** for `flux_M4` (`96.3%` / `92.6%`) and `local_M1` (`100%` / `91.9%`, where CFL bounds enforce 100% mode stability while unconstrained asymmetry allows tiny $\lambda_{\min}(L_{\text{sym}}) \approx -0.009$ in cold high-field corners).

---

### 5. Wall-Clock Runtime Benchmarks (Tesla T4 GPU, 77 Macroscopic Steps)

| Solver ($L = 128 \to N_x = 64$, $t = 2.0 \to 40.0$) | Wall-Clock Time | Speedup vs. `16,384`-Chain MC | Speedup vs. Equal-Accuracy MC (`982` chains) | Speed vs. Coarse Linear FVM |
|---|---:|---:|---:|---:|
| Microscopic Yoshida4 MC ($N_{\text{ens}} = 16{,}384$, `770` micro steps, post-equilibration) | `21,214 ms` | `1.0×` | `0.17×` / `0.20×` | `0.0039×` |
| Equal-accuracy Microscopic MC ($N_{\text{eq}} = 982$ chains, evolve only / with Gibbs equilibration) | `3,523 ms` / `4,148 ms` | `6.0×` / `5.1×` | `1.0×` | `0.023×` / `0.020×` |
| Coarse 64-cell `GreenKuboPDEBaseline` (`gk_pde`, `substeps = 8` + per-cell Newton inversion) | `20,499 ms` | `1.03×` | `0.17×` / `0.20×` | `0.0040×` |
| Coarse 64-cell `LinearFickBaseline` FVM PDE (`substeps = 4`) | `81.9 ms` | `259×` | `43.0×` / `50.6×` | `1.0×` |
| Coarse 64-cell `FluxFormStencilCNN1D` (`stencil_M1`, single macro step) | `166.2 ms` | `128×` | **`21.2×` / `25.0×`** | `0.49×` (`2.0×` slower) |
| Coarse 64-cell `FluxFormFNO1D` (`flux_M1`, single macro step) | `240.2 ms` | `88.3×` | **`14.7×` / `17.3×`** | `0.34×` (`2.9×` slower) |
| Coarse 64-cell `FluxFormFNO1D` (`flux_M4`, single macro step) | `256.9 ms` | `82.6×` | **`13.7×` / `16.1×`** | `0.32×` (`3.1×` slower) |
| Coarse 64-cell `LocalConstitutiveNet` (`local_M4` / `local_M1`, `substeps = 4`) | `424.6 ms` / `503.1 ms` | `50.0×` / `42.2×` | `8.3×` / `7.0×` *(evolve)* | `0.19×` / `0.16×` |

Consistent with McGreivy & Hakim (2024), neural flux operators on a 64-cell 1D grid are **2.0×–3.1× slower** than a constant-coefficient finite-volume PDE (`81.9 ms`), and matching `flux_M4`'s denoised error (`1.39e-4`) only requires **`982` microscopic chains** rather than all `16,384`. Against that equal-accuracy ensemble (`3.52 s` evolution, `4.15 s` including local-Gibbs equilibration), `flux_M4` and `stencil_M1` still deliver a **`13.7×–25.0×` wall-clock speedup** (**`83×–128×`** against the full `16,384`-chain reference ensemble, and ~`80×–123×` faster than eager-mode `gk_pde` Newton inversion), amortizing dataset generation plus single-seed T4 training (`~45 min`) after roughly `~650–750` equal-accuracy rollouts (`~130` full-ensemble queries).

---

## Limitations

1. **Finite ring, horizon & Green–Kubo cutoff ($L = 128$, $t \le 40$, $t_{\max} = 15$):** Resolving asymptotic KPZ ($z = 3/2$) vs. normal diffusion ($z = 2$) scaling in classical spin chains requires $L \sim 10^3\text{–}10^4$ and $t \sim 10^3$ (Das et al., 2020; McRoberts et al., 2022). Likewise, truncating equilibrium Green–Kubo integrals at $t_{\max} = 15$ leaves an `8.9%–18.0%` tail shift relative to $t = 10$ (largest in easy-plane $\Delta = 0.75$), so $D^{\text{GK}}$ serves as a finite-time transport benchmark rather than an infinite-time limit.
2. **Deterministic ensemble-mean closure:** Models forecast ensemble expectations $\langle \mathbf{u}(x, t) \rangle$ rather than the stochastic thermal noise currents of nonlinear fluctuating hydrodynamics.
3. **Training-set amplitude bias on weak linear ripples:** Because training profiles use $O(1)$ field variations ($\ge 0.5$), `108k–114k`-parameter neural flux operators slightly over-smooth weak linear perturbations ($\delta B = 0.15$) compared to `gk_pde`, `linear_fick`, and `local_M1`, whose $-\!D\partial_x\mathbf{u}$ structure scales linearly as $\partial_x\mathbf{u} \to 0$.
4. **Soft vs. hard thermodynamic passivity & residual $B = 0$ cross-coupling:** Without an explicit Onsager-symmetric entropy structure ($L = L^\top \succeq 0$) in the flux head, neural models emerge jointly passive across `91.9%–98.5%` of the 27-state equilibrium scan (with minor linear anti-diffusion $\mathrm{Re}\,\omega \approx -0.002$ for FNOs or small asymmetric $\lambda_{\min}(L_{\text{sym}}) \approx -0.009$ for `local_M1` in high-field $B = 1.0$ corners, plus small residual $|D_{me}| \le 0.18$ at $B = 0$), whereas `gk_pde` is `100%` passive by construction.
5. **Box-size coupling of Fourier modes:** Because `SpectralConv1d` indexes integer ring modes $m$, evaluating a trained FNO on a different physical ring length $L' \neq L$ shifts physical wavenumbers $k_m = 2\pi m / L'$ unless spectral weights are rescaled (verified in `tests/test_diagnostics.py`), whereas `stencil_M1` and `local_M1`/`local_M4` are strictly invariant to ring length $L$.

---

## Usage

```bash
pip install -r requirements.txt
python -m pytest -v   # 55 unit tests

# Fast local CPU smoke pipeline
python scripts/generate_data.py --smoke-test
python scripts/train.py --smoke-test --model flux --history-steps 1 --seed 0
python scripts/train.py --smoke-test --model flux --history-steps 4 --seed 0
python scripts/train.py --smoke-test --model stencil --history-steps 1 --seed 0
python scripts/train.py --smoke-test --model local --history-steps 1 --seed 0
python scripts/evaluate.py --smoke-test

# Full CUDA dataset, 5-seed training (35 checkpoints across 7 neural variants), and evaluation
python scripts/generate_data.py
for seed in 0 1 2 3 4; do
  python scripts/train.py --model flux --history-steps 1 --epochs 30 --seed $seed
  python scripts/train.py --model flux --history-steps 4 --epochs 30 --seed $seed
  python scripts/train.py --model stencil --history-steps 1 --epochs 30 --seed $seed
  python scripts/train.py --model local --history-steps 1 --epochs 30 --seed $seed
  python scripts/train.py --model local --history-steps 4 --epochs 30 --seed $seed
  python scripts/train.py --model projected --history-steps 1 --epochs 30 --seed $seed
  python scripts/train.py --model unconstrained --history-steps 1 --epochs 30 --seed $seed
done
python scripts/evaluate.py
```

## Layout

```text
├── figures/
│   ├── closure_gap_map.png           # 5-seed memory gain (M=1 vs M=4) across (Delta, beta)
│   ├── dispersion_and_benchmarks.png # 5-seed dispersion omega(k), weak pulses, nonlinear domain wall
│   ├── onsager_consistency.png       # Learned D_eff vs equilibrium Green-Kubo (B=0 and B=0.4)
│   └── training_and_stability.png    # 30-epoch 8-step vs 77-step curves & 3x-horizon rollout check
├── src/
│   ├── simulator.py       # Yoshida4 XXZ integrator, spin/energy currents, Heat-Bath sampler
│   ├── thermo.py          # Exact S^2 transfer-operator expectations, bridge init, ring susceptibility
│   ├── data.py            # Local Gibbs profiles, state/flux coarse-graining, Dataset
│   ├── models.py          # FluxFormFNO1D, FluxFormStencilCNN1D, LocalConstitutiveNet, GreenKuboPDE, Fick
│   ├── losses.py          # Sobolev H^1 + flux loss, leave-one-out cross-replica noise floor, persistence
│   └── diagnostics.py     # Equilibrium Green-Kubo, Onsager metrics, 2M-mode dispersion, passivity scan
├── scripts/
│   ├── generate_data.py   # Train/val/test, OOD delta split, and canonical benchmark generation
│   ├── train.py           # Multi-step rollout + flux-supervised training with full-rollout val selection
│   └── evaluate.py        # 5-seed cross-replica eval, bootstrap CIs, Onsager, passivity & runtime checks
├── tests/
│   ├── test_physics.py      # Conservation, O(dt^4) scaling, spin/energy continuity, Gibbs stationarity
│   ├── test_thermo.py       # Transfer operator, cold zero-field bridge equilibration, replica noise floor
│   ├── test_data.py         # Coarse-graining, windowing, continuity-preserving augmentation
│   ├── test_models.py       # Shapes, conservation, stencil locality, negative-D_mm & GK PDE inversion
│   └── test_diagnostics.py  # Susceptibility, Green-Kubo reciprocity, M>1 dispersion, passivity & scoring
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
