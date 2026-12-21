# Methods: 1D Fisher–KPP Reaction–Diffusion Tumor Growth Model

## 1. Biophysical Formulation

Tumor cell infiltration and proliferation along a 1D anatomical domain $x \in [0, L]$ are modeled by the Fisher–Kolmogorov–Petrovsky–Piskunov (Fisher–KPP) Proliferation–Invasion PDE:

$$\frac{\partial u}{\partial t} = D \frac{\partial^2 u}{\partial x^2} + \rho \, u \left(1 - \frac{u}{K}\right), \qquad x \in (0, L), \quad t \in (0, T]$$

subject to homogeneous Neumann (zero-flux) boundary conditions representing impermeable anatomical barriers and symmetry:

$$\left.\frac{\partial u}{\partial x}\right|_{x=0} = 0, \qquad \left.\frac{\partial u}{\partial x}\right|_{x=L} = 0, \qquad \forall t \in [0, T].$$

| Parameter | Physical Meaning | Units | Nominal Clinical GBM Benchmark |
| :--- | :--- | :--- | :--- |
| $u(x, t)$ | Tumor cell density | $\text{cells} \cdot \text{mm}^{-3}$ | $u \in [0, K]$ |
| $D$ | Fickian cellular motility / diffusivity | $\text{mm}^2 \cdot \text{day}^{-1}$ | $0.03$ |
| $\rho$ | Intrinsic net proliferation rate | $\text{day}^{-1}$ | $0.012$ |
| $K$ | Local tissue carrying capacity | $\text{cells} \cdot \text{mm}^{-3}$ | $1.0 \times 10^6$ |
| $L$ | Spatial domain length | $\text{mm}$ | $100.0$ |
| $T$ | Simulation horizon | $\text{day}$ | $365.0$ |

## 2. Nondimensionalization & Degenerate Limits

For $D > 0, \rho > 0, K > 0$, rescaling by $U_c = K$, $T_c = 1/\rho$, and $L_c = \ell = \sqrt{D/\rho}$ ($\tilde{u} = u/K$, $\tilde{t} = \rho t$, $\tilde{x} = x/\ell$) yields the canonical parameter-free PDE:

$$\frac{\partial \tilde{u}}{\partial \tilde{t}} = \frac{\partial^2 \tilde{u}}{\partial \tilde{x}^2} + \tilde{u}(1 - \tilde{u}), \qquad \partial_{\tilde{x}}\tilde{u}(0, \tilde{t}) = \partial_{\tilde{x}}\tilde{u}(\tilde{L}, \tilde{t}) = 0.$$

To handle degenerate parameter limits ($D = 0$, $\rho = 0$, or $D = \rho = 0$) cleanly without division by zero, `src/fisher_kpp.py` integrates directly in dimensional coordinates while exposing `nondimensionalize_params(...)` for scaling diagnostics.

## 3. Spatial & Temporal Numerical Discretization

- **Grid & Quadrature:** Uniform cell-centered finite-volume mesh $x_i = (i + \tfrac{1}{2})\Delta x$ ($i = 0, \dots, N_x - 1$, $\Delta x = L/N_x$), with discrete tumor mass $M_h(t) = \Delta x \sum_{i=0}^{N_x - 1} u_i(t)$.
- **Boundary Treatment:** Even cell-face reflection (`np.pad(..., mode="symmetric")`), exploiting the higher-order Neumann compatibility identity ($\partial_x^{2k+1} u = 0$ at $x \in \{0, L\}$) so both spatial stencils remain strictly symmetric with zero column sums, ensuring exact discrete mass conservation when $\rho = 0$:
  - **4th-order central Neumann Laplacian (`spatial_order=4`, default):** $(-u_{i-2} + 16u_{i-1} - 30u_i + 16u_{i+1} - u_{i+2}) / (12\Delta x^2)$, spectrum in $[-\tfrac{16}{3\Delta x^2}, 0]$.
  - **2nd-order conservative FV Neumann Laplacian (`spatial_order=2`):** $(u_{i-1} - 2u_i + u_{i+1}) / \Delta x^2$, spectrum in $[-\tfrac{4}{\Delta x^2}, 0]$, M-matrix operator preserving strict monotonicity.
- **Explicit Time Integrators (No Silent Clipping):**
  - Classical 4th-order Runge–Kutta (`integrator="rk4"`, default; negative real stability limit $z_{\text{RK4}}^* = 2.7852935634052815$).
  - Shu–Osher 3-stage 3rd-order Strong-Stability-Preserving RK3 (`integrator="ssprk3"`; $z_{\text{RK3}}^* = 2.5127453266183295$), guaranteeing the strict discrete maximum principle $0 \le u_i^n \le K$ for arbitrary initial data when paired with `spatial_order=2` and $2r_D + r_\rho \le 1$.

## 4. Pre-Stepping CFL Stability Enforcement

With $r_D = D\Delta t / \Delta x^2$ and $r_\rho = \rho \Delta t$, `compute_cfl` computes and `solve_fisher_kpp` asserts before step $n = 0$ (and prior to any step-size adjustment for $T$):

- **SSP monotone mode (`spatial_order=2, integrator="ssprk3"`):** $\mathrm{CFL} = 2r_D + r_\rho \le 1.0$.
- **General mode (including default `spatial_order=4, integrator="rk4"`):** $\mathrm{CFL} = (\kappa_p r_D + r_\rho) / z_{\text{crit}} \le 0.90$, where $\kappa_2 = 4$, $\kappa_4 = 16/3$.

Any violation immediately raises `ValueError` with full stability diagnostics.

## 5. Analytical Verification & Traveling-Wave Benchmarks

All 67 independent unit and analytical invariant tests in `tests/test_fisher_kpp.py` (reference ground truth in `baseline/fisher_kpp_analytical_benchmarks.json`) pass (`pytest 9.2.0`, Python `3.12.16`, `np.random.seed(42)`):

1. **Zero diffusion ($D = 0$, closed-form logistic ODE):** $E_{L_2}^{\text{rel}}(T) = 1.87 \times 10^{-10} < 10^{-6}$.
2. **Zero proliferation ($\rho = 0$, Neumann cosine eigenmodes & mass conservation):** $E_{L_2}^{\text{rel}}(T) = 2.47 \times 10^{-9} < 10^{-6}$; discrete mass drift $\le 3.55 \times 10^{-16}$ (RK4) and $\le 4.26 \times 10^{-14}$ (SSP-RK3), well below $10^{-12}$.
3. **Strict maximum principle (`spatial_order=2, integrator="ssprk3"`, Heaviside IC, $\mathrm{CFL} = 1.0$):** $\min u = 0.0$, $\max u / K = 1.000000000000000$.
4. **Ablowitz–Zeppetella (1979) exact traveling wave ($c_{\text{AZ}} = \tfrac{5}{\sqrt{6}}\sqrt{D\rho}$):** $E_{L_2}^{\text{rel}}(T) = 2.79 \times 10^{-9} < 10^{-6}$ (both dimensionless and clinical GBM regimes); front speed relative error $1.95 \times 10^{-7}$.
5. **Minimal Fisher–KPP traveling-wave speed ($c^* = 2\sqrt{D\rho}$):** From localized Gaussian core ($\sigma = 2\ell, L = 180\ell, T = 70/\rho, N_x = 720$), the $u = 0.5K$ front converges monotonically from below ($c_{[20,35]} = 1.9476 < c_{[50,70]} = 1.9766 < c^* = 2.0$) and agrees with the Bramson (1978, 1983) / Ebert–van Saarloos (2000) finite-time prediction ($c_{\text{EvS}} = 1.9806$) to $0.20\%$. Across four $(D, \rho)$ regimes including clinical GBM ($c^* = 0.037947\ \text{mm/day}$), the dimensionless ratio $c_{\text{est}}/c^*$ is invariant to $1.11 \times 10^{-16}$.
6. **Empirical convergence rates:** Spatial orders $3.999$ (`spatial_order=4`) and $2.000$ (`spatial_order=2`); temporal orders $3.997$ (`"rk4"`) and $2.994$ (`"ssprk3"`).

## 6. Reproducibility

Exact parameters, grid spacings (`dx`, `dt`), CFL numbers, tolerances, diagnostics, and wall-clock runtimes for the production benchmark simulations are recorded in `results/run_log.json` with pinned RNG seed `42`. Publication-ready figures are saved at 300 DPI in `results/fisher_kpp_benchmark.png` and `results/fisher_kpp_benchmark.svg`.
