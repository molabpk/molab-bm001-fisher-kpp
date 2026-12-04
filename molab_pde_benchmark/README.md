<p align="center">
  <img src="publish/assets/molab-emblem.png" alt="MoLab Pakistan Official Logo" width="96" />
</p>

# MoLab-BM-001: 1D Fisher–KPP Reaction–Diffusion Tumor Growth Benchmark

**Inaugural Open-Science Benchmark — [Mathematical Oncology Lab Pakistan (MoLab Pakistan)](https://sites.google.com/view/molab-pakistan/home)**  
**Lead Author:** Dr. Seemab Mehmood ([ORCID: 0000-0001-6769-9483](https://orcid.org/0000-0001-6769-9483) · `seemabmehmood26@gmail.com`) | **Organization:** MoLab Pakistan (`@molabpk` · `molabpakistan@gmail.com`)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24827980.svg)](https://doi.org/10.5281/zenodo.24827980)
[![Status: Verified](https://img.shields.io/badge/Verification-67%2F67%20Pytest%20Passed-059669)]()
[![Analytical Accuracy](https://img.shields.io/badge/Analytical%20L2%20Error-2.79e--9-2563eb)]()
[![Mass Conservation](https://img.shields.io/badge/Neumann%20Mass%20Drift-3.55e--16-0f766e)]()
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776ab)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-slate)]()

---

## Overview

**MoLab-BM-001** is the flagship inaugural computational benchmark published by **Mathematical Oncology Lab Pakistan (MoLab Pakistan)**. It establishes an audit-grade, fully reproducible reference implementation and adversarial verification suite for the **1D Fisher–KPP reaction–diffusion model of solid tumor (glioblastoma) growth and invasion** under homogeneous Neumann (zero-flux) boundary conditions:

$$\frac{\partial u}{\partial t} = D \frac{\partial^2 u}{\partial x^2} + \rho \, u \left(1 - \frac{u}{K}\right), \qquad \left.\frac{\partial u}{\partial x}\right|_{x=0} = \left.\frac{\partial u}{\partial x}\right|_{x=L} = 0$$

where $u(x, t)\ [\text{cells}/\text{mm}^3]$ is tumor cell density, $D\ [\text{mm}^2/\text{day}]$ is cellular invasion diffusivity, $\rho\ [\text{day}^{-1}]$ is net proliferation rate, and $K\ [\text{cells}/\text{mm}^3]$ is local carrying capacity.

### Why This Benchmark Matters

1. **Zero Unverified Claims:** Built using a strict three-role scientific governance pipeline (`@architect` → `@modeler` → `@verifier`), where the independent auditor never sees the builder's self-reported summary and validates directly against closed-form analytical theory.
2. **Billionth-Level Analytical Fidelity:** Achieves $E_{L_2}^{\text{rel}} = 2.79 \times 10^{-9}$ on the exact nonlinear Ablowitz–Zeppetella traveling wave (over 300× tighter than the $10^{-6}$ benchmark threshold) and machine-precision mass conservation ($\le 3.55 \times 10^{-16}$) under closed Neumann boundaries.
3. **Clinically Grounded Physics:** Reproduces realistic glioblastoma radial expansion ($D = 0.03\ \text{mm}^2/\text{day}$, $\rho = 0.012\ \text{day}^{-1}$, $c^* = 2\sqrt{D\rho} \approx 0.03795\ \text{mm/day} \approx 13.85\ \text{mm/year}$), finite-time Bramson / Ebert–van Saarloos wave-speed lag, and KPP tail-dispersion dynamics in ~0.11 s per 1-year simulation.
4. **Hard Stability Guarantees:** Automatically computes and asserts spectral/SSP CFL stability criteria *before* time-stepping—rejecting unstable configurations with quantitative diagnostics and prohibiting silent numerical clipping.

---

## Verification Summary (`67 / 67 Passed`)

| Benchmark / Invariant | Measured Result | Required Target | Status |
| :--- | :--- | :--- | :--- |
| Solver compactness & integrity (`src/fisher_kpp.py`) | `275` lines; `0` silent `np.clip` calls | `< 300` lines; zero clipping | **PASS** |
| Pre-stepping CFL enforcement (all schemes & edge $T$) | 100% unstable `dt` rejected before step 0 | Mandatory `ValueError` | **PASS** |
| Zero diffusion ($D = 0$, exact logistic ODE) | $E_{L_2}^{\text{rel}}(T) = 1.87 \times 10^{-10}$ | $< 10^{-6}$ | **PASS** |
| Zero proliferation ($\rho = 0$, Neumann cosine modes) | $E_{L_2}^{\text{rel}}(T) = 2.47 \times 10^{-9}$ | $< 10^{-6}$ | **PASS** |
| Neumann discrete mass conservation ($\rho = 0$) | $\le 3.55 \times 10^{-16}$ (RK4), $\le 4.26 \times 10^{-14}$ (SSP-RK3) | $< 10^{-12}$ | **PASS** |
| Strict maximum principle (Heaviside IC, SSP-RK3, $\mathrm{CFL}=1$) | $\min u = 0.0$, $\max u / K = 1.000000000000000$ | $0 \le u \le K$ | **PASS** |
| Ablowitz–Zeppetella exact traveling wave (dimless & GBM) | $E_{L_2}^{\text{rel}}(T) = 2.79 \times 10^{-9}$; speed err $1.95 \times 10^{-7}$ | $E_{L_2} < 10^{-6}$; speed $< 10^{-5}$ | **PASS** |
| Minimal traveling-wave speed ($c^* = 2\sqrt{D\rho}$) | $c_{[50,70]} = 1.9766$ vs EvS $1.9806$ ($0.20\%$ diff) | EvS diff $< 0.5\%$ | **PASS** |
| $(D, \rho)$ square-root scaling invariance (4 regimes) | $c_{\text{est}}/c^*$ spread $= 1.11 \times 10^{-16}$ | Spread $< 10^{-4}$ | **PASS** |
| Empirical convergence orders (spatial / temporal) | Spatial `3.999` / `2.000`; Temporal `3.997` / `2.994` | $\ge 3.9, 1.9, 3.9, 2.9$ | **PASS** |

![MoLab-BM-001 Verified Benchmark Results](results/fisher_kpp_benchmark.png)

---

## Quickstart & Independent Reproduction

### 1. Install Environment (Python 3.11+)

```bash
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

### 2. Run the Full 67-Test Scientific Verification Suite

```bash
# Linux / macOS:
PYTHONPATH=. pytest -v

# Windows (PowerShell):
$env:PYTHONPATH="."; pytest -v
```

### 3. Minimal Python Usage Example

```python
import numpy as np
from src.fisher_kpp import FisherKPPParams, solve_fisher_kpp, nondimensionalize_params

# Clinical Glioblastoma (GBM) 1-year simulation
D, rho, K = 0.03, 0.012, 1.0e6
ell = nondimensionalize_params(D, rho, K, 100.0, 365.0)["L_scale"]

params = FisherKPPParams(D=D, rho=rho, K=K, L=100.0, T=365.0, nx=400)
res = solve_fisher_kpp(
    params,
    u0=lambda x: K * np.exp(-0.5 * (x / (2.0 * ell)) ** 2),
)
print(f"CFL={res.cfl.cfl:.3f} (stable={res.cfl.is_stable}), runtime={res.runtime_seconds:.3f}s")
```

---

## Repository Structure

```text
molab_pde_benchmark/
├── GEMINI.md                     # MoLab scientific & numerical integrity standards
├── AGENTS.md                     # Multi-agent role separation (@architect, @modeler, @verifier)
├── src/
│   ├── __init__.py               # Public API exports
│   └── fisher_kpp.py             # Core vectorized 1D Fisher–KPP solver (275 lines)
├── tests/
│   └── test_fisher_kpp.py        # 67 independent analytical, edge-case & invariance tests
├── baseline/
│   └── fisher_kpp_analytical_benchmarks.json  # Closed-form analytical reference values
├── results/
│   ├── METHODS.md                # Full mathematical & numerical methods specification
│   ├── run_log.json              # Pinned-seed (42) runtime, dx, dt, CFL & tolerance logs
│   ├── fisher_kpp_benchmark.png  # 300 DPI publication figure
│   └── fisher_kpp_benchmark.svg  # Vector publication figure
├── publish/                      # Website deployment bundle (HTML, CMS Markdown, OG card, press kit)
├── CITATION.cff                  # Machine-readable citation metadata
├── LICENSE                       # MIT License (code) / CC-BY-4.0 (docs & data)
├── pyproject.toml                # Modern Python packaging metadata
└── requirements.txt              # Minimal scientific stack dependencies
```

---

## Citation

If you use **MoLab-BM-001** in academic research, benchmarks, or teaching, please cite [CITATION.cff](CITATION.cff) or use:

```bibtex
@software{mehmood_molab_pakistan_bm001_2026,
  author       = {Mehmood, Seemab and {Mathematical Oncology Lab Pakistan (MoLab Pakistan)}},
  title        = {{MoLab-BM-001: 1D Fisher--KPP Reaction--Diffusion Tumor Growth Benchmark}},
  year         = {2026},
  month        = dec,
  version      = {1.0.0},
  publisher    = {Zenodo / Mathematical Oncology Lab Pakistan},
  doi          = {10.5281/zenodo.24827980},
  url          = {https://doi.org/10.5281/zenodo.24827980},
  note         = {Website: https://sites.google.com/view/molab-pakistan/home; GitHub: https://github.com/molabpk/molab-bm001-fisher-kpp; Lead Author ORCID: https://orcid.org/0000-0001-6769-9483}
}
```

**APA Citation:**
> Mehmood, S., & Mathematical Oncology Lab Pakistan (MoLab Pakistan). (2026). *MoLab-BM-001: 1D Fisher–KPP Reaction–Diffusion Tumor Growth Benchmark* (Version 1.0.0) [Computer software & benchmark suite]. Zenodo. https://doi.org/10.5281/zenodo.24827980

## Contact

- **Official Website:** https://sites.google.com/view/molab-pakistan/home
- **GitHub:** https://github.com/molabpk (`MoLab Pakistan`)
- **Organization Email:** `molabpakistan@gmail.com`
- **Lead Author:** Dr. Seemab Mehmood (`seemabmehmood26@gmail.com`, ORCID: https://orcid.org/0000-0001-6769-9483)

## License

- **Source Code (`/src`, `/tests`):** Released under the [MIT License](LICENSE).
- **Benchmark Data, Figures & Documentation (`/baseline`, `/results`, `/publish`):** Released under **CC BY 4.0** (attribution to Mathematical Oncology Lab Pakistan).
