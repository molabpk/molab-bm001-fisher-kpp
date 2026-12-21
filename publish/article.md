---
title: "MoLab-BM-001: 1D Fisher–KPP Reaction–Diffusion Tumor Growth Benchmark"
subtitle: "Inaugural Open-Science Benchmark Published by Mathematical Oncology Lab Pakistan (MoLab Pakistan)"
benchmark_id: "MoLab-BM-001"
version: "1.0.0"
date: "2026-12-04"
author: "Dr. Seemab Mehmood (Mathematical Oncology Lab Pakistan — MoLab Pakistan)"
author_orcid: "https://orcid.org/0000-0001-6769-9483"
author_email: "seemabmehmood26@gmail.com"
organization: "Mathematical Oncology Lab Pakistan (MoLab Pakistan)"
organization_email: "molabpakistan@gmail.com"
website: "https://sites.google.com/view/molab-pakistan/home"
github: "https://github.com/molabpk/molab-bm001-fisher-kpp"
doi: "10.5281/zenodo.24827980"
slug: "bm-001-fisher-kpp"
status: "Verified (67/67 Pytest Checks Passed)"
license_code: "MIT"
license_data: "CC-BY-4.0"
featured_image: "assets/og-card.png"
tags:
  - Mathematical Oncology
  - Glioblastoma
  - Fisher-KPP
  - Scientific Benchmarks
  - Open Science
  - MoLab Pakistan
summary: "MoLab Pakistan's inaugural open-science benchmark delivers an audit-grade, vectorized 1D Fisher–KPP glioblastoma invasion solver verified across 67 independent analytical, mass-conservation, stability, and traveling-wave checks."
---

# MoLab-BM-001: 1D Fisher–KPP Reaction–Diffusion Tumor Growth Benchmark

**Inaugural Open-Science Release — [Mathematical Oncology Lab Pakistan (MoLab Pakistan)](https://sites.google.com/view/molab-pakistan/home)**  
**Lead Author:** Dr. Seemab Mehmood ([ORCID: 0000-0001-6769-9483](https://orcid.org/0000-0001-6769-9483) · `seemabmehmood26@gmail.com`)  
**Organization:** MoLab Pakistan (`@molabpk` · `molabpakistan@gmail.com`)  
**Version:** `1.0.0` | **DOI:** [10.5281/zenodo.24827980](https://doi.org/10.5281/zenodo.24827980) | **Verification:** `67 / 67 Pytest Passed` | **Code:** MIT | **Data & Figures:** CC-BY-4.0

---

## Executive Summary

**MoLab-BM-001** is the foremost and inaugural computational benchmark published by **Mathematical Oncology Lab Pakistan (MoLab Pakistan)**. It establishes an open, fully reproducible, and adversarially audited reference implementation of the **1D Fisher–KPP reaction–diffusion model of solid tumor (glioblastoma) growth and tissue invasion** under homogeneous Neumann (zero-flux) boundary conditions.

In plain terms, the model captures the tug-of-war between two biological drivers of tumor progression:
1. **Cellular invasion ($D$):** How fast tumor cells migrate outward into surrounding healthy tissue.
2. **Net proliferation ($\rho$):** How fast tumor cells divide locally up to the tissue carrying capacity ($K$).

Every line of solver code (`src/fisher_kpp.py`, 275 lines), analytical ground truth (`baseline/fisher_kpp_analytical_benchmarks.json`), runtime log (`results/run_log.json`), and test assertion (`tests/test_fisher_kpp.py`) is openly published so researchers, clinicians, and students in Pakistan and worldwide can independently inspect, reproduce, and build upon it.

---

## Key Scientific & Clinical Insights

1. **Early Tumor Growth Appears Deceptively Slow (Bramson Lag):**  
   A newly localized tumor core does not jump immediately to its asymptotic invasion speed $c^* = 2\sqrt{D\rho}$. Instead, the front accelerates gradually from below along the Bramson / Ebert–van Saarloos logarithmic trajectory—verified by our benchmark to within **0.20%** on the asymptotic window. Clinically, early follow-up scans can therefore underestimate long-term expansion speed.

2. **Microscopic Invisible Margins Accelerate Spread by 25%+:**  
   While any compact or sharply bounded tumor converges to the minimal wave speed $c^* = 2\sqrt{D\rho}$, our tail-dispersion benchmark confirms that even a faint, shallowly decaying fringe of infiltrating cells ($\beta = 0.5\lambda^*$) drives the macroscopic tumor wave at $c = 2.5\sqrt{D\rho}$ (verified to $7.4 \times 10^{-7}$ relative error). This mathematically illustrates why diffuse glioblastoma margins beyond visible MRI borders play a decisive role in recurrence.

3. **Square-Root Resistance to Single-Pathway Therapy ($c^* = 2\sqrt{D\rho}$):**  
   Verified across four parameter regimes—including clinical glioblastoma ($D = 0.03\ \text{mm}^2/\text{day}$, $\rho = 0.012\ \text{day}^{-1}$, $c^* \approx 13.85\ \text{mm/year}$)—with $1.11 \times 10^{-16}$ scaling spread. Because invasion speed scales as the square root of $D\rho$, reducing proliferation $\rho$ by **75%** alone cuts radial expansion speed by only **50%**, highlighting the mathematical case for combining anti-proliferative and anti-invasive therapies.

---

## Benchmark Figure

![MoLab-BM-001 Verified Benchmark Results](assets/fisher_kpp_benchmark.png)

*Figure 1: **(A)** 1-year clinical glioblastoma infiltration under homogeneous Neumann boundaries showing an early diffusive core dip followed by logistic regrowth and steady expansion ($c^* \approx 0.0379\ \text{mm/day}$). **(B)** Numerical front velocity converging from below toward $c^* = 2\sqrt{D\rho}$ in tight agreement with Bramson / Ebert–van Saarloos asymptotics. **(C)** Mesh-refinement verification confirming exact 4th-order and 2nd-order spatial convergence alongside the Ablowitz–Zeppetella exact traveling-wave benchmark ($L_2 = 2.79 \times 10^{-9}$).*

---

## Governing Mathematics & Numerical Guarantees

$$\frac{\partial u}{\partial t} = D \frac{\partial^2 u}{\partial x^2} + \rho \, u \left(1 - \frac{u}{K}\right), \qquad \left.\frac{\partial u}{\partial x}\right|_{x=0} = \left.\frac{\partial u}{\partial x}\right|_{x=L} = 0$$

- **Dual Verified Discretizations:**
  - **4th-Order Neumann FD + RK4 (Default):** Achieves $O(\Delta x^4 + \Delta t^4)$ accuracy, reaching $L_2 \sim 10^{-9}$ on smooth closed-form benchmarks in fractions of a second.
  - **2nd-Order Conservative Finite Volume + SSP-RK3:** Provably guarantees the strict discrete maximum principle $0 \le u_i^n \le K$ without silent clipping, even for discontinuous surgical resection boundaries.
- **Mandatory Pre-Stepping CFL Enforcement:** Automatically computes spectral/SSP stability limits before step 0 and raises `ValueError` with exact diagnostics if violated.
- **Degenerate-Safe Dimensional Integration:** Seamlessly supports $D = 0$ (pure logistic growth), $\rho = 0$ (pure Neumann diffusion), and $D = \rho = 0$ with zero special-case division errors.

---

## Independent Verification Summary (`67 / 67 Passed`)

Built under MoLab Pakistan's three-role adversarial verification protocol (`@architect` specifies → `@modeler` builds → `@verifier` audits independently without seeing `@modeler`'s self-reported summary):

| Audit Benchmark | Measured Metric | Required Target | Verdict |
| :--- | :--- | :--- | :--- |
| Solver code compactness & zero silent clipping | `275` lines; `0` `np.clip` calls | `< 300` lines; `0` clipping | **PASS** |
| Pre-stepping CFL rejection (all schemes & edge $T$) | 100% unstable `dt` raise `ValueError` | Mandatory pre-step check | **PASS** |
| Zero diffusion ($D = 0$, exact logistic ODE) | $E_{L_2}^{\text{rel}} = 1.87 \times 10^{-10}$ | $< 10^{-6}$ | **PASS** |
| Zero proliferation ($\rho = 0$, cosine Neumann modes) | $E_{L_2}^{\text{rel}} = 2.47 \times 10^{-9}$ | $< 10^{-6}$ | **PASS** |
| Neumann discrete mass conservation ($\rho = 0$) | $\le 3.55 \times 10^{-16}$ (RK4), $\le 4.26 \times 10^{-14}$ (SSP-RK3) | $< 10^{-12}$ | **PASS** |
| Strict maximum principle (Heaviside, SSP-RK3, $\mathrm{CFL}=1$) | $\min u = 0.0$, $\max u / K = 1.000000000000000$ | $0 \le u \le K$ | **PASS** |
| Ablowitz–Zeppetella exact traveling wave | $E_{L_2}^{\text{rel}} = 2.79 \times 10^{-9}$; speed err $1.95 \times 10^{-7}$ | $E_{L_2} < 10^{-6}$; speed $< 10^{-5}$ | **PASS** |
| Minimal traveling-wave speed ($c^* = 2\sqrt{D\rho}$) | $c_{[50,70]} = 1.9766$ vs EvS $1.9806$ ($0.20\%$ diff) | EvS diff $< 0.5\%$ | **PASS** |
| $(D, \rho)$ scaling invariance across 4 regimes | $c_{\text{est}}/c^*$ spread $= 1.11 \times 10^{-16}$ | Spread $< 10^{-4}$ | **PASS** |
| Empirical convergence orders | Spatial `3.999` / `2.000`; Temporal `3.997` / `2.994` | $\ge 3.9, 1.9, 3.9, 2.9$ | **PASS** |

---

## Reproduce & Cite

```bash
git clone https://github.com/molabpk/molab-bm001-fisher-kpp.git
cd molab-bm001-fisher-kpp
pip install -r requirements.txt
PYTHONPATH=. pytest -v
```

**Citation (APA):**
> Mehmood, S., & Mathematical Oncology Lab Pakistan (MoLab Pakistan). (2026). *MoLab-BM-001: 1D Fisher–KPP Reaction–Diffusion Tumor Growth Benchmark* (Version 1.0.0) [Computer software & benchmark suite]. Zenodo. https://doi.org/10.5281/zenodo.24827980

**Contact:** `molabpakistan@gmail.com` | Lead Author: `seemabmehmood26@gmail.com` (ORCID: https://orcid.org/0000-0001-6769-9483)
