<p align="center">
  <img src="publish/assets/molab-emblem.png" alt="MoLab Pakistan Official Logo" width="96" />
</p>

# MoLab Glioblastoma PDE Benchmark Suite (v2.0.0): BM-001 · BM-002 · BM-003

**Open-Science Computational Neuro-Oncology Suite — [Mathematical Oncology Lab Pakistan (MoLab Pakistan)](https://sites.google.com/view/molab-pakistan/home)**  
**Lead Author:** Dr. Seemab Mehmood ([ORCID: 0000-0001-6769-9483](https://orcid.org/0000-0001-6769-9483) · `seemabmehmood26@gmail.com`) | **Organization:** MoLab Pakistan (`@molabpk` · `molabpakistan@gmail.com`)

[![DOI v2.0.0](https://zenodo.org/badge/DOI/10.5281/zenodo.25487997.svg)](https://doi.org/10.5281/zenodo.25487997)
[![DOI v1.0.0](https://zenodo.org/badge/DOI/10.5281/zenodo.24827980.svg)](https://doi.org/10.5281/zenodo.24827980)
[![BM-001 Verified](https://img.shields.io/badge/BM--001-67%2F67%20Analytical%20Passed-059669)]()
[![BM-002 3D Mass Drift](https://img.shields.io/badge/BM--002%203D%20Mass%20Drift-4.55e--15-0f766e)]()
[![BM-003 MRI FLAIR Dice](https://img.shields.io/badge/BM--003%20FLAIR%20Dice-0.965%20(HD95%202.0mm)-2563eb)]()
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776ab)]()
[![License: MIT](https://img.shields.io/badge/License-MIT%20%2F%20CC--BY--4.0-slate)]()

> **Research & Benchmarking Disclaimer:** This software suite is developed strictly for open-science computational oncology research, numerical PDE verification, and retrospective imaging benchmarks. It is **not** cleared or intended for primary clinical diagnosis, radiotherapy treatment planning, or intraoperative surgical navigation.

---

## Suite Overview

Published by **Mathematical Oncology Lab Pakistan (MoLab Pakistan)**, this repository provides three progressive, independently verified computational benchmarks bridging closed-form reaction–diffusion mathematics to 3D Stupp-protocol chemoradiation and longitudinal patient MRI calibration:

| Benchmark | Scope & Physics | Key Verified Metrics | Package |
| :--- | :--- | :--- | :--- |
| **MoLab-BM-001** | **1D Fisher–KPP Analytical Baseline:** 4th-order RK4 & 2nd-order FV SSP-RK3 with pre-stepping CFL enforcement | `67/67` pytest passed · AZ wave $L_2 = 2.79 \times 10^{-9}$ · Mass drift $\le 3.55 \times 10^{-16}$ | `src/` & `tests/` |
| **MoLab-BM-002** | **3D Anisotropic Brain & Stupp Therapy Solver:** NIfTI WM/GM/CSF masks ($D_w = 5D_g$, $D_{\text{csf}}=0$), surgical resection, 60 Gy LQ RT, and 1.8h half-life TMZ PK/PD | 3D mass drift `4.55e-15` · `2.20×` net WM/GM front advance · `13.5×` Day-180 Stupp tumor suppression | `bm002_3d_therapy/` |
| **MoLab-BM-003** | **Longitudinal Clinical MRI Calibration:** Offline HIPAA DICOM anonymizer, `SimpleITK` 3D rigid registration (2.0 mm grid), and parallel `optuna` TPE Bayesian fitting | **0.957** T1Gd Dice (`HD95 = 1.33 mm`) · **0.965** FLAIR Dice (`HD95 = 2.00 mm` vs. `3.82 mm` isotropic) | `bm003_mri_benchmark/` |

---

## 1. MoLab-BM-002: 3D Anisotropic Brain & Stupp Chemoradiation Benchmark (`bm002_3d_therapy/`)

Models 3D glioblastoma invasion across heterogeneous brain parenchyma $\Omega(t) \subset \mathbb{R}^3$ with strict zero-flux Neumann boundary conditions across the outer skull, internal CSF ventricles, and post-operative surgical resection cavities:

$$\frac{\partial c}{\partial t} = \nabla \cdot \big(D(\mathbf{x}) \nabla c\big) + \rho \, c \left(1 - \frac{c}{K}\right) - \mathcal{R}_{\text{RT}}(\mathbf{x}, t) - \gamma_{\text{TMZ}} \, C(t) \, c, \qquad \mathbf{n} \cdot \big(D(\mathbf{x})\nabla c\big) = 0 \text{ on } \partial\Omega_{\text{skull}} \cup \partial\Omega_{\text{CSF}} \cup \partial\Omega_{\text{cavity}}(t)$$

* **Harmonic-Mean Finite Volumes (`geometry.py`):** Loads 3D `.nii.gz` tissue segmentations via `nibabel` (plus a built-in concentric 3D spherical brain phantom) with $D_{\text{white}} = 5.0 \, D_{\text{gray}}$ and $D_{\text{csf}} = 0.0\ \text{mm}^2/\text{day}$.
* **Clinical Stupp Operators (`therapy_ops.py`):** Dynamic surgical cavity debulking + zero-flux boundary update at $t = t_{\text{surg}}$, 30 weekday 2.0 Gy Linear–Quadratic radiation fractions ($S(d) = \exp(-\alpha d - \beta d^2)$), and exact analytical AUC integration of 1-compartment oral temozolomide ($t_{1/2} = 1.8\ \text{h}$) across concurrent ($75\ \text{mg/m}^2$) and 28-day adjuvant ($150\text{–}200\ \text{mg/m}^2$, days 1–5) cycles.
* **Fast 2nd-Order 3D Strang Solver (`solver_3d.py`):** Exact analytical logistic half-steps coupled with symmetric zero-row-sum 3D Crank–Nicolson Conjugate Gradient (`scipy.sparse.linalg.cg`, `rtol=1e-13`).

![MoLab-BM-002 3D Verification](results/bm002_verification.png)

---

## 2. MoLab-BM-003: Longitudinal Clinical MRI Calibration & Benchmark (`bm003_mri_benchmark/`)

End-to-end medical imaging and inverse-modeling benchmark calibrating patient-specific $(D_{\text{white}}, \rho)$ between post-op baseline and follow-up MRIs:

1. **Offline DICOM De-Identification (`anonymize_dicom.py`):** Strips HIPAA / DICOM PS3.15 PHI tags (`PatientName`, `PatientID`, `PatientBirthDate`, `InstitutionName`, `ReferringPhysicianName`, `StudyDate`, and private tags), shifts timestamps to relative day offsets (`Day 0` baseline), and exports clean `.nii.gz` series.
2. **3D Longitudinal Registration (`preprocess_cohort.py`):** Supports **LUMIERE**, **UPenn-GBM**, **UCSF-PDGM**, and local layouts; rigidly registers follow-up `T1Gd`, `T2-FLAIR`, and tumor masks onto baseline post-op `T1Gd` via `SimpleITK` (`VersorRigid3DTransform` + Mattes Mutual Information) and resamples to an isotropic `2.0 × 2.0 × 2.0 mm` grid.
3. **Parallel Bayesian Fitting & Evaluation (`fit_patient.py`, `evaluate_benchmark.py`):** Fits $(D_{\text{white}}, \rho)$ via `optuna` TPE (`ProcessPoolExecutor`) against Swanson visibility margins ($c > 0.80K$ T1Gd, $c > 0.16K$ T2-FLAIR):

| Model | Mean $D_{\text{white}}$ (mm²/d) | Mean $\rho$ (1/d) | T1Gd Dice | FLAIR Dice | T1Gd HD95 (mm) | FLAIR HD95 (mm) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **BM-002 (3D Heterogeneous + Stupp)** | `0.0862 ± 0.0496` | `0.0588 ± 0.0059` | **0.9569 ± 0.0234** | **0.9653 ± 0.0236** | **1.33 ± 0.94** | **2.00 ± 0.00** |
| **BM-001 (Isotropic Baseline)** | `0.0165 ± 0.0115` | `0.0439 ± 0.0066` | `0.8913 ± 0.0343` | `0.8602 ± 0.0363` | `2.49 ± 0.69` | `3.82 ± 0.25` |

![MoLab-BM-003 Longitudinal MRI Benchmark](results/bm003_recurrence_comparison.png)

---

## 3. MoLab-BM-001: 1D Fisher–KPP Analytical Foundation (`src/` & `tests/`)

$$\frac{\partial u}{\partial t} = D \frac{\partial^2 u}{\partial x^2} + \rho \, u \left(1 - \frac{u}{K}\right), \qquad \left.\frac{\partial u}{\partial x}\right|_{x=0} = \left.\frac{\partial u}{\partial x}\right|_{x=L} = 0$$

Passes **67 / 67** adversarial analytical checks ($E_{L_2}^{\text{rel}} = 2.79 \times 10^{-9}$ on Ablowitz–Zeppetella exact traveling wave, $\le 3.55 \times 10^{-16}$ Neumann mass drift, 0.20% match to Bramson / Ebert–van Saarloos wave asymptotics, zero silent `np.clip`).

![MoLab-BM-001 Verified Benchmark Results](results/fisher_kpp_benchmark.png)

---

## Quickstart & Full Reproduction

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install --prefer-binary -r requirements.txt

# 1. Verify BM-001 (67 1D analytical checks)
pytest tests/test_fisher_kpp.py -v

# 2. Verify BM-002 (3D mass conservation, WM/GM anisotropy & Stupp therapy)
python bm002_3d_therapy/verify_bm002.py

# 3. Verify BM-003 (3D SimpleITK registration + Optuna TPE longitudinal MRI benchmark)
python bm003_mri_benchmark/preprocess_cohort.py --generate-mock-cohort
python bm003_mri_benchmark/evaluate_benchmark.py
```

---

## Citation & License

* **Code License:** [MIT License](LICENSE) | **Figures, Docs & Reference Benchmarks:** CC-BY-4.0
* **Machine-Readable Metadata:** [`CITATION.cff`](CITATION.cff) & [`.zenodo.json`](.zenodo.json)

```bibtex
@software{mehmood2026molab_gbm_suite,
  author       = {Mehmood, Seemab and {Mathematical Oncology Lab Pakistan (MoLab Pakistan)}},
  title        = {{MoLab Glioblastoma PDE Benchmark Suite (v2.0.0): BM-001 (1D Fisher-KPP), BM-002 (3D Anisotropic Resection \& Stupp Therapy), and BM-003 (Longitudinal Clinical MRI Benchmark)}},
  year         = {2026},
  publisher    = {Zenodo},
  version      = {2.0.0},
  doi          = {10.5281/zenodo.25487997},
  url          = {https://doi.org/10.5281/zenodo.25487997}
}
```
