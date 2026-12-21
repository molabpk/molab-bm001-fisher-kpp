# MoLab-BM-002 & MoLab-BM-003 Social Media Posters & Ready-to-Post Captions

**Release:** MoLab Glioblastoma PDE Benchmark Suite v2.0.0 (`MoLab-BM-002` + `MoLab-BM-003`)  
**Organization:** Mathematical Oncology Lab Pakistan (**MoLab Pakistan**)  
**Lead Author:** Dr. Seemab Mehmood ([ORCID: 0000-0001-6769-9483](https://orcid.org/0000-0001-6769-9483))  
**Portal:** https://sites.google.com/view/molab-pakistan/home  
**Zenodo DOI (v2.0.0):** https://doi.org/10.5281/zenodo.25487997  
**GitHub:** https://github.com/molabpk/molab-bm001-fisher-kpp

---

## Poster Assets Generated (`publish/assets/`)

| Poster File | Resolution | Platform |
| :--- | :---: | :--- |
| `bm002_bm003_linkedin_poster.png` | `1200 × 1200` (1:1) | **LinkedIn Feed** (Primary Launch Infographic) |
| `bm002_bm003_instagram_post.png` | `1080 × 1350` (4:5) | **Instagram Feed** (Slide 1; pair with `bm002_verification.png` & `bm003_recurrence_comparison.png` as Slides 2–3) |
| `bm002_bm003_instagram_story.png` | `1080 × 1920` (9:16) | **Instagram Story / WhatsApp Status / LinkedIn Mobile** |
| `bm002_bm003_og_card.png` | `1200 × 630` (1.91:1) | **Website Open Graph / X (Twitter) Card** |

---

## 1. LinkedIn Post — Version A (Clinicians, Neurosurgeons, Researchers & General Audience)
**Attach:** `publish/assets/bm002_bm003_linkedin_poster.png` (or as a 3-image carousel with `results/bm002_verification.png` and `results/bm003_recurrence_comparison.png`)

**Copy-Paste Caption:**

Proud to share a major translational milestone from **Mathematical Oncology Lab Pakistan (MoLab Pakistan)**: **MoLab-BM-002** and **MoLab-BM-003** are officially live and archived on GitHub & Zenodo!

When a neurosurgeon removes the visible contrast-enhancing core of a glioblastoma, ~85% of recurrences still emerge within 2 cm of the surgical cavity—almost never as a uniform sphere, but along **white-matter tracts**.

Building on our 1D analytical baseline (BM-001), we engineered and independently verified two full 3D neuro-oncology benchmarks:

🔹 **MoLab-BM-002 (3D Brain Anatomy & Stupp Chemoradiation Engine):**
Models 3D anisotropic invasion across White Matter ($D_{\text{white}} = 5 D_{\text{gray}}$), Gray Matter, and strict zero-flux CSF ventricles, coupled with **surgical resection**, **60 Gy / 30-fraction Linear-Quadratic radiotherapy**, and **1.8-hour half-life temozolomide (TMZ) pharmacokinetics**.
• Conserves 3D cell mass to machine precision (**4.55 × 10⁻¹⁵**) across skull, ventricle & resection cavity boundaries
• Captures **13.5× tumor burden suppression** under Gross Total Resection + Stupp chemoradiation while revealing the microscopic residual rim that drives Day-180 relapse

🔹 **MoLab-BM-003 (Longitudinal Clinical MRI Calibration & Benchmark):**
Combines offline HIPAA DICOM PHI de-identification, **SimpleITK 3D rigid registration**, and parallel **Optuna Bayesian parameter fitting** across longitudinal post-op and follow-up MRIs (compatible with LUMIERE, UPenn-GBM & UCSF-PDGM).
• **0.957 T1Gd Dice** & **0.965 T2-FLAIR Dice** on Day-90 recurrence margins
• Cuts 95th-percentile Hausdorff boundary error nearly in half (**2.00 mm vs. 3.82 mm**) compared to isotropic constant-diffusion models

100% open-source (MIT & CC-BY-4.0) for researchers, medical physicists, and computational oncology teams worldwide:

🌐 Official Portal: https://sites.google.com/view/molab-pakistan/home
📄 Zenodo DOI (v2.0.0): https://doi.org/10.5281/zenodo.25487997
💻 GitHub Suite: https://github.com/molabpk/molab-bm001-fisher-kpp
📧 Collaborations: molabpakistan@gmail.com

*(Research & benchmarking software; not cleared for primary clinical diagnosis or surgical navigation.)*

#MoLabPakistan #MathematicalOncology #NeuroOncology #Glioblastoma #Neurosurgery #MedicalImaging #ComputationalOncology #OpenScience #ScientificComputing #PakistanResearch #AIInHealthcare

---

## 2. LinkedIn Post — Version B (Technical PDE / Medical Imaging / ML Audience)
**Attach:** `publish/assets/bm002_bm003_linkedin_poster.png`

**Copy-Paste Caption:**

**MoLab-BM-002 & MoLab-BM-003 (v2.0.0) are live — 3D Anisotropic GBM Reaction–Diffusion–Therapy & Longitudinal MRI Bayesian Calibration from Mathematical Oncology Lab Pakistan.**

We extended our verified 1D Fisher–KPP baseline (`MoLab-BM-001`) into a full 3D Finite-Volume + clinical MRI inverse-modeling pipeline:

**1. Numerical PDE & Therapy Physics (`bm002_3d_therapy`):**
• **3D Harmonic-Mean Finite Volumes:** $\partial_t c = \nabla \cdot (D(\mathbf{x})\nabla c) + \rho c(1 - c/K) - \mathcal{R}_{\text{RT}} - \gamma_{\text{TMZ}} C(t)c$ with $D_w = 5 D_g$ and strict $\mathbf{n}\cdot\nabla c = 0$ across skull, ventricular CSF, and dynamic surgical cavities
• **2nd-Order Strang Splitting:** Exact analytical logistic half-steps + symmetric zero-row-sum 3D Crank–Nicolson CG (`rtol=1e-13`), achieving `4.55e-15` mass drift on anisotropic grids
• **Clinical Stupp Operators:** Dynamic cavity boundary carving at $t_{\text{surg}}$, 30×2 Gy LQ survival $S = \exp(-\alpha d - \beta d^2)$, and analytical AUC integration of 1-compartment TMZ decay ($t_{1/2}=1.8\text{ h}$)

**2. Longitudinal MRI Inverse Problem (`bm003_mri_benchmark`):**
• Offline `pydicom` PS3.15 de-identification + relative-day timestamp shifting
• `SimpleITK` 6-DOF Mattes-MI `VersorRigid3DTransform` registration onto baseline post-op T1Gd (2.0 mm isotropic grid)
• Parallel `ProcessPoolExecutor` + `optuna` TPE calibration of $(D_{\text{white}}, \rho)$ at Swanson thresholds ($0.80K$ T1Gd, $0.16K$ T2-FLAIR):
  → **T1Gd Dice:** `0.957 ± 0.023` (`HD95 = 1.33 mm`) vs. `0.891` isotropic baseline
  → **FLAIR Dice:** `0.965 ± 0.024` (`HD95 = 2.00 mm`) vs. `0.860` (`HD95 = 3.82 mm`) isotropic baseline

Lead Author: Dr. Seemab Mehmood (ORCID: https://orcid.org/0000-0001-6769-9483)
📄 Zenodo DOI (v2.0.0): https://doi.org/10.5281/zenodo.25487997
💻 Code & Suite: https://github.com/molabpk/molab-bm001-fisher-kpp
🌐 Portal: https://sites.google.com/view/molab-pakistan/home

#MathematicalOncology #PDE #MedicalImageAnalysis #SimpleITK #BayesianOptimization #Glioblastoma #ScientificPython #OpenScience #MoLabPakistan

---

## 3. Instagram Feed Post Caption (4:5 Poster + Optional Carousel)
**Upload:**
- **Slide 1:** `publish/assets/bm002_bm003_instagram_post.png` (`1080 × 1350`)
- **Slide 2 (Optional):** `results/bm002_verification.png`
- **Slide 3 (Optional):** `results/bm003_recurrence_comparison.png`

**Copy-Paste Caption:**

Where does a brain tumor return after surgery—and can 3D math + MRI physics predict the path? 🧠🔬

**Mathematical Oncology Lab Pakistan (MoLab Pakistan)**, led by Dr. Seemab Mehmood, just released **MoLab-BM-002 & MoLab-BM-003 (v2.0)** — our open-science 3D glioblastoma therapy & clinical MRI benchmark suite!

Even after surgery removes the bright tumor core seen on MRI, microscopic cells remain hidden in surrounding tissue and travel preferentially along **white-matter highways**.

What’s inside v2.0:
✅ **MoLab-BM-002:** 3D brain anatomy (White Matter, Gray Matter & zero-flux CSF ventricles) + Virtual Surgical Resection + 60 Gy Radiotherapy + Temozolomide chemotherapy physics (**4.55 × 10⁻¹⁵** mass accuracy & **13.5×** tumor suppression).
✅ **MoLab-BM-003:** Offline hospital DICOM privacy stripper + 3D SimpleITK MRI registration + Bayesian AI fitting that predicts Day-90 recurrence contours with **96.5% FLAIR Dice overlap** and **2.0 mm boundary precision**!

**3 key takeaways:**
1️⃣ Tumors infiltrate **5× faster** along white-matter tracts than cortical gray matter.
2️⃣ Surgery + Stupp chemoradiation dramatically shrinks tumor load, yet sub-MRI margin cells drive perilesional relapse.
3️⃣ Accounting for 3D brain tissue structure cuts recurrence boundary error **nearly in half** vs. uniform models.

🔗 Explore live via link in bio: `sites.google.com/view/molab-pakistan/home`
💻 Open-source Python suite on GitHub: `@molabpk`
📧 Collaborations: `molabpakistan@gmail.com`

#MoLabPakistan #MathematicalOncology #BrainTumorResearch #Glioblastoma #Neurosurgery #MedicalImaging #MRI #AIForScience #ComputationalBiology #OpenScience #STEMPakistan #PakistanScience #CancerResearch

---

## 4. Instagram Story / WhatsApp Status Kit
**Upload:** `publish/assets/bm002_bm003_instagram_story.png` (`1080 × 1920`)
- **Link Sticker URL:** `https://sites.google.com/view/molab-pakistan/home`
- **Link Sticker Text:** `Explore BM-002 & BM-003 Live`
- **WhatsApp Status / Group Text:**
  > 🚀 **MoLab-BM-002 & BM-003 (v2.0) Are Live!**
  > Mathematical Oncology Lab Pakistan (led by Dr. Seemab Mehmood) has released our 3D Glioblastoma Surgery + Stupp Chemoradiation solver & Longitudinal Clinical MRI Benchmark (`0.965` FLAIR Dice, `2.0 mm` HD95 margin accuracy, MIT open source).
  > 🌐 Portal: https://sites.google.com/view/molab-pakistan/home
  > 💻 GitHub: https://github.com/molabpk/molab-bm001-fisher-kpp
