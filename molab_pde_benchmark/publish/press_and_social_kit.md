# MoLab-BM-001 Launch Communications, Graphics & Google Sites Publishing Kit

**Benchmark:** MoLab-BM-001 — 1D Fisher–KPP Reaction–Diffusion Tumor Growth Benchmark (v1.0.0)  
**Publisher:** Mathematical Oncology Lab Pakistan (**MoLab Pakistan**)  
**Official Website:** https://sites.google.com/view/molab-pakistan/home  
**GitHub:** https://github.com/molabpk/molab-bm001-fisher-kpp (`@molabpk`, Organization: MoLab Pakistan)  
**Organization Email:** `molabpakistan@gmail.com`  
**Lead Author:** Dr. Seemab Mehmood ([ORCID: 0000-0001-6769-9483](https://orcid.org/0000-0001-6769-9483) · `seemabmehmood26@gmail.com`)

---

## 1. Complete Branded Graphics Inventory (`publish/assets/`)

All graphics incorporate the official **MoLab Pakistan** crystal emblem, navy-and-emerald brand identity, live verified glioblastoma simulation curves, and `67 / 67` verification credentials:

| File | Dimensions | Best Platform / Use |
| :--- | :--- | :--- |
| `website-hero-banner.png` | `1920 × 640` px (3:1) | **Google Sites** wide Hero Banner / Benchmark page header |
| `og-card.png` | `1200 × 630` px (1.91:1) | **Website Open Graph**, LinkedIn link preview, X / Twitter card, WhatsApp preview |
| `linkedin-card.png` | `1200 × 1200` px (1:1) | **LinkedIn** native feed infographic post (highest desktop & mobile clarity) |
| `instagram-post.png` | `1080 × 1350` px (4:5) | **Instagram** vertical feed post (maximum mobile screen share) |
| `instagram-story.png` | `1080 × 1920` px (9:16) | **Instagram Story**, WhatsApp Status, LinkedIn Story (safe UI margins built in) |
| `fisher_kpp_benchmark.png` / `.svg` | `4200 × 1425` px (300 DPI) | **Academic publication**, website Figure 1, GitHub README, slides |
| `molab-emblem.png` | `512 × 512` px (RGBA) | Transparent crystal emblem for website navbar, favicon, slides & headers |
| `molab-logo.jpg` | `1024 × 1024` px (RGB) | Original full official MoLab Pakistan logo with wordmark |

---

## 2. Step-by-Step Guide: Publishing Live on Google Sites + GitHub Pages

Because the official MoLab Pakistan site runs on **Google Sites** (`https://sites.google.com/view/molab-pakistan/home`), the cleanest zero-cost setup is to host the full benchmark repository and interactive webpage on **GitHub Pages** (`@molabpk`) and feature/embed it directly inside Google Sites:

### Step A — Push Repository & Enable GitHub Pages (2 Minutes)
1. Create a public GitHub repository named `molab-bm001-fisher-kpp` under `@molabpk` (**MoLab Pakistan**).
2. Push this entire project directory to `https://github.com/molabpk/molab-bm001-fisher-kpp`.
3. In GitHub **Settings → Pages**, deploy the `publish/` folder (either via GitHub Actions static deploy or copying `publish/` to a `gh-pages` branch). Your live interactive benchmark page will be served at:
   `https://molabpk.github.io/molab-bm001-fisher-kpp/`
4. Create a GitHub Release tagged `v1.0.0` (and optionally link Zenodo to mint a permanent archival DOI).

### Step B — Publish on Google Sites (`sites.google.com/view/molab-pakistan/home`)
1. **Home Page Announcement:** Add the homepage banner copy (Section 3 below) linking to a new subpage called **Benchmarks → MoLab-BM-001**.
2. **Hero Header Image:** On the new Google Sites page, set **Header Type → Banner** and upload `publish/assets/website-hero-banner.png` (`1920 × 640`).
3. **Interactive Benchmark Embed:** Click **Insert → Embed → By URL** and paste `https://molabpk.github.io/molab-bm001-fisher-kpp/` (choose *Whole Page* and stretch full width) — visitors on Google Sites can then interact directly with the live 1D glioblastoma wave sliders, inspect the 67/67 verification ledger, and download figures/JSON/BibTeX right inside your Google Site!
4. **Alternative Native Google Sites Layout (No Embed Required):** Upload `publish/assets/fisher_kpp_benchmark.png` as the main figure, paste sections from `publish/article.md`, and add buttons linking directly to `https://github.com/molabpk/molab-bm001-fisher-kpp` and `mailto:molabpakistan@gmail.com`.

---

## 3. Website Homepage Announcement Banner & News Card

### Top Announcement Bar (1 Line)
> **NEW:** MoLab Pakistan publishes its inaugural open-science benchmark — **MoLab-BM-001: 1D Fisher–KPP Tumor Growth PDE** (67/67 verified checks, interactive wave explorer & open code). [Explore Benchmark →]

### Homepage Featured Card Blurb (55 Words)
> **MoLab-BM-001 (Inaugural Benchmark):** Mathematical Oncology Lab Pakistan’s first verified open-science benchmark, led by Dr. Seemab Mehmood, models 1D glioblastoma growth and invasion under closed tissue boundaries. Independently audited across 67 analytical, mass-conservation, stability, and traveling-wave tests with billionth-level accuracy, complete Python code, reproducible logs, and an interactive wave explorer.

---

## 4. Official Press Release / Academic Announcement

**FOR IMMEDIATE RELEASE**  
**Mathematical Oncology Lab Pakistan Publishes Inaugural Open-Science Benchmark (MoLab-BM-001) for Verified Tumor-Growth Simulation**

*December 4, 2026 — Pakistan* — **Mathematical Oncology Lab Pakistan (MoLab Pakistan)** today announced the release of **MoLab-BM-001**, the laboratory’s foremost and inaugural open-science computational benchmark for simulating solid tumor growth and tissue infiltration, led by **Dr. Seemab Mehmood** (ORCID: `0000-0001-6769-9483`).

Built on the foundational 1D Fisher–KPP reaction–diffusion equation with zero-flux anatomical boundaries, MoLab-BM-001 models how invasive tumors such as glioblastoma expand through the interplay of cellular proliferation and tissue migration. The release includes a compact, vectorized Python solver (275 lines), 67 independent automated scientific verification tests, closed-form analytical reference datasets, cryptographic SHA-256 artifact checksums, reproducible runtime logs, and an interactive web explorer open to students, clinicians, and researchers worldwide.

To guarantee scientific rigor, MoLab Pakistan developed the benchmark under a strict three-role adversarial verification protocol—separating mathematical specification (`@architect`), numerical implementation (`@modeler`), and independent scientific auditing (`@verifier`). On its first independent audit, the solver passed **100% of all 67 checks**, achieving a relative $L_2$ error of $2.79 \times 10^{-9}$ against the exact nonlinear Ablowitz–Zeppetella traveling wave, conserving total mass to $3.55 \times 10^{-16}$ under zero-flux Neumann boundaries, enforcing automatic pre-stepping CFL stability safeguards, and reproducing realistic clinical glioblastoma expansion rates ($c^* \approx 13.85\ \text{mm/year}$) in ~0.11 seconds.

“Computational oncology earns clinical and academic trust when every equation, stability boundary, and numerical claim can be independently reproduced,” said **Dr. Seemab Mehmood**, Lead Author at MoLab Pakistan. “Publishing MoLab-BM-001 openly—complete with adversarial verification and an interactive browser sandbox—sets the standard for all future benchmarks from Pakistan’s mathematical oncology community.”

**MoLab-BM-001** is freely available under the MIT License (code) and CC-BY-4.0 (data and figures):
- **Official Website:** https://sites.google.com/view/molab-pakistan/home
- **GitHub Repository:** https://github.com/molabpk/molab-bm001-fisher-kpp

**Media & Academic Contact:**  
Mathematical Oncology Lab Pakistan — `molabpakistan@gmail.com`  
Lead Author: Dr. Seemab Mehmood — `seemabmehmood26@gmail.com` | https://orcid.org/0000-0001-6769-9483

---

## 5. LinkedIn Launch Posts

### Version A — Broad / Non-Medico Audience (Attach `publish/assets/linkedin-card.png`)

**Proud to share a milestone: Mathematical Oncology Lab Pakistan (MoLab Pakistan) has just published our inaugural open-science benchmark — MoLab-BM-001.**

How does an invasive brain tumor spread into healthy tissue? At its core, it’s a tug-of-war between two forces: how fast cells **multiply** and how fast they **migrate** outward.

Led by Dr. Seemab Mehmood, we turned that classic cancer-physics equation (the Fisher–KPP wave model) into an open, audit-grade benchmark—built using a strict three-role AI research workflow where no agent grades its own homework:
- **The Architect** mapped out the equations and edge cases (zero code written).
- **The Modeler** built a fast, clean simulation engine in 275 lines of Python (no access to tests).
- **The Independent Auditor** stress-tested the code across **67 automated scientific checks**—verifying exact math laws, mass conservation, and built-in stability safeguards.

All **67 tests passed on the first audit** with billionth-level accuracy—and a full 1-year simulation runs in ~0.11 seconds.

**Three fascinating takeaways (in plain English):**
1. **Early tumors can look deceptively slow.** Spread ramps up gradually before settling into its steady invasion speed.
2. **Invisible edges matter.** Even a faint, microscopic trail of cells beyond what a scan can see can accelerate spread by **25%+**.
3. **Why single-angle drugs hit diminishing returns.** Because spread speed follows a square-root law, cutting cell division by **75%** only cuts radial expansion speed in **half**—explaining mathematically why pairing anti-growth and anti-invasion strategies matters.

Explore the benchmark, interactive wave simulator, and open-source code:
🌐 Website: https://sites.google.com/view/molab-pakistan/home
💻 GitHub: https://github.com/molabpk/molab-bm001-fisher-kpp
📧 Contact: molabpakistan@gmail.com

#MoLabPakistan #MathematicalOncology #OpenScience #ComputationalBiology #ScientificComputing #AIForScience #PakistanResearch #CancerResearch

---

### Version B — Technical / Computational Science Audience (Attach `publish/assets/fisher_kpp_benchmark.png`)

**MoLab-BM-001 is live — the inaugural verified PDE benchmark from Mathematical Oncology Lab Pakistan (MoLab Pakistan).**

We benchmarked a vectorized 1D Fisher–KPP glioblastoma reaction–diffusion solver under homogeneous Neumann BCs ($\partial_t u = D\partial_{xx}u + \rho u(1-u/K)$) using a strict `@architect` → `@modeler` → `@verifier` adversarial separation protocol.

**Verified highlights (`67/67 pytest` passed, Python 3.12, pinned seed `42`):**
- **Exact nonlinear traveling wave (Ablowitz–Zeppetella):** $E_{L_2}^{\text{rel}} = 2.79 \times 10^{-9}$, speed err $= 1.95 \times 10^{-7}$
- **Degenerate limits:** $D=0$ logistic $L_2 = 1.87 \times 10^{-10}$; $\rho=0$ cosine Neumann $L_2 = 2.47 \times 10^{-9}$
- **Exact Neumann mass conservation ($\rho=0$):** $\le 3.55 \times 10^{-16}$ (4th-order RK4), $\le 4.26 \times 10^{-14}$ (2nd-order FV SSP-RK3)
- **Strict maximum principle ($0 \le u \le K$):** Verified on discontinuous Heaviside steps under SSP-RK3 ($\mathrm{CFL}=1.0$) with **zero silent `np.clip`**
- **Traveling-wave asymptotics:** Monotonic convergence to $c^* = 2\sqrt{D\rho}$, 0.20% match to Bramson / Ebert–van Saarloos finite-time velocity, and $1.11 \times 10^{-16}$ scaling spread across 4 parameter regimes including clinical GBM ($13.85\ \text{mm/yr}$)
- **Mandatory pre-stepping CFL assertion** + empirical spatial (`3.999` / `2.000`) & temporal (`3.997` / `2.994`) orders

Lead Author: Dr. Seemab Mehmood (ORCID: https://orcid.org/0000-0001-6769-9483)
🌐 https://sites.google.com/view/molab-pakistan/home
💻 https://github.com/molabpk/molab-bm001-fisher-kpp

#MathematicalOncology #PDE #NumericalAnalysis #ScientificPython #OpenScience #MoLabPakistan #ReproducibleResearch

---

## 6. Instagram Captions (Feed Post + Story)

### Instagram Feed Caption (Upload `publish/assets/instagram-post.png`, 1080×1350)

> How fast does a brain tumor spread—and how can mathematics prove our simulations are trustworthy? 🧬📊
>
> Introducing **MoLab-BM-001**, the inaugural open-science benchmark published by **Mathematical Oncology Lab Pakistan (MoLab Pakistan)**, led by Dr. Seemab Mehmood!
>
> We simulated 1 year of glioblastoma tumor invasion using the classic Fisher–KPP wave equation—and put our code through **67 independent automated scientific tests** with zero self-grading.
>
> ✅ **67 / 67** verification checks passed
> ✅ **2.79 × 10⁻⁹** billionth-level math accuracy
> ✅ **~0.11 seconds** per 1-year simulation
>
> **3 takeaways anyone can understand:**
> 1️⃣ Early tumors ramp up slowly before reaching steady invasion speed.
> 2️⃣ Invisible microscopic cell trails beyond a scan can speed up spread by **25%+**.
> 3️⃣ Cutting growth rate by **75%** only halves spread speed (the square-root law of invasion).
>
> 🔗 Link in bio / Website: `sites.google.com/view/molab-pakistan/home`
> 💻 Open-source code on GitHub: `@molabpk`
> 📧 Inquiries & collaborations: `molabpakistan@gmail.com`
>
> #MoLabPakistan #MathematicalOncology #CancerResearch #OpenScience #STEMPakistan #ComputationalBiology #GlioblastomaResearch #DataScience #AppliedMath #AIForScience #ScientificComputing #WomenInSTEM #PakistanScience

### Instagram Story Caption / Link Sticker (Upload `publish/assets/instagram-story.png`, 1080×1920)
- **Link Sticker URL:** `https://sites.google.com/view/molab-pakistan/home`
- **Link Sticker Label:** `Explore MoLab-BM-001 Live`
- **Optional Mention / Poll Sticker:** `"Did you know invisible tumor fringes can accelerate spread by 25%+?"` (Yes / Mind blown!)

---

## 7. X / Twitter Launch Thread (5 Posts)

**1/5**  
Introducing **MoLab-BM-001** — the inaugural open-science benchmark published by **Mathematical Oncology Lab Pakistan (MoLab Pakistan)**, led by Dr. Seemab Mehmood.  
An audit-grade 1D Fisher–KPP tumor growth PDE solver, 67 independent scientific tests & an interactive wave simulator — MIT & CC-BY-4.0. 🧵👇  
🌐 https://sites.google.com/view/molab-pakistan/home  
💻 https://github.com/molabpk/molab-bm001-fisher-kpp *(attach `og-card.png`)*

**2/5**  
Zero self-grading: strict separation across 3 roles:  
• `@architect` wrote the math spec & edge cases (no code)  
• `@modeler` built a clean 275-line NumPy solver (no test access)  
• `@verifier` audited independently without seeing builder summaries  
Result: **67/67 pytest checks passed on Audit #1.**

**3/5**  
The verified numbers:  
• Ablowitz–Zeppetella exact wave $L_2$ error: `2.79e-9` (target `< 1e-6`)  
• Neumann zero-flux mass drift: `3.55e-16`  
• Strict `0 <= u <= K` on sharp steps with SSP-RK3 (zero `np.clip`)  
• Pre-stepping CFL assertion rejects unstable `dt` before step 0  
• 1-year clinical GBM run: `~0.11s` *(attach `fisher_kpp_benchmark.png`)*

**4/5**  
Three striking biology takeaways directly from the simulation:  
1️⃣ Early tumors ramp up slowly (Bramson lag) before hitting steady speed  
2️⃣ Faint microscopic margins accelerate spread by 25%+  
3️⃣ Square-root law ($c^*=2\sqrt{D\rho}$): cutting proliferation by 75% only halves expansion speed

**5/5**  
Reproduce all 67 checks locally, verify SHA-256 checksums, or explore clinical glioblastoma waves live:  
🌐 https://sites.google.com/view/molab-pakistan/home  
💻 https://github.com/molabpk/molab-bm001-fisher-kpp  
📧 molabpakistan@gmail.com  
#MoLabPakistan #MathematicalOncology #OpenScience

---

## 8. WhatsApp / Research Group Launch Message

> **MoLab Pakistan — Inaugural Open-Science Benchmark Live (MoLab-BM-001)!**
>
> Mathematical Oncology Lab Pakistan (**MoLab Pakistan**), led by Dr. Seemab Mehmood, has published its first official open-science benchmark: a verified 1D Fisher–KPP reaction–diffusion glioblastoma growth model with zero-flux Neumann boundaries.
>
> • **67 / 67** independent scientific verification checks passed (`pytest`)
> • **2.79 × 10⁻⁹** analytical wave $L_2$ accuracy & machine-precision mass conservation (`3.55 × 10⁻¹⁶`)
> • Includes an **interactive wave explorer**, open Python code (MIT), methods, run logs & citation metadata.
>
> 🌐 Website: https://sites.google.com/view/molab-pakistan/home
> 💻 GitHub: https://github.com/molabpk/molab-bm001-fisher-kpp
> 📧 Contact: molabpakistan@gmail.com
