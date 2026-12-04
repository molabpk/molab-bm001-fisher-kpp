# MoLab Mathematical Oncology Benchmark Rules

## Environment & Stack
- Primary Language: Python 3.11+ (`numpy`, `scipy`, `matplotlib`, `pytest`).
- Secondary Language (Statistical Validation): R (`deSolve`, `testthat`).
- Directory Structure:
  - `/src`: Core PDE solvers and biological parameter modules (keep files under 300 lines).
  - `/tests`: Automated unit tests and analytical boundary checks.
  - `/baseline`: Golden ground-truth outputs and analytical reference solutions.
  - `/results`: Publication-ready figures (300 DPI PNG/SVG) and `METHODS.md`.

## Numerical & Scientific Integrity Standards
1. **No Unverified Outputs:** Never mark a simulation task complete until `pytest` passes 100% of analytical invariant checks.
2. **Stability Enforcement:** Every explicit finite-difference PDE solver must automatically compute and assert the Courant–Friedrichs–Lewy (CFL) stability condition before time-stepping.
3. **Floating-Point Tolerance:** Numerical solutions compared against closed-form analytical benchmarks must achieve an $L_2$ relative error `< 1e-6` unless explicitly justified by grid resolution.
4. **Reproducibility:** Pin all random seeds (`np.random.seed(42)`) and log exact solver tolerances, step sizes (`dx`, `dt`), and wall-clock runtimes in `/results/run_log.json`.