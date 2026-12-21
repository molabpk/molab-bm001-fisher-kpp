"""Clinical Therapy Operators: Surgical Resection, LQ Radiotherapy, and TMZ PK/PD.

Implements standard-of-care glioblastoma (Stupp et al., 2005, NEJM) treatment physics:
1. Gross/Subtotal Surgical Resection at t = t_surg:
       c(x, t_surg^+) = 0   for x in Omega_cavity,
   coupled with homogeneous Neumann boundary update n . (D grad c) = 0 on dOmega_cavity.
2. External-Beam Fractionated Radiotherapy (60 Gy in 30 weekday fractions of 2.0 Gy):
       S(d) = exp(-alpha * d - beta * d^2),   beta = alpha / (alpha_beta),
       c(x, t_k^+) = S(d(x)) * c(x, t_k^-).
   Units: d [Gy], alpha [Gy^-1], alpha_beta [Gy], beta [Gy^-2].
3. Coupled 1-Compartment Temozolomide (TMZ) Pharmacokinetics & Cytotoxicity:
       dC/dt = -k_e * C(t),     k_e = ln(2) / t_{1/2},   t_{1/2} = 1.8 hours = 0.075 day,
       dc/dt = -gamma_tmz * C(t) * c(x, t),
   integrated analytically over [t, t + dt] via exact exposure AUC = int_t^{t+dt} C(s) ds
   for concurrent daily dosing (75 mg/m^2) and 28-day adjuvant cycles (150-200 mg/m^2, days 1-5).
"""
from __future__ import annotations

import math
from typing import Any
import numpy as np

from bm002_3d_therapy.geometry import BrainGeometry

TMZ_HALF_LIFE_HOURS: float = 1.8
TMZ_REFERENCE_DOSE_MG_M2: float = 75.0


def _validate_density_field(c: np.ndarray) -> np.ndarray:
    """Validate finite non-negative 3D tumor cell density array [cells/mm^3]."""
    arr = np.asarray(c, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(f"Tumor density c must be a 3D array, got shape {arr.shape}.")
    if not np.all(np.isfinite(arr)) or np.any(arr < 0.0):
        raise ValueError("Tumor density c must be finite and non-negative everywhere.")
    return arr


def apply_resection(
    c: np.ndarray,
    cavity_mask: np.ndarray,
    geometry: BrainGeometry | None = None,
) -> np.ndarray:
    """Zero out tumor cell density inside `cavity_mask` and enforce zero-flux cavity BCs.

    Args:
        c: 3D tumor cell density array [cells/mm^3], shape (nx, ny, nz).
        cavity_mask: 3D binary mask of surgical resection cavity, shape (nx, ny, nz).
        geometry: Optional `BrainGeometry` updated in-place so `cavity_mask` becomes an
            impermeable zero-flux Neumann boundary (D_cavity = 0, harmonic face D_f = 0).

    Returns:
        Post-resection 3D tumor cell density copy `c_post` [cells/mm^3].
    """
    c_arr = _validate_density_field(c)
    cav = np.asarray(cavity_mask, dtype=bool)
    if cav.shape != c_arr.shape:
        raise ValueError(f"cavity_mask shape {cav.shape} does not match c shape {c_arr.shape}.")

    c_post = c_arr.copy()
    c_post[cav] = 0.0

    if geometry is not None:
        geometry.update_cavity(cav)

    return c_post


def apply_rt_fraction(
    c: np.ndarray,
    dose_gy: float | np.ndarray = 2.0,
    alpha: float = 0.03,
    alpha_beta: float = 10.0,
) -> np.ndarray:
    """Apply Linear-Quadratic (LQ) radiation survival S = exp(-alpha*d - beta*d^2).

    Args:
        c: 3D tumor cell density array [cells/mm^3].
        dose_gy: Delivered fraction dose d [Gy] (scalar or 3D spatial dose array).
        alpha: Linear radiosensitivity parameter [Gy^-1] (default 0.03 Gy^-1).
        alpha_beta: Tissue alpha/beta ratio [Gy] (default 10.0 Gy for GBM).

    Returns:
        Post-irradiation 3D tumor cell density `S * c` [cells/mm^3].
    """
    c_arr = _validate_density_field(c)
    if isinstance(alpha, bool) or not math.isfinite(float(alpha)) or float(alpha) < 0.0:
        raise ValueError(f"alpha must be finite and >= 0, got {alpha!r}.")
    if isinstance(alpha_beta, bool) or not math.isfinite(float(alpha_beta)) or float(alpha_beta) <= 0.0:
        raise ValueError(f"alpha_beta must be finite and > 0, got {alpha_beta!r}.")

    alpha_f = float(alpha)
    beta_f = alpha_f / float(alpha_beta)

    if isinstance(dose_gy, np.ndarray):
        d_arr = np.asarray(dose_gy, dtype=np.float64)
        if d_arr.shape != c_arr.shape or not np.all(np.isfinite(d_arr)) or np.any(d_arr < 0.0):
            raise ValueError("Spatial dose_gy array must match c shape, be finite, and be >= 0.")
        survival = np.exp(-alpha_f * d_arr - beta_f * np.square(d_arr))
        return c_arr * survival

    if isinstance(dose_gy, bool) or not math.isfinite(float(dose_gy)) or float(dose_gy) < 0.0:
        raise ValueError(f"dose_gy must be finite and >= 0, got {dose_gy!r}.")
    d_val = float(dose_gy)
    survival_scalar = math.exp(-alpha_f * d_val - beta_f * d_val * d_val)
    return c_arr * survival_scalar


def step_tmz_pharmacokinetics(
    c: np.ndarray,
    tmz_conc: float,
    dt: float,
    dose_mg_m2: float = 0.0,
    gamma_tmz: float = 0.25,
    *,
    half_life_hours: float = TMZ_HALF_LIFE_HOURS,
    ref_dose_mg_m2: float = TMZ_REFERENCE_DOSE_MG_M2,
) -> tuple[np.ndarray, float]:
    """Advance coupled 1-compartment TMZ pharmacokinetics and log-cell-kill over `dt` [day].

    Exact analytical ODE integration on [t, t + dt] ensures unconditional positivity and
    exact time-step invariance even when `dt` (e.g. 0.5 day) exceeds `t_{1/2}` (1.8 hours):
        C(t^+)     = tmz_conc + dose_mg_m2 / ref_dose_mg_m2,
        k_e        = (24 * ln 2) / half_life_hours   [1/day],
        C(t + dt)  = C(t^+) * exp(-k_e * dt),
        AUC        = C(t^+) * (1 - exp(-k_e * dt)) / k_e   [day],
        c(t + dt)  = c(t) * exp(-gamma_tmz * AUC).

    Args:
        c: 3D tumor cell density array [cells/mm^3].
        tmz_conc: Normalized systemic TMZ concentration C(t) [dimensionless 75-mg/m^2 equiv].
        dt: Time step duration [day] (> 0).
        dose_mg_m2: Oral bolus TMZ dose administered at step start [mg/m^2] (0 if no dose).
        gamma_tmz: Cytotoxic TMZ kill rate per unit exposure [1/day].
        half_life_hours: Plasma/CSF elimination half-life [hours] (default 1.8 h).
        ref_dose_mg_m2: Reference concurrent dose normalizing unit peak C [mg/m^2] (75.0).

    Returns:
        Tuple `(c_next, tmz_conc_next)` after advancing by `dt` days.
    """
    c_arr = _validate_density_field(c)
    for name, val, strict in (
        ("tmz_conc", tmz_conc, False),
        ("dt", dt, True),
        ("dose_mg_m2", dose_mg_m2, False),
        ("gamma_tmz", gamma_tmz, False),
        ("half_life_hours", half_life_hours, True),
        ("ref_dose_mg_m2", ref_dose_mg_m2, True),
    ):
        if isinstance(val, bool) or not isinstance(val, (int, float, np.number)) or not math.isfinite(float(val)):
            raise ValueError(f"{name} must be finite, got {val!r}.")
        fval = float(val)
        if fval <= 0.0 if strict else fval < 0.0:
            raise ValueError(f"{name} must be {'>' if strict else '>='} 0, got {val!r}.")

    dt_f = float(dt)
    c0_plus = float(tmz_conc) + float(dose_mg_m2) / float(ref_dose_mg_m2)
    if c0_plus == 0.0:
        return c_arr.copy(), 0.0

    half_life_days = float(half_life_hours) / 24.0
    k_elim = math.log(2.0) / half_life_days
    decay = math.exp(-k_elim * dt_f)
    tmz_next = c0_plus * decay

    gamma_f = float(gamma_tmz)
    if gamma_f == 0.0:
        return c_arr.copy(), tmz_next

    # Numerically accurate -expm1(-k_e * dt) / k_e for arbitrary small or large dt
    auc = c0_plus * (-math.expm1(-k_elim * dt_f)) / k_elim
    kill_factor = math.exp(-gamma_f * auc)
    return c_arr * kill_factor, tmz_next


def generate_stupp_schedule(
    t_surg: float | None = 30.0,
    cavity_mask: np.ndarray | None = None,
    *,
    rt_start_delay_days: float = 14.0,
    n_rt_weeks: int = 6,
    concurrent_tmz_dose_mg_m2: float = 75.0,
    n_adjuvant_cycles: int = 3,
    adjuvant_rest_days: float = 28.0,
    adjuvant_cycle1_dose_mg_m2: float = 150.0,
    adjuvant_subsequent_dose_mg_m2: float = 200.0,
    t_max: float | None = None,
) -> dict[str, Any]:
    """Construct a standard Stupp-protocol surgical + chemoradiation event schedule.

    Schedule structure:
        - `t_surg`: Day of surgical resection (e.g. day 30.0).
        - `rt_days`: 30 weekday fractions (5 days/week x 6 weeks, 2.0 Gy/fraction = 60 Gy)
          beginning `rt_start_delay_days` after surgery.
        - `tmz_days`: Dict mapping day -> dose [mg/m^2], combining daily concurrent TMZ
          (75 mg/m^2 x 42 days during RT) and 28-day adjuvant cycles (days 1-5 of each
          cycle at 150 mg/m^2 in cycle 1 and 200 mg/m^2 in cycles >= 2).
    """
    base_day = (0.0 if t_surg is None else float(t_surg)) + float(rt_start_delay_days)
    rt_days: list[float] = []
    tmz_days: dict[float, float] = {}

    total_concurrent_days = int(n_rt_weeks) * 7
    for offset in range(total_concurrent_days):
        day = base_day + float(offset)
        if t_max is not None and day > t_max + 1e-9:
            break
        if (offset % 7) < 5:  # Monday-Friday RT fractions (5 per 7-day week)
            rt_days.append(day)
        tmz_days[day] = float(concurrent_tmz_dose_mg_m2)

    adj_start = base_day + float(total_concurrent_days) + float(adjuvant_rest_days)
    for cycle in range(int(n_adjuvant_cycles)):
        dose = float(adjuvant_cycle1_dose_mg_m2 if cycle == 0 else adjuvant_subsequent_dose_mg_m2)
        cycle_day0 = adj_start + float(cycle * 28)
        for d_idx in range(5):
            day = cycle_day0 + float(d_idx)
            if t_max is None or day <= t_max + 1e-9:
                tmz_days[day] = dose

    schedule: dict[str, Any] = {
        "t_surg": t_surg,
        "rt_days": rt_days,
        "tmz_days": tmz_days,
    }
    if cavity_mask is not None:
        schedule["cavity_mask"] = np.asarray(cavity_mask, dtype=bool)
    return schedule
