"""Adversarial analytical verification suite for the 1D Fisher-KPP solver.

Independently implements all closed-form analytical benchmarks (logistic ODE,
Neumann cosine eigenmode diffusion, Ablowitz-Zeppetella traveling wave,
minimal traveling-wave speed c* = 2*sqrt(D*rho), Bramson / Ebert-van Saarloos
finite-time velocity correction, and KPP exponential-tail dispersion) and audits
numerical invariants, CFL pre-stepping enforcement, convergence orders,
static compliance, and RFC 8259 reproducibility logging.
"""
from __future__ import annotations

import ast
from datetime import datetime
import inspect
import json
import math
from pathlib import Path

import numpy as np
import pytest

from src import fisher_kpp as fk
from src.fisher_kpp import (
    CFLReport,
    DEFAULT_SEED,
    FisherKPPParams,
    RK4_Z_CRIT,
    SSPRK3_Z_CRIT,
    SimulationResult,
    compute_cfl,
    compute_mass,
    estimate_front_position,
    estimate_wave_speed,
    log_run,
    make_grid,
    nondimensionalize_params,
    solve_fisher_kpp,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_FILE = PROJECT_ROOT / "src" / "fisher_kpp.py"
BASELINE_JSON = PROJECT_ROOT / "baseline" / "fisher_kpp_analytical_benchmarks.json"


# ---------------------------------------------------------------------------
# Independent analytical reference helpers (zero reliance on solver internals)
# ---------------------------------------------------------------------------

def rel_l2_error(u_num: np.ndarray, u_ref: np.ndarray) -> float:
    """Compute relative discrete L2 norm error ||u_num - u_ref||_2 / ||u_ref||_2."""
    denom = float(np.linalg.norm(u_ref))
    if denom == 0.0:
        return float(np.linalg.norm(u_num - u_ref))
    return float(np.linalg.norm(u_num - u_ref) / denom)


def exact_logistic_ode(u0: np.ndarray, rho: float, K: float, t: float) -> np.ndarray:
    """Closed-form solution of du/dt = rho*u*(1 - u/K) with exact preservation of u0 == 0."""
    u0_arr = np.asarray(u0, dtype=np.float64)
    pos = u0_arr > 0.0
    out = np.zeros_like(u0_arr)
    safe_u0 = np.where(pos, u0_arr, 1.0)
    out[pos] = K / (1.0 + ((K - safe_u0[pos]) / safe_u0[pos]) * math.exp(-rho * t))
    return out


def exact_neumann_cosine_diffusion(
    x: np.ndarray, t: float, D: float, L: float, mode_amplitudes: dict[int, float]
) -> np.ndarray:
    """Closed-form Neumann heat solution sum_m a_m * exp(-D*(m*pi/L)^2*t) * cos(m*pi*x/L)."""
    x_arr = np.asarray(x, dtype=np.float64)
    out = np.zeros_like(x_arr)
    for m, amp in mode_amplitudes.items():
        k_m = m * math.pi / L
        out = out + amp * math.exp(-D * k_m * k_m * t) * np.cos(k_m * x_arr)
    return out


def exact_ablowitz_zeppetella(
    x: np.ndarray, t: float, D: float, rho: float, K: float, x0: float
) -> tuple[np.ndarray, float]:
    """Closed-form Ablowitz-Zeppetella (1979) exact traveling wave and speed c_AZ."""
    c_az = (5.0 / math.sqrt(6.0)) * math.sqrt(D * rho)
    arg = (1.0 / math.sqrt(6.0)) * math.sqrt(rho / D) * (
        np.asarray(x, dtype=np.float64) - x0 - c_az * t
    )
    # Numerically overflow-safe evaluation of K / (1 + (sqrt(2) - 1) * exp(arg))^2
    u = np.empty_like(arg)
    a = math.sqrt(2.0) - 1.0
    large = arg > 350.0
    u[large] = 0.0
    u[~large] = K / np.square(1.0 + a * np.exp(arg[~large]))
    return u, c_az


def exact_evs_windowed_speed(D: float, rho: float, T1: float, T2: float) -> float:
    """Windowed Bramson (1983) + Ebert-van Saarloos (2000) finite-time front speed."""
    c_star = 2.0 * math.sqrt(D * rho)
    lam_star = math.sqrt(rho / D)
    term_bramson = (3.0 / (2.0 * lam_star)) * math.log(T2 / T1) / (T2 - T1)
    term_evs = (
        (3.0 * math.sqrt(math.pi) / lam_star)
        * ((rho * T2) ** (-0.5) - (rho * T1) ** (-0.5))
        / (T2 - T1)
    )
    return c_star - term_bramson - term_evs


def track_half_max_front(res: SimulationResult, fraction: float = 0.5) -> np.ndarray:
    """Track front position x_f(t) at u = fraction * K across all snapshots."""
    level = fraction * res.params.K
    return np.array(
        [estimate_front_position(res.x, res.u[k], level) for k in range(res.t.size)],
        dtype=np.float64,
    )


def _reject_json_nonfinite(token: str) -> None:
    raise ValueError(f"Non-RFC-8259 JSON token encountered: {token!r}")


# ===========================================================================
# 1. Compliance & Static Interface Audit
# ===========================================================================

def test_compliance_line_count_under_300() -> None:
    """GEMINI.md rule: /src/fisher_kpp.py must be strictly under 300 lines."""
    lines = SRC_FILE.read_text(encoding="utf-8").splitlines()
    print(f"\n[Compliance] src/fisher_kpp.py line count = {len(lines)} (< 300)")
    assert len(lines) < 300, f"src/fisher_kpp.py has {len(lines)} lines (must be < 300)."


def test_compliance_no_silent_clip_in_solver() -> None:
    """Verify no np.clip or .clip() call exists anywhere in src/fisher_kpp.py."""
    source = SRC_FILE.read_text(encoding="utf-8")
    tree = ast.parse(source)
    clip_nodes = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr == "clip":
            clip_nodes.append((node.lineno, ast.dump(node)))
        elif isinstance(node, ast.Name) and node.id == "clip":
            clip_nodes.append((node.lineno, ast.dump(node)))
    assert not clip_nodes, f"Forbidden clip usage detected in solver: {clip_nodes}"
    assert "np.clip" not in source


def test_compliance_docstrings_equations_and_units() -> None:
    """AGENTS.md rule: docstrings must cite exact equations and biophysical units."""
    mod_doc = inspect.getdoc(fk)
    assert mod_doc is not None and len(mod_doc) > 100
    required_tokens = [
        "du/dt",
        "d^2u/dx^2",
        "rho",
        "du/dx(0, t) = du/dx(L, t) = 0",
        "cells/mm^3",
        "mm^2/day",
        "1/day",
        "mm",
        "day",
    ]
    for token in required_tokens:
        assert token in mod_doc, f"Module docstring missing required equation/unit token: {token!r}"

    for symbol_name in fk.__all__:
        obj = getattr(fk, symbol_name)
        if inspect.isclass(obj) or inspect.isfunction(obj):
            doc = inspect.getdoc(obj)
            assert doc and len(doc.strip()) >= 15, f"Missing/brief docstring on public symbol {symbol_name}"


def test_nondimensionalize_params_exact_and_degenerate_rejection() -> None:
    """Verify exact scaling formulas and ValueError on degenerate D<=0, rho<=0, K<=0."""
    # Clinical GBM benchmark
    D, rho, K, L, T = 0.03, 0.012, 1e6, 150.0, 100.0
    nd = nondimensionalize_params(D, rho, K, L, T)
    expected = {
        "L_scale": math.sqrt(D / rho),
        "T_scale": 1.0 / rho,
        "U_scale": K,
        "L_tilde": L / math.sqrt(D / rho),
        "T_tilde": rho * T,
        "c_star": 2.0 * math.sqrt(D * rho),
        "c_az": (5.0 / math.sqrt(6.0)) * math.sqrt(D * rho),
        "lambda_star": math.sqrt(rho / D),
    }
    assert set(nd.keys()) == set(expected.keys())
    for key, ref_val in expected.items():
        assert math.isclose(nd[key], ref_val, rel_tol=1e-14, abs_tol=0.0), (
            f"nondimensionalize_params[{key!r}]={nd[key]} != {ref_val}"
        )

    # T = 0 is valid
    assert nondimensionalize_params(1.0, 1.0, 1.0, 10.0, 0.0)["T_tilde"] == 0.0

    # Degenerate limits must raise ValueError
    invalid_cases = [
        (0.0, 1.0, 1.0, 10.0, 1.0),
        (-0.1, 1.0, 1.0, 10.0, 1.0),
        (1.0, 0.0, 1.0, 10.0, 1.0),
        (1.0, -0.1, 1.0, 10.0, 1.0),
        (1.0, 1.0, 0.0, 10.0, 1.0),
        (1.0, 1.0, -5.0, 10.0, 1.0),
        (1.0, 1.0, 1.0, 0.0, 1.0),
        (1.0, 1.0, 1.0, 10.0, -0.5),
        (float("nan"), 1.0, 1.0, 10.0, 1.0),
        (float("inf"), 1.0, 1.0, 10.0, 1.0),
    ]
    for args in invalid_cases:
        with pytest.raises(ValueError):
            nondimensionalize_params(*args)


def test_baseline_analytical_json_integrity() -> None:
    """Verify baseline analytical reference JSON is valid RFC 8259 and matches closed forms."""
    raw = BASELINE_JSON.read_text(encoding="utf-8")
    data = json.loads(raw, parse_constant=_reject_json_nonfinite)
    gbm = data["parameter_regimes"]["gbm_clinical"]
    assert math.isclose(gbm["c_star"], 2.0 * math.sqrt(0.03 * 0.012), rel_tol=1e-13)
    assert math.isclose(gbm["c_az"], (5.0 / math.sqrt(6.0)) * math.sqrt(0.03 * 0.012), rel_tol=1e-13)
    evs_ref = data["benchmarks"]["benchmark_E_minimal_wave_speed_and_bramson_evs"]["reference_values"]
    assert math.isclose(
        evs_ref["c_evs_dimless_window_50_70"],
        exact_evs_windowed_speed(1.0, 1.0, 50.0, 70.0),
        rel_tol=1e-13,
    )


# ===========================================================================
# 2. Mandatory CFL Stability Enforcement (Pre-Stepping) & Input Validation
# ===========================================================================

def test_compute_cfl_exact_formulas_all_schemes() -> None:
    """Verify exact analytical CFL expressions for all 4 valid schemes + degenerate D=rho=0."""
    assert math.isclose(RK4_Z_CRIT, 2.7852935634052815, rel_tol=0.0, abs_tol=1e-15)
    # Independently confirm RK4 and SSP-RK3 negative-real stability polynomial roots
    r_rk4 = 1.0 - RK4_Z_CRIT + RK4_Z_CRIT**2 / 2.0 - RK4_Z_CRIT**3 / 6.0 + RK4_Z_CRIT**4 / 24.0
    r_rk3 = 1.0 - SSPRK3_Z_CRIT + SSPRK3_Z_CRIT**2 / 2.0 - SSPRK3_Z_CRIT**3 / 6.0
    assert abs(r_rk4 - 1.0) < 1e-13
    assert abs(r_rk3 - (-1.0)) < 1e-13

    D, rho, dx, dt = 0.03, 0.012, 0.25, 0.5
    r_d = D * dt / (dx * dx)
    r_r = rho * dt

    # (4, "rk4"): cfl_max = 0.90, kappa = 16/3, z_crit = RK4_Z_CRIT
    rep_4_rk4 = compute_cfl(D, rho, dx, dt, spatial_order=4, integrator="rk4")
    cfl_exp = ((16.0 / 3.0) * r_d + r_r) / RK4_Z_CRIT
    dt_max_exp = (0.90 * RK4_Z_CRIT) / ((16.0 / 3.0) * D / (dx * dx) + rho)
    assert isinstance(rep_4_rk4, CFLReport)
    assert math.isclose(rep_4_rk4.r_diffusion, r_d, rel_tol=1e-14)
    assert math.isclose(rep_4_rk4.r_reaction, r_r, rel_tol=1e-14)
    assert math.isclose(rep_4_rk4.cfl, cfl_exp, rel_tol=1e-14)
    assert rep_4_rk4.cfl_max == 0.90
    assert math.isclose(rep_4_rk4.dt_max, dt_max_exp, rel_tol=1e-14)
    assert rep_4_rk4.is_stable is (cfl_exp <= 0.90)

    # (2, "ssprk3"): cfl = 2*r_D + r_rho, cfl_max = 1.0
    rep_2_ssp = compute_cfl(D, rho, dx, dt, spatial_order=2, integrator="ssprk3")
    cfl_ssp_exp = 2.0 * r_d + r_r
    dt_max_ssp_exp = 1.0 / (2.0 * D / (dx * dx) + rho)
    assert math.isclose(rep_2_ssp.cfl, cfl_ssp_exp, rel_tol=1e-14)
    assert rep_2_ssp.cfl_max == 1.0
    assert math.isclose(rep_2_ssp.dt_max, dt_max_ssp_exp, rel_tol=1e-14)
    assert rep_2_ssp.is_stable is (cfl_ssp_exp <= 1.0)

    # (2, "rk4"): cfl_max = 0.90, kappa = 4.0, z_crit = RK4_Z_CRIT
    rep_2_rk4 = compute_cfl(D, rho, dx, dt, spatial_order=2, integrator="rk4")
    assert math.isclose(rep_2_rk4.cfl, (4.0 * r_d + r_r) / RK4_Z_CRIT, rel_tol=1e-14)
    assert rep_2_rk4.cfl_max == 0.90

    # (4, "ssprk3"): cfl_max = 0.90, kappa = 16/3, z_crit = SSPRK3_Z_CRIT
    rep_4_ssp = compute_cfl(D, rho, dx, dt, spatial_order=4, integrator="ssprk3")
    assert math.isclose(rep_4_ssp.cfl, ((16.0 / 3.0) * r_d + r_r) / SSPRK3_Z_CRIT, rel_tol=1e-14)
    assert rep_4_ssp.cfl_max == 0.90

    # Degenerate D = 0, rho = 0 across all 4 valid schemes
    for order in (2, 4):
        for integ in ("rk4", "ssprk3"):
            rep_deg = compute_cfl(0.0, 0.0, dx, dt, spatial_order=order, integrator=integ)
            assert rep_deg.r_diffusion == 0.0
            assert rep_deg.r_reaction == 0.0
            assert rep_deg.cfl == 0.0
            assert math.isinf(rep_deg.dt_max) and rep_deg.dt_max > 0.0
            assert rep_deg.is_stable is True


@pytest.mark.parametrize("scheme", [(4, "rk4"), (2, "ssprk3"), (2, "rk4"), (4, "ssprk3")])
def test_cfl_enforcement_pre_stepping_including_short_and_zero_T(scheme: tuple[int, str]) -> None:
    """Unstable dt MUST raise ValueError BEFORE stepping — even if T < dt or T == 0."""
    order, integ = scheme
    D, rho, L, nx = 1.0, 0.5, 10.0, 50
    dx = L / nx
    dt_max = compute_cfl(D, rho, dx, 1.0, order, integ).dt_max
    dt_unstable = 1.05 * dt_max
    u0 = np.full(nx, 0.5, dtype=np.float64)

    # Normal horizon T > dt_unstable
    with pytest.raises(ValueError, match="CFL"):
        solve_fisher_kpp(
            FisherKPPParams(D=D, rho=rho, L=L, T=1.0, nx=nx, dt=dt_unstable, spatial_order=order, integrator=integ),
            u0,
        )

    # Adversarial short-T test: T = 1e-4 << dt_unstable (must NOT silently shrink dt to T)
    assert 1e-4 < dt_unstable
    with pytest.raises(ValueError, match="CFL"):
        solve_fisher_kpp(
            FisherKPPParams(D=D, rho=rho, L=L, T=1e-4, nx=nx, dt=dt_unstable, spatial_order=order, integrator=integ),
            u0,
        )

    # Adversarial T == 0.0 test: must STILL reject unstable dt before skipping loop
    with pytest.raises(ValueError, match="CFL"):
        solve_fisher_kpp(
            FisherKPPParams(D=D, rho=rho, L=L, T=0.0, nx=nx, dt=dt_unstable, spatial_order=order, integrator=integ),
            u0,
        )


@pytest.mark.parametrize("scheme", [(4, "rk4"), (2, "ssprk3")])
def test_cfl_enforcement_pure_diffusion_and_pure_reaction(scheme: tuple[int, str]) -> None:
    """Verify CFL assertion triggers for both pure-diffusion (rho=0) and pure-reaction (D=0)."""
    order, integ = scheme
    L, nx = 10.0, 50
    dx = L / nx
    u0 = np.full(nx, 0.5, dtype=np.float64)

    # Pure diffusion (D > 0, rho = 0)
    dt_max_diff = compute_cfl(1.0, 0.0, dx, 1.0, order, integ).dt_max
    with pytest.raises(ValueError, match="CFL"):
        solve_fisher_kpp(
            FisherKPPParams(D=1.0, rho=0.0, L=L, T=0.1, nx=nx, dt=1.05 * dt_max_diff, spatial_order=order, integrator=integ),
            u0,
        )

    # Pure reaction (D = 0, rho > 0)
    dt_max_react = compute_cfl(0.0, 2.0, dx, 1.0, order, integ).dt_max
    with pytest.raises(ValueError, match="CFL"):
        solve_fisher_kpp(
            FisherKPPParams(D=0.0, rho=2.0, L=L, T=0.1, nx=nx, dt=1.05 * dt_max_react, spatial_order=order, integrator=integ),
            u0,
        )


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"D": -1e-6},
        {"rho": -1e-6},
        {"K": 0.0},
        {"K": -10.0},
        {"L": 0.0},
        {"L": -5.0},
        {"T": -0.1},
        {"nx": 3},
        {"nx": 0},
        {"dt": 0.0},
        {"dt": -0.01},
        {"dt": float("nan")},
        {"dt": float("inf")},
        {"spatial_order": 3},
        {"integrator": "euler"},
        {"cfl_safety": 0.0},
        {"cfl_safety": -0.5},
        {"cfl_safety": 1.01},
        {"n_snapshots": 1},
        {"seed": -1},
        {"seed": 2**32},
        {"D": True},
        {"nx": True},
    ],
)
def test_input_validation_rejects_invalid_params(bad_kwargs: dict) -> None:
    """Reject physically or numerically invalid FisherKPPParams."""
    base = dict(D=1.0, rho=1.0, K=1.0, L=10.0, T=1.0, nx=16)
    base.update(bad_kwargs)
    u0 = np.full(16, 0.5, dtype=np.float64)
    with pytest.raises(ValueError):
        solve_fisher_kpp(FisherKPPParams(**base), u0)


def test_input_validation_rejects_invalid_u0_and_preserves_caller_array() -> None:
    """Reject negative, NaN, Inf, or wrong-shape u0, and never mutate valid caller u0."""
    params = FisherKPPParams(D=0.1, rho=0.2, K=1.0, L=10.0, T=0.5, nx=16)
    bad_u0s = [
        np.full(16, -1e-12),
        np.array([0.5] * 15 + [np.nan]),
        np.array([0.5] * 15 + [np.inf]),
        np.full(15, 0.5),
        np.full((1, 16), 0.5),
    ]
    for bad in bad_u0s:
        with pytest.raises(ValueError):
            solve_fisher_kpp(params, bad)

    u0_valid = np.linspace(0.1, 0.9, 16)
    u0_snapshot = u0_valid.copy()
    _ = solve_fisher_kpp(params, u0_valid)
    assert np.array_equal(u0_valid, u0_snapshot), "solve_fisher_kpp mutated caller's u0 array!"


# ===========================================================================
# 3. Edge Case A — Zero Diffusion (D = 0, Pure Logistic ODE)
# ===========================================================================

def test_edge_case_A_zero_diffusion_logistic_ode() -> None:
    """D = 0 reduces PDE pointwise to exact logistic growth ODE; L2 rel error < 1e-6."""
    K, rho, L, T, nx, dt = 1e6, 0.5, 100.0, 10.0, 64, 0.05
    x, _ = make_grid(L, nx)
    u0 = K * (0.05 + 0.85 * np.sin(math.pi * x / L) ** 2)
    u0[0] = 0.0

    params = FisherKPPParams(D=0.0, rho=rho, K=K, L=L, T=T, nx=nx, dt=dt, spatial_order=4, integrator="rk4")
    res = solve_fisher_kpp(params, u0)

    u_exact_T = exact_logistic_ode(u0, rho, K, T)
    err_T = rel_l2_error(res.u_final, u_exact_T)
    max_snap_err = max(
        rel_l2_error(res.u[k], exact_logistic_ode(u0, rho, K, float(res.t[k])))
        for k in range(res.t.size)
    )
    print(f"\n[Edge Case A: D=0 Logistic ODE] L2_rel(T)={err_T:.3e}, max_snap_L2_rel={max_snap_err:.3e}, u[0]={res.u_final[0]}")

    assert res.cfl.r_diffusion == 0.0
    assert res.cfl.is_stable is True
    assert err_T < 1e-6, f"Logistic ODE L2 relative error {err_T:.3e} >= 1e-6"
    assert max_snap_err < 1e-6
    assert res.u_final[0] == 0.0, f"Zero cell drifted from exact 0.0 to {res.u_final[0]}"
    assert np.all(res.u[:, 0] == 0.0)


# ===========================================================================
# 4. Edge Case B — Zero Proliferation (rho = 0, Neumann Diffusion + Mass)
# ===========================================================================

def test_edge_case_B_zero_proliferation_cosine_eigenmodes() -> None:
    """rho = 0 reduces PDE to Neumann heat equation; L2 rel error < 1e-6 & mass drift < 1e-12."""
    D, K, L, T, nx = 1.0, 1.0, 10.0, 5.0, 128
    modes = {0: 0.5 * K, 1: 0.3 * K, 2: 0.1 * K}
    u0_fn = lambda x: exact_neumann_cosine_diffusion(x, 0.0, D, L, modes)

    params = FisherKPPParams(D=D, rho=0.0, K=K, L=L, T=T, nx=nx, spatial_order=4, integrator="rk4")
    res = solve_fisher_kpp(params, u0_fn)

    u_exact_T = exact_neumann_cosine_diffusion(res.x, T, D, L, modes)
    err_T = rel_l2_error(res.u_final, u_exact_T)
    mass0 = float(res.mass_history[0])
    mass_drift = float(np.max(np.abs(res.mass_history - mass0)) / mass0)
    print(
        f"\n[Edge Case B: rho=0 Cosine Diffusion] L2_rel(T)={err_T:.3e}, "
        f"mass_rel_drift={mass_drift:.3e}, exact_mass={0.5 * K * L:.6g}"
    )

    assert res.cfl.r_reaction == 0.0
    assert err_T < 1e-6, f"Neumann cosine diffusion L2 rel error {err_T:.3e} >= 1e-6"
    assert mass_drift < 1e-12, f"Mass drift {mass_drift:.3e} >= 1e-12"
    assert math.isclose(mass0, 0.5 * K * L, rel_tol=1e-13)


@pytest.mark.parametrize("scheme", [(4, "rk4"), (2, "ssprk3")])
@pytest.mark.parametrize("profile_name", ["cosine", "asymmetric", "random_seed42", "min_grid_nx4"])
def test_edge_case_B_exact_mass_conservation_both_schemes(
    scheme: tuple[int, str], profile_name: str
) -> None:
    """Discrete mass M_h must be conserved to < 1e-12 for any non-negative IC under Neumann BCs."""
    order, integ = scheme
    L = 10.0
    nx = 4 if profile_name == "min_grid_nx4" else 96
    x, _ = make_grid(L, nx)

    if profile_name == "cosine":
        u0 = 0.5 + 0.3 * np.cos(math.pi * x / L) + 0.1 * np.cos(2.0 * math.pi * x / L)
    elif profile_name == "asymmetric":
        u0 = 0.15 + 0.85 * np.exp(-((x - 0.23 * L) / (0.09 * L)) ** 2)
    elif profile_name == "random_seed42":
        np.random.seed(DEFAULT_SEED)
        u0 = np.random.uniform(0.05, 1.0, size=nx)
    else:
        u0 = np.array([0.1, 0.9, 0.3, 0.7], dtype=np.float64)

    params = FisherKPPParams(
        D=1.0, rho=0.0, K=1.0, L=L, T=3.0, nx=nx, spatial_order=order, integrator=integ, n_snapshots=61
    )
    res = solve_fisher_kpp(params, u0)
    m0 = float(res.mass_history[0])
    rel_drift = float(np.max(np.abs(res.mass_history - m0)) / m0)
    print(f"\n[Mass Conservation] scheme={scheme}, profile={profile_name}, rel_drift={rel_drift:.3e}")
    assert rel_drift < 1e-12, f"Mass conservation failed ({scheme}, {profile_name}): drift={rel_drift:.3e}"


def test_edge_case_B_degenerate_static_D0_rho0() -> None:
    """When D = 0 and rho = 0, u(x, T) == u0(x) identically and dt_max is +inf."""
    L, nx = 10.0, 32
    np.random.seed(DEFAULT_SEED)
    u0 = np.random.uniform(0.0, 1.0, size=nx)

    for dt_opt in (None, 0.5):
        params = FisherKPPParams(D=0.0, rho=0.0, K=1.0, L=L, T=5.0, nx=nx, dt=dt_opt)
        res = solve_fisher_kpp(params, u0)
        assert np.array_equal(res.u_final, u0), "Degenerate static case altered u0"
        assert np.array_equal(res.u[0], u0) and np.array_equal(res.u[-1], u0)
        assert math.isinf(res.cfl.dt_max) and res.cfl.dt_max > 0.0
        assert res.cfl.cfl == 0.0
        assert res.cfl.is_stable is True
        assert float(np.max(np.abs(res.mass_history - res.mass_history[0]))) == 0.0


# ===========================================================================
# 5. Edge Case C — Steady States, Global Attractivity & Maximum Principle
# ===========================================================================

@pytest.mark.parametrize("scheme", [(4, "rk4"), (2, "ssprk3")])
def test_edge_case_C_homogeneous_steady_states(scheme: tuple[int, str]) -> None:
    """u0 == 0 remains exact 0.0; u0 == K remains K within 1e-14 relative error."""
    order, integ = scheme
    D, rho, K, L, T, nx = 0.03, 0.012, 1e6, 50.0, 100.0, 64
    params = FisherKPPParams(D=D, rho=rho, K=K, L=L, T=T, nx=nx, spatial_order=order, integrator=integ)

    res_zero = solve_fisher_kpp(params, np.zeros(nx, dtype=np.float64))
    assert float(np.max(np.abs(res_zero.u))) == 0.0

    res_cap = solve_fisher_kpp(params, np.full(nx, K, dtype=np.float64))
    cap_err = float(np.max(np.abs(res_cap.u - K)) / K)
    print(f"\n[Steady States] scheme={scheme}, zero_max={np.max(np.abs(res_zero.u)):.1e}, K_rel_err={cap_err:.3e}")
    assert cap_err < 1e-14, f"Carrying capacity steady state drifted by {cap_err:.3e}"


def test_edge_case_C_global_attractivity_to_K() -> None:
    """Any positive seed on a bounded domain (L=10*ell, T=25/rho) converges uniformly to K."""
    D, rho, K = 0.03, 0.012, 1e6
    ell = math.sqrt(D / rho)
    L, T, nx = 10.0 * ell, 25.0 / rho, 80
    u0_fn = lambda x: 1e-3 * K * np.exp(-0.5 * (x / ell) ** 2)

    res = solve_fisher_kpp(FisherKPPParams(D=D, rho=rho, K=K, L=L, T=T, nx=nx), u0_fn)
    rel_dist = float(np.max(np.abs(res.u_final - K)) / K)
    print(f"\n[Global Attractivity] max|u(T)-K|/K = {rel_dist:.3e}")
    assert rel_dist < 1e-6


@pytest.mark.parametrize("D,rho,K", [(1.0, 1.0, 1.0), (0.03, 0.012, 1e6)])
def test_edge_case_C_strict_maximum_principle_heaviside_ssprk3(D: float, rho: float, K: float) -> None:
    """Discontinuous Heaviside IC under (2, 'ssprk3') at cfl_safety=1.0 satisfies strict 0 <= u <= K."""
    ell = math.sqrt(D / rho)
    L, T, nx = 40.0 * ell, 10.0 / rho, 160
    u0_fn = lambda x: np.where(x <= 0.25 * L, K, 0.0)

    params = FisherKPPParams(
        D=D, rho=rho, K=K, L=L, T=T, nx=nx,
        spatial_order=2, integrator="ssprk3", cfl_safety=1.0, n_snapshots=101,
    )
    res = solve_fisher_kpp(params, u0_fn)
    u_min = float(np.min(res.u))
    u_max = float(np.max(res.u))
    print(
        f"\n[Max Principle SSP-RK3 Heaviside] (D={D}, rho={rho}, K={K:g}): "
        f"min={u_min:.3e}, max/K={u_max / K:.15f}, cfl={res.cfl.cfl:.6f}"
    )
    assert res.cfl.cfl <= 1.0
    assert u_min >= 0.0, f"SSP-RK3 violated strict non-negativity: min(u)={u_min:.3e}"
    assert u_max <= K * (1.0 + 1e-14), f"SSP-RK3 violated upper bound K: max(u)/K={u_max / K:.16f}"


def test_edge_case_C_smooth_gaussian_rk4_bounds() -> None:
    """Smooth resolved Gaussian on default (4, 'rk4') stays within [-1e-10*K, (1+1e-10)*K]."""
    D, rho, K = 0.03, 0.012, 1e6
    ell = math.sqrt(D / rho)
    sigma = 2.0 * ell
    L, T, nx = 80.0 * ell, 20.0 / rho, 320
    u0_fn = lambda x: K * np.exp(-0.5 * (x / sigma) ** 2)

    res = solve_fisher_kpp(FisherKPPParams(D=D, rho=rho, K=K, L=L, T=T, nx=nx, spatial_order=4, integrator="rk4"), u0_fn)
    u_min, u_max = float(np.min(res.u)), float(np.max(res.u))
    print(f"\n[Smooth RK4 Bounds] min/K={u_min / K:.3e}, (max-K)/K={(u_max - K) / K:.3e}")
    assert u_min >= -1e-10 * K
    assert u_max <= K * (1.0 + 1e-10)


# ===========================================================================
# 6. Benchmark D — Ablowitz-Zeppetella (1979) Exact Closed-Form Traveling Wave
# ===========================================================================

@pytest.mark.parametrize(
    "label,D,rho,K",
    [
        ("dimensionless", 1.0, 1.0, 1.0),
        ("gbm_clinical", 0.03, 0.012, 1e6),
    ],
)
def test_benchmark_D_ablowitz_zeppetella_exact_wave(label: str, D: float, rho: float, K: float) -> None:
    """Ablowitz-Zeppetella exact traveling wave: L2 rel error < 1e-6 and |c_est - c_AZ|/c_AZ < 1e-5."""
    ell = math.sqrt(D / rho)
    L = 120.0 * ell
    x0 = 60.0 * ell
    T = 5.0 / rho
    nx = 1000

    u0_fn = lambda x: exact_ablowitz_zeppetella(x, 0.0, D, rho, K, x0)[0]
    params = FisherKPPParams(
        D=D, rho=rho, K=K, L=L, T=T, nx=nx, spatial_order=4, integrator="rk4", n_snapshots=101
    )
    res = solve_fisher_kpp(params, u0_fn)

    u_exact_T, c_az = exact_ablowitz_zeppetella(res.x, T, D, rho, K, x0)
    err_T = rel_l2_error(res.u_final, u_exact_T)
    x_front = track_half_max_front(res, 0.5)
    c_est = estimate_wave_speed(res.t, x_front)
    speed_rel_err = abs(c_est - c_az) / c_az

    print(
        f"\n[Benchmark D: Ablowitz-Zeppetella ({label})] "
        f"L2_rel(T)={err_T:.3e}, c_est={c_est:.10f}, c_AZ={c_az:.10f}, speed_rel_err={speed_rel_err:.3e}"
    )

    assert err_T < 1e-6, f"AZ ({label}) L2 relative error {err_T:.3e} >= 1e-6"
    assert speed_rel_err < 1e-5, f"AZ ({label}) speed rel error {speed_rel_err:.3e} >= 1e-5"


def test_benchmark_D_nondimensional_invariance_profile() -> None:
    """Dimensionless and clinical GBM Ablowitz-Zeppetella normalized profiles must match to < 1e-12."""
    # Dimensionless
    res_dim = solve_fisher_kpp(
        FisherKPPParams(D=1.0, rho=1.0, K=1.0, L=120.0, T=5.0, nx=500, spatial_order=4, integrator="rk4"),
        lambda x: exact_ablowitz_zeppetella(x, 0.0, 1.0, 1.0, 1.0, 60.0)[0],
    )
    # Dimensional GBM
    D, rho, K = 0.03, 0.012, 1e6
    ell = math.sqrt(D / rho)
    res_gbm = solve_fisher_kpp(
        FisherKPPParams(D=D, rho=rho, K=K, L=120.0 * ell, T=5.0 / rho, nx=500, spatial_order=4, integrator="rk4"),
        lambda x: exact_ablowitz_zeppetella(x, 0.0, D, rho, K, 60.0 * ell)[0],
    )
    invariance_err = rel_l2_error(res_gbm.u_final / K, res_dim.u_final)
    print(f"\n[Nondimensionalization Invariance (AZ)] L2_rel(u_GBM/K vs u_dimless) = {invariance_err:.3e}")
    assert invariance_err < 1e-12


# ===========================================================================
# 7. Benchmark E — Minimal Traveling-Wave Speed (c* = 2*sqrt(D*rho)) & EvS
# ===========================================================================

def test_benchmark_E_minimal_wave_speed_and_bramson_evs() -> None:
    """Gaussian core converges monotonically from below to c* and matches Ebert-van Saarloos."""
    D, rho, K = 1.0, 1.0, 1.0
    ell = math.sqrt(D / rho)
    sigma = 2.0 * ell
    L, T, nx = 180.0 * ell, 70.0 / rho, 720
    c_star = 2.0 * math.sqrt(D * rho)

    params = FisherKPPParams(
        D=D, rho=rho, K=K, L=L, T=T, nx=nx,
        spatial_order=4, integrator="rk4", n_snapshots=141,
    )
    res = solve_fisher_kpp(params, lambda x: K * np.exp(-0.5 * (x / sigma) ** 2))
    x_front = track_half_max_front(res, 0.5)

    c_early = estimate_wave_speed(res.t, x_front, t_start=20.0 / rho, t_end=35.0 / rho)
    c_late = estimate_wave_speed(res.t, x_front, t_start=50.0 / rho, t_end=70.0 / rho)
    c_evs_late = exact_evs_windowed_speed(D, rho, 50.0 / rho, 70.0 / rho)
    evs_rel_err = abs(c_late - c_evs_late) / c_star

    print(
        f"\n[Benchmark E: Minimal Speed & EvS] c_early={c_early:.6f}, c_late={c_late:.6f}, "
        f"c_EvS={c_evs_late:.6f}, c*={c_star:.6f}, |c_late-c_EvS|/c*={evs_rel_err:.3e}"
    )

    assert c_early < c_late < c_star, f"Expected monotonic convergence from below: {c_early} < {c_late} < {c_star}"
    assert 0.98 * c_star < c_late < c_star, f"Late speed {c_late} outside (0.98*c*, c*)"
    assert evs_rel_err < 0.005, f"EvS relative mismatch {evs_rel_err:.4e} >= 0.005"


def test_benchmark_E_dimensional_scaling_law_across_regimes() -> None:
    """Verify exact c* = 2*sqrt(D*rho) scaling and dimensionless invariance across 4 (D, rho) regimes."""
    regimes = [
        ("unit", 1.0, 1.0, 1.0),
        ("high_D_low_rho", 4.0, 0.25, 1.0),
        ("low_D_high_rho", 0.25, 4.0, 1.0),
        ("gbm_clinical", 0.03, 0.012, 1e6),
    ]
    dimless_ratios: list[float] = []
    measured_speeds: list[float] = []
    c_stars: list[float] = []

    for name, D, rho, K in regimes:
        ell = math.sqrt(D / rho)
        sigma = 2.0 * ell
        L, T, nx = 180.0 * ell, 70.0 / rho, 720
        c_star = 2.0 * math.sqrt(D * rho)
        params = FisherKPPParams(
            D=D, rho=rho, K=K, L=L, T=T, nx=nx,
            spatial_order=4, integrator="rk4", n_snapshots=141,
        )
        res = solve_fisher_kpp(params, lambda x, K=K, sigma=sigma: K * np.exp(-0.5 * (x / sigma) ** 2))
        x_front = track_half_max_front(res, 0.5)
        c_est = estimate_wave_speed(res.t, x_front, t_start=50.0 / rho, t_end=70.0 / rho)
        c_evs = exact_evs_windowed_speed(D, rho, 50.0 / rho, 70.0 / rho)

        ratio = c_est / c_star
        dimless_ratios.append(ratio)
        measured_speeds.append(c_est)
        c_stars.append(c_star)
        print(
            f"\n[Scaling {name}] D={D}, rho={rho}, c_est={c_est:.8f}, c*={c_star:.8f}, "
            f"c_est/c*={ratio:.8f}, |c_est-c_EvS|/c*={abs(c_est - c_evs) / c_star:.3e}"
        )
        assert 0.98 * c_star < c_est < c_star
        assert abs(c_est - c_evs) / c_star < 0.005

    # Dimensionless ratio invariance across all 4 parameter sets (< 1e-4)
    ratio_spread = max(dimless_ratios) - min(dimless_ratios)
    print(f"\n[Scaling Invariance] max-min of c_est/(2*sqrt(D*rho)) across 4 regimes = {ratio_spread:.3e}")
    assert ratio_spread < 1e-4

    # Pairwise speed scaling ratios match sqrt(D_k*rho_k / (D_1*rho_1)) to < 1e-3
    for k in range(1, len(regimes)):
        emp_ratio = measured_speeds[k] / measured_speeds[0]
        theo_ratio = c_stars[k] / c_stars[0]
        rel_err = abs(emp_ratio - theo_ratio) / theo_ratio
        assert rel_err < 1e-3, f"Scaling law mismatch for {regimes[k][0]}: rel_err={rel_err:.3e}"


def test_benchmark_E_compact_heaviside_ssprk3() -> None:
    """Compact-support Heaviside IC under (2, 'ssprk3') satisfies BOTH 0 <= u <= K AND minimal speed c*."""
    D, rho, K = 1.0, 1.0, 1.0
    ell = math.sqrt(D / rho)
    L, T, nx = 180.0 * ell, 70.0 / rho, 720
    c_star = 2.0 * math.sqrt(D * rho)

    params = FisherKPPParams(
        D=D, rho=rho, K=K, L=L, T=T, nx=nx,
        spatial_order=2, integrator="ssprk3", cfl_safety=0.9, n_snapshots=141,
    )
    res = solve_fisher_kpp(params, lambda x: np.where(x <= 10.0 * ell, K, 0.0))
    x_front = track_half_max_front(res, 0.5)
    c_late = estimate_wave_speed(res.t, x_front, t_start=50.0 / rho, t_end=70.0 / rho)
    u_min, u_max = float(np.min(res.u)), float(np.max(res.u))

    print(
        f"\n[Benchmark E: Heaviside SSP-RK3] c_late={c_late:.6f} (c*={c_star:.6f}, ratio={c_late / c_star:.6f}), "
        f"min={u_min:.3e}, max/K={u_max / K:.15f}"
    )

    assert u_min >= 0.0
    assert u_max <= K * (1.0 + 1e-14)
    assert 0.98 * c_star < c_late < 1.005 * c_star


def test_benchmark_E_steep_vs_slow_exponential_tail_dispersion() -> None:
    """KPP dispersion relation: slow tail beta < lambda* gives c(beta) = D*beta + rho/beta > c*; steep tail gives c*."""
    D, rho, K = 1.0, 1.0, 1.0
    lam_star = math.sqrt(rho / D)
    c_star = 2.0 * math.sqrt(D * rho)
    L, x0, T, nx = 260.0, 20.0, 60.0, 1040

    # Slow tail: beta = 0.5 * lambda* => c(beta) = 2.5 * sqrt(D*rho)
    beta_slow = 0.5 * lam_star
    c_slow_exact = D * beta_slow + rho / beta_slow
    res_slow = solve_fisher_kpp(
        FisherKPPParams(D=D, rho=rho, K=K, L=L, T=T, nx=nx, spatial_order=4, integrator="rk4", n_snapshots=121),
        lambda x: K / (1.0 + np.exp(np.clip(beta_slow * (x - x0), -300.0, 300.0))),
    )
    c_slow_est = estimate_wave_speed(res_slow.t, track_half_max_front(res_slow, 0.5), t_start=30.0, t_end=55.0)

    # Steep tail: beta = 2.0 * lambda* > lambda* => collapses to minimal speed c* = 2.0
    beta_steep = 2.0 * lam_star
    res_steep = solve_fisher_kpp(
        FisherKPPParams(D=D, rho=rho, K=K, L=L, T=T, nx=nx, spatial_order=4, integrator="rk4", n_snapshots=121),
        lambda x: K / (1.0 + np.exp(np.clip(beta_steep * (x - x0), -300.0, 300.0))),
    )
    c_steep_est = estimate_wave_speed(res_steep.t, track_half_max_front(res_steep, 0.5), t_start=30.0, t_end=55.0)

    slow_rel_err = abs(c_slow_est - c_slow_exact) / c_slow_exact
    print(
        f"\n[KPP Tail Dispersion] slow(beta=0.5): c_est={c_slow_est:.6f} vs exact={c_slow_exact:.6f} "
        f"(rel_err={slow_rel_err:.3e}); steep(beta=2.0): c_est={c_steep_est:.6f} vs c*={c_star:.6f}"
    )

    assert slow_rel_err < 0.01
    assert 0.97 * c_star < c_steep_est < 1.005 * c_star
    assert c_slow_est > c_star + 0.4


# ===========================================================================
# 8. Empirical Convergence Orders
# ===========================================================================

@pytest.mark.parametrize("spatial_order,min_order", [(4, 3.9), (2, 1.9)])
def test_empirical_spatial_convergence_orders(spatial_order: int, min_order: float) -> None:
    """Measure spatial convergence rate on rho=0 cosine mode m=2 over Nx in {32, 64, 128}."""
    D, L, T = 1.0, 10.0, 1.0
    modes = {0: 0.5, 2: 0.3}
    dt_fixed = 5e-4  # Stable on Nx=128 for both orders; RK4 temporal error ~ O(1e-14)
    nxs = [32, 64, 128]
    errors = []

    for nx in nxs:
        res = solve_fisher_kpp(
            FisherKPPParams(
                D=D, rho=0.0, K=1.0, L=L, T=T, nx=nx, dt=dt_fixed,
                spatial_order=spatial_order, integrator="rk4", n_snapshots=2,
            ),
            lambda x: exact_neumann_cosine_diffusion(x, 0.0, D, L, modes),
        )
        u_ref = exact_neumann_cosine_diffusion(res.x, T, D, L, modes)
        errors.append(rel_l2_error(res.u_final, u_ref))

    orders = [math.log2(errors[i] / errors[i + 1]) for i in range(len(errors) - 1)]
    print(
        f"\n[Spatial Order={spatial_order}] errors(32,64,128)={[f'{e:.3e}' for e in errors]}, "
        f"empirical_orders={[round(p, 4) for p in orders]}"
    )
    for p in orders:
        assert p >= min_order, f"Spatial order {spatial_order} achieved {p:.3f} < {min_order}"


@pytest.mark.parametrize("integrator,min_order", [("rk4", 3.9), ("ssprk3", 2.9)])
def test_empirical_temporal_convergence_orders(integrator: str, min_order: float) -> None:
    """Measure temporal convergence rate on D=0 logistic ODE over dt in {0.2, 0.1, 0.05}."""
    rho, K, L, T, nx = 0.5, 1.0, 10.0, 4.0, 16
    x, _ = make_grid(L, nx)
    u0 = 0.1 + 0.7 * np.sin(math.pi * x / L) ** 2
    u_ref = exact_logistic_ode(u0, rho, K, T)
    dts = [0.2, 0.1, 0.05]
    errors = []

    for dt in dts:
        res = solve_fisher_kpp(
            FisherKPPParams(
                D=0.0, rho=rho, K=K, L=L, T=T, nx=nx, dt=dt,
                spatial_order=4 if integrator == "rk4" else 2, integrator=integrator, n_snapshots=2,
            ),
            u0,
        )
        errors.append(rel_l2_error(res.u_final, u_ref))

    orders = [math.log2(errors[i] / errors[i + 1]) for i in range(len(errors) - 1)]
    print(
        f"\n[Temporal Integrator={integrator}] errors(0.2,0.1,0.05)={[f'{e:.3e}' for e in errors]}, "
        f"empirical_orders={[round(p, 4) for p in orders]}"
    )
    for p in orders:
        assert p >= min_order, f"Temporal order for {integrator} achieved {p:.3f} < {min_order}"


# ===========================================================================
# 9. Front Tracking, Reproducibility & run_log.json Schema Audit
# ===========================================================================

def test_front_position_and_wave_speed_helpers() -> None:
    """Verify exact interpolation, rightmost downward crossing, NaN handling, and OLS slope."""
    x = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    # Exact linear crossing between x=2 (u=0.8) and x=3 (u=0.2) for level=0.5 => x=2.5
    u_mono = np.array([1.0, 1.0, 0.8, 0.2, 0.0])
    assert math.isclose(estimate_front_position(x, u_mono, 0.5), 2.5, abs_tol=1e-15)

    # Exact grid node crossing u[1] == 0.5 > u[2]
    u_node = np.array([0.9, 0.5, 0.1, 0.0, 0.0])
    assert math.isclose(estimate_front_position(x, u_node, 0.5), 1.0, abs_tol=1e-15)

    # Multiple crossings: must pick rightmost downward crossing (between x=3 and x=4)
    u_multi = np.array([0.9, 0.2, 0.8, 0.7, 0.3])
    assert math.isclose(estimate_front_position(x, u_multi, 0.5), 3.5, abs_tol=1e-15)

    # No downward crossing => NaN
    assert math.isnan(estimate_front_position(x, np.full(5, 0.9), 0.5))
    assert math.isnan(estimate_front_position(x, np.full(5, 0.1), 0.5))

    # OLS wave speed with NaNs and time windowing
    t = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
    xf = np.array([np.nan, 12.0, 15.5, 19.0, 22.5, np.nan])  # exact slope 3.5
    assert math.isclose(estimate_wave_speed(t, xf, t_start=1.0, t_end=4.0), 3.5, abs_tol=1e-14)

    with pytest.raises(ValueError):
        estimate_wave_speed(np.array([0.0, 1.0]), np.array([1.0, np.nan]))
    with pytest.raises(ValueError):
        estimate_wave_speed(np.array([1.0, 1.0]), np.array([2.0, 3.0]))


def test_reproducibility_bitwise_determinism() -> None:
    """Repeated identical runs produce bitwise identical snapshots and mass histories."""
    params = FisherKPPParams(D=0.03, rho=0.012, K=1e6, L=40.0, T=30.0, nx=80, seed=DEFAULT_SEED)

    def make_seeded_ic(x: np.ndarray) -> np.ndarray:
        # solve_fisher_kpp pins np.random.seed(params.seed) before calling u0(x)
        return 1e5 * (0.2 + 0.8 * np.random.rand(x.size))

    res1 = solve_fisher_kpp(params, make_seeded_ic)
    res2 = solve_fisher_kpp(params, make_seeded_ic)

    assert np.array_equal(res1.x, res2.x)
    assert np.array_equal(res1.t, res2.t)
    assert np.array_equal(res1.u, res2.u)
    assert np.array_equal(res1.u_final, res2.u_final)
    assert np.array_equal(res1.mass_history, res2.mass_history)


def test_log_run_schema_append_and_rfc8259_json(tmp_path: Path) -> None:
    """Audit log_run schema, multi-run append, and strict RFC 8259 JSON (dt_max: null for D=rho=0)."""
    log_file = tmp_path / "run_log.json"

    # Run 1: standard GBM via solve_fisher_kpp(..., log_path=...)
    p1 = FisherKPPParams(D=0.03, rho=0.012, K=1e6, L=20.0, T=10.0, nx=40, seed=42)
    res1 = solve_fisher_kpp(
        p1,
        lambda x: 5e5 * np.exp(-0.5 * (x / 3.0) ** 2),
        log_path=log_file,
        run_label="gbm_audit",
        tolerances={"l2_rel_max": 1e-6, "mass_drift_max": 1e-12},
    )

    # Run 2: degenerate static D=0, rho=0 (dt_max == inf -> JSON null) appended via log_run
    p2 = FisherKPPParams(D=0.0, rho=0.0, K=1.0, L=10.0, T=2.0, nx=16, seed=42)
    res2 = solve_fisher_kpp(p2, np.full(16, 0.25))
    log_run(res2, log_file, label="degenerate_static")

    # Strict RFC 8259 parse (rejects NaN / Infinity / -Infinity tokens)
    raw_text = log_file.read_text(encoding="utf-8")
    assert "NaN" not in raw_text and "Infinity" not in raw_text
    payload = json.loads(raw_text, parse_constant=_reject_json_nonfinite)

    assert isinstance(payload, dict) and list(payload.keys()) == ["runs"]
    assert len(payload["runs"]) == 2

    expected_top_keys = {
        "timestamp_utc",
        "label",
        "seed",
        "parameters",
        "discretization",
        "stability",
        "tolerances",
        "diagnostics",
        "wall_clock_seconds",
    }
    for entry in payload["runs"]:
        assert set(entry.keys()) == expected_top_keys
        parsed_ts = datetime.fromisoformat(entry["timestamp_utc"])
        assert parsed_ts.tzinfo is not None
        assert entry["seed"] == 42
        assert isinstance(entry["wall_clock_seconds"], float) and entry["wall_clock_seconds"] >= 0.0
        assert set(entry["parameters"].keys()) == {"D", "rho", "K", "L", "T"}
        assert set(entry["discretization"].keys()) == {
            "nx", "dx", "dt", "dt_requested", "n_steps", "n_snapshots",
            "spatial_order", "integrator", "cfl_safety",
        }
        assert set(entry["stability"].keys()) == {
            "r_diffusion", "r_reaction", "cfl", "cfl_max", "dt_max", "is_stable",
        }
        assert set(entry["diagnostics"].keys()) == {
            "mass_initial", "mass_final", "mass_rel_change",
            "u_min", "u_max", "u_final_min", "u_final_max",
        }

    run1, run2 = payload["runs"]
    assert run1["label"] == "gbm_audit"
    assert run1["tolerances"] == {"l2_rel_max": 1e-6, "mass_drift_max": 1e-12}
    assert isinstance(run1["stability"]["dt_max"], float) and math.isfinite(run1["stability"]["dt_max"])
    assert math.isclose(run1["discretization"]["dt"], res1.dt, rel_tol=1e-14)

    assert run2["label"] == "degenerate_static"
    assert run2["stability"]["dt_max"] is None, "D=0, rho=0 dt_max must serialize as JSON null"
    assert run2["stability"]["cfl"] == 0.0
    assert run2["stability"]["is_stable"] is True
    assert run2["diagnostics"]["mass_rel_change"] == 0.0
