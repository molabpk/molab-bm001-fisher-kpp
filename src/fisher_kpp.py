"""1D Fisher-KPP reaction-diffusion tumor-growth PDE solver.

Dimensional PDE on x in (0, L), t in (0, T] with homogeneous Neumann BCs:
    du/dt = D * d^2u/dx^2 + rho * u * (1 - u / K),   du/dx(0, t) = du/dx(L, t) = 0
Units: u, K [cells/mm^3]; x, L [mm]; t, T [day]; D [mm^2/day]; rho [1/day].

Nondimensionalization (D, rho, K > 0): u~ = u/K, t~ = rho*t, x~ = sqrt(rho/D)*x
    => du~/dt~ = d^2u~/dx~^2 + u~*(1 - u~);  c* = 2*sqrt(D*rho), c_AZ = (5/sqrt(6))*sqrt(D*rho).
Cell-centered grid x_i = (i + 0.5)*dx (dx = L/nx, nx >= 4) with even-reflected ghost cells
(np.pad(..., mode="symmetric")) giving symmetric zero-column-sum Laplacians (exact mass at rho=0):
    - spatial_order=4: (-u_{i-2} + 16*u_{i-1} - 30*u_i + 16*u_{i+1} - u_{i+2}) / (12*dx^2)
    - spatial_order=2: (u_{i-1} - 2*u_i + u_{i+1}) / dx^2
Explicit RK4 / Shu-Osher SSP-RK3 CFL criteria (r_D = D*dt/dx^2, r_rho = rho*dt):
    - (order=2, ssprk3): cfl = 2*r_D + r_rho <= 1.0 (SSP positivity & maximum principle)
    - other valid pairs: cfl = (kappa*r_D + r_rho)/z_crit <= 0.90 (kappa_2=4, kappa_4=16/3)
Integrates directly in dimensional coordinates so D = 0 and/or rho = 0 work without singularities.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json, math, time
from pathlib import Path
from typing import Callable
import numpy as np

RK4_Z_CRIT: float = 2.7852935634052815
SSPRK3_Z_CRIT: float = 2.5127453266183295
DEFAULT_SEED: int = 42
__all__ = [
    "RK4_Z_CRIT", "SSPRK3_Z_CRIT", "DEFAULT_SEED", "FisherKPPParams", "CFLReport",
    "SimulationResult", "make_grid", "compute_mass", "nondimensionalize_params",
    "compute_cfl", "solve_fisher_kpp", "estimate_front_position", "estimate_wave_speed", "log_run",
]

@dataclass(frozen=True)
class FisherKPPParams:
    """Physical [mm, day, cells/mm^3] and numerical parameters for the 1D Fisher-KPP solver."""
    D: float
    rho: float
    K: float = 1.0
    L: float = 100.0
    T: float = 10.0
    nx: int = 200
    dt: float | None = None
    spatial_order: int = 4
    integrator: str = "rk4"
    cfl_safety: float = 0.8
    n_snapshots: int = 101
    seed: int = DEFAULT_SEED

@dataclass(frozen=True)
class CFLReport:
    """Quantitative CFL stability diagnostics for explicit Fisher-KPP time integration."""
    r_diffusion: float
    r_reaction: float
    cfl: float
    cfl_max: float
    dt: float
    dt_max: float
    dx: float
    spatial_order: int
    integrator: str
    is_stable: bool

@dataclass
class SimulationResult:
    """Spatiotemporal density snapshots, discrete mass history, and solver diagnostics."""
    x: np.ndarray
    t: np.ndarray
    u: np.ndarray
    u_final: np.ndarray
    dx: float
    dt: float
    dt_requested: float | None
    n_steps: int
    cfl: CFLReport
    mass_history: np.ndarray
    runtime_seconds: float
    params: FisherKPPParams

def _real(name: str, val: object, *, lo: float | None = 0.0, strict: bool = False) -> float:
    if not isinstance(val, (int, float, np.number)) or isinstance(val, bool) or not math.isfinite(float(val)):
        raise ValueError(f"{name} must be finite, got {val!r}.")
    fval = float(val)
    if lo is not None and (fval <= lo if strict else fval < lo):
        raise ValueError(f"{name} must be {'>' if strict else '>='} {lo}, got {val!r}.")
    return fval

def _int(name: str, val: object, lo: int, hi: int | None = None) -> int:
    if not isinstance(val, (int, np.integer)) or isinstance(val, bool) or int(val) < lo or (hi is not None and int(val) >= hi):
        raise ValueError(f"{name} must be an int in [{lo}, {hi if hi is not None else 'inf'}), got {val!r}.")
    return int(val)

def _scheme(spatial_order: int, integrator: str) -> tuple[int, str]:
    order = _int("spatial_order", spatial_order, 2)
    if order not in (2, 4) or integrator not in ("rk4", "ssprk3"):
        raise ValueError(f"Expected spatial_order in (2, 4) and integrator in ('rk4', 'ssprk3'), got ({spatial_order!r}, {integrator!r}).")
    return order, integrator

def _assert_cfl(r: CFLReport) -> None:
    if not r.is_stable:
        raise ValueError(
            f"CFL stability violated: cfl={r.cfl:.6g} > cfl_max={r.cfl_max:.6g} "
            f"(r_diffusion={r.r_diffusion:.6g}, r_reaction={r.r_reaction:.6g}, dt={r.dt:.6g}, "
            f"dt_max={r.dt_max:.6g}, dx={r.dx:.6g}, spatial_order={r.spatial_order}, integrator={r.integrator!r})."
        )

def make_grid(L: float, nx: int) -> tuple[np.ndarray, float]:
    """Build cell-centered grid x_i = (i + 0.5)*dx [mm] on [0, L] with dx = L/nx."""
    dx = _real("L", L, strict=True) / (n := _int("nx", nx, 4))
    return (np.arange(n, dtype=np.float64) + 0.5) * dx, dx

def compute_mass(u: np.ndarray, dx: float) -> float | np.ndarray:
    """Compute exact discrete mass M_h = dx * sum_i u_i [cells/mm^2] over the last axis."""
    dxf, arr = _real("dx", dx, strict=True), np.asarray(u, dtype=np.float64)
    if arr.ndim == 0:
        raise ValueError("u must be at least 1-dimensional.")
    mass = np.sum(arr, axis=-1) * dxf
    return float(mass) if arr.ndim == 1 else mass

def nondimensionalize_params(D: float, rho: float, K: float, L: float, T: float) -> dict[str, float]:
    """Return scales (L_scale, T_scale, U_scale), (L_tilde, T_tilde), and (c_star, c_az, lambda_star)."""
    Df, rhof, Kf = _real("D", D, strict=True), _real("rho", rho, strict=True), _real("K", K, strict=True)
    Lf, Tf = _real("L", L, strict=True), _real("T", T)
    l_scale, sqrt_dr = math.sqrt(Df / rhof), math.sqrt(Df * rhof)
    return {
        "L_scale": l_scale, "T_scale": 1.0 / rhof, "U_scale": Kf, "L_tilde": Lf / l_scale,
        "T_tilde": rhof * Tf, "c_star": 2.0 * sqrt_dr,
        "c_az": (5.0 / math.sqrt(6.0)) * sqrt_dr, "lambda_star": math.sqrt(rhof / Df),
    }

def compute_cfl(D: float, rho: float, dx: float, dt: float, spatial_order: int = 4, integrator: str = "rk4") -> CFLReport:
    """Compute exact linear/SSP CFL stability metrics for explicit Fisher-KPP stepping."""
    Df, rhof = _real("D", D), _real("rho", rho)
    dxf, dtf = _real("dx", dx, strict=True), _real("dt", dt, strict=True)
    order, integ = _scheme(spatial_order, integrator)
    r_d, r_r = Df * dtf / (dxf * dxf), rhof * dtf
    scale, cfl_max, kappa = (
        (1.0, 1.0, 2.0) if (order == 2 and integ == "ssprk3")
        else (RK4_Z_CRIT if integ == "rk4" else SSPRK3_Z_CRIT, 0.90, 16.0 / 3.0 if order == 4 else 4.0)
    )
    cfl, denom = (kappa * r_d + r_r) / scale, kappa * Df / (dxf * dxf) + rhof
    dt_max = (cfl_max * scale) / denom if denom > 0.0 else math.inf
    return CFLReport(r_d, r_r, cfl, cfl_max, dtf, dt_max, dxf, order, integ, bool(cfl <= cfl_max))

def _rhs(u: np.ndarray, D: float, rho: float, K: float, dx: float, order: int) -> np.ndarray:
    """Vectorized dimensional RHS: D * L_h^(order)(u) + rho * u * (1 - u / K)."""
    out = np.zeros_like(u)
    if D > 0.0:
        up = np.pad(u, 2 if order == 4 else 1, mode="symmetric")
        lap = ((-up[:-4] + 16.0 * up[1:-3] - 30.0 * up[2:-2] + 16.0 * up[3:-1] - up[4:]) / (12.0 * dx * dx)
               if order == 4 else (up[:-2] - 2.0 * up[1:-1] + up[2:]) / (dx * dx))
        out += D * lap
    return out + rho * u * (1.0 - u / K) if rho > 0.0 else out

def solve_fisher_kpp(
    params: FisherKPPParams, u0: np.ndarray | Callable[[np.ndarray], np.ndarray],
    log_path: str | Path | None = None, run_label: str = "fisher_kpp", tolerances: dict[str, float] | None = None,
) -> SimulationResult:
    """Solve 1D Fisher-KPP du/dt = D*u_xx + rho*u*(1 - u/K) with Neumann BCs via RK4 or SSP-RK3."""
    t_wall0 = time.perf_counter()
    D, rho, T = _real("D", params.D), _real("rho", params.rho), _real("T", params.T)
    K, L = _real("K", params.K, strict=True), _real("L", params.L, strict=True)
    nx, n_snaps_req, seed = _int("nx", params.nx, 4), _int("n_snapshots", params.n_snapshots, 2), _int("seed", params.seed, 0, 2**32)
    order, integ = _scheme(params.spatial_order, params.integrator)
    cfl_safety = _real("cfl_safety", params.cfl_safety, strict=True)
    if cfl_safety > 1.0:
        raise ValueError(f"cfl_safety must be in (0, 1], got {params.cfl_safety!r}.")
    dt_req = None if params.dt is None else _real("dt", params.dt, strict=True)
    np.random.seed(seed)
    x, dx = make_grid(L, nx)
    u = np.array(u0(x) if callable(u0) else u0, dtype=np.float64, copy=True)
    if u.shape != (nx,) or not np.all(np.isfinite(u)) or np.any(u < 0.0):
        raise ValueError(f"u0 must have shape ({nx},), be finite, and be >= 0.")
    if dt_req is not None:
        _assert_cfl(compute_cfl(D, rho, dx, dt_req, order, integ))
        dt_base = dt_req
    else:
        dt_max = compute_cfl(D, rho, dx, 1.0, order, integ).dt_max
        dt_base = cfl_safety * dt_max if math.isfinite(dt_max) else (T if T > 0.0 else 1.0)
    n_steps = max(1, int(math.ceil(T / dt_base - 1e-12))) if T > 0.0 else 0
    dt_eff = (T / n_steps) if n_steps > 0 else dt_base
    cfl_eff = compute_cfl(D, rho, dx, dt_eff, order, integ)
    if not cfl_eff.is_stable:
        n_steps, dt_eff = (n_steps + 1, T / (n_steps + 1)) if n_steps > 0 else (0, math.nextafter(dt_eff, 0.0))
        cfl_eff = compute_cfl(D, rho, dx, dt_eff, order, integ)
    _assert_cfl(cfl_eff)
    snap_steps = np.unique(np.round(np.linspace(0, n_steps, min(n_snaps_req, n_steps + 1))).astype(int))
    u_snaps = np.empty((snap_steps.size, nx), dtype=np.float64)
    t_snaps = snap_steps.astype(np.float64) * dt_eff
    t_snaps[0], t_snaps[-1], u_snaps[0], next_snap = 0.0, T, u, 1
    for step in range(1, n_steps + 1):
        if integ == "rk4":
            k1 = _rhs(u, D, rho, K, dx, order)
            k2 = _rhs(u + 0.5 * dt_eff * k1, D, rho, K, dx, order)
            k3 = _rhs(u + 0.5 * dt_eff * k2, D, rho, K, dx, order)
            k4 = _rhs(u + dt_eff * k3, D, rho, K, dx, order)
            u = u + (dt_eff / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        else:
            u1 = u + dt_eff * _rhs(u, D, rho, K, dx, order)
            u2 = 0.75 * u + 0.25 * (u1 + dt_eff * _rhs(u1, D, rho, K, dx, order))
            u = (1.0 / 3.0) * u + (2.0 / 3.0) * (u2 + dt_eff * _rhs(u2, D, rho, K, dx, order))
        if next_snap < snap_steps.size and step == snap_steps[next_snap]:
            u_snaps[next_snap] = u
            next_snap += 1
    result = SimulationResult(
        x, t_snaps, u_snaps, u.copy(), dx, dt_eff, dt_req, n_steps, cfl_eff,
        np.asarray(compute_mass(u_snaps, dx), dtype=np.float64), time.perf_counter() - t_wall0, params,
    )
    if log_path is not None:
        log_run(result, log_path, label=run_label, tolerances=tolerances)
    return result

def estimate_front_position(x: np.ndarray, u: np.ndarray, level: float) -> float:
    """Linearly interpolate rightmost crossing u[i] >= level > u[i+1] [mm], or NaN if none."""
    x_arr, u_arr = np.asarray(x, dtype=np.float64), np.asarray(u, dtype=np.float64)
    if x_arr.ndim != 1 or x_arr.shape != u_arr.shape or x_arr.size < 2:
        raise ValueError("x and u must be matching 1D arrays of length >= 2.")
    lvl = _real("level", level, lo=None)
    hits = np.flatnonzero((u_arr[:-1] >= lvl) & (u_arr[1:] < lvl))
    if hits.size == 0:
        return float(np.nan)
    i = int(hits[-1])
    return float(x_arr[i] + ((lvl - float(u_arr[i])) / (float(u_arr[i + 1]) - float(u_arr[i]))) * (x_arr[i + 1] - x_arr[i]))

def estimate_wave_speed(
    t: np.ndarray, x_front: np.ndarray, t_start: float | None = None, t_end: float | None = None,
) -> float:
    """Estimate traveling-wave speed [mm/day] via OLS slope of finite x_front(t)."""
    t_arr, xf_arr = np.asarray(t, dtype=np.float64), np.asarray(x_front, dtype=np.float64)
    if t_arr.ndim != 1 or t_arr.shape != xf_arr.shape:
        raise ValueError("t and x_front must be 1D arrays of equal length.")
    mask = np.isfinite(t_arr) & np.isfinite(xf_arr)
    if t_start is not None:
        mask &= t_arr >= _real("t_start", t_start, lo=None)
    if t_end is not None:
        mask &= t_arr <= _real("t_end", t_end, lo=None)
    ts, xs = t_arr[mask], xf_arr[mask]
    if ts.size < 2 or (denom := float(np.dot(dt_c := ts - float(np.mean(ts)), dt_c))) <= 0.0:
        raise ValueError("estimate_wave_speed requires >= 2 valid points with a non-zero time span.")
    return float(np.dot(dt_c, xs - float(np.mean(xs))) / denom)

def log_run(
    result: SimulationResult, log_path: str | Path, label: str = "fisher_kpp", tolerances: dict[str, float] | None = None,
) -> None:
    """Append a reproducible RFC 8259 JSON run record to log_path under {'runs': [...]}."""
    p, cfl = result.params, result.cfl
    m0, mf = float(result.mass_history[0]), float(result.mass_history[-1])
    entry = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(), "label": str(label), "seed": int(p.seed),
        "parameters": {"D": float(p.D), "rho": float(p.rho), "K": float(p.K), "L": float(p.L), "T": float(p.T)},
        "discretization": {
            "nx": int(p.nx), "dx": float(result.dx), "dt": float(result.dt), "dt_requested": result.dt_requested,
            "n_steps": int(result.n_steps), "n_snapshots": int(result.t.size),
            "spatial_order": int(p.spatial_order), "integrator": str(p.integrator), "cfl_safety": float(p.cfl_safety),
        },
        "stability": {
            "r_diffusion": float(cfl.r_diffusion), "r_reaction": float(cfl.r_reaction), "cfl": float(cfl.cfl),
            "cfl_max": float(cfl.cfl_max), "dt_max": float(cfl.dt_max) if math.isfinite(cfl.dt_max) else None, "is_stable": bool(cfl.is_stable),
        },
        "tolerances": {str(k): float(v) for k, v in tolerances.items()} if tolerances else {},
        "diagnostics": {
            "mass_initial": m0, "mass_final": mf, "mass_rel_change": (mf - m0) / m0 if m0 > 0.0 else (0.0 if mf == 0.0 else None),
            "u_min": float(np.min(result.u)), "u_max": float(np.max(result.u)),
            "u_final_min": float(np.min(result.u_final)), "u_final_max": float(np.max(result.u_final)),
        },
        "wall_clock_seconds": float(result.runtime_seconds),
    }
    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    loaded = json.loads(path.read_text(encoding="utf-8")) if path.exists() and path.stat().st_size > 0 else {}
    data = loaded if isinstance(loaded, dict) and isinstance(loaded.get("runs"), list) else {"runs": []}
    data["runs"].append(entry)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
