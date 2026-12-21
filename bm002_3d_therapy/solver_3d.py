"""3D Anisotropic Glioblastoma Reaction-Diffusion-Therapy Finite-Volume Solver.

Governing PDE on active brain parenchyma Omega(t) subset R^3 with zero-flux BCs:
    dc/dt = div(D(x) grad c) + rho * c * (1 - c / K) - R_RT(x, t) - gamma_tmz * C(t) * c,
    n . (D(x) grad c) = 0   on dOmega_skull U dOmega_CSF U dOmega_cavity(t).

Units:
    c, K [cells/mm^3]; x, y, z [mm]; t [day]; D [mm^2/day]; rho [1/day].

Numerical Method (2nd-Order Strang Operator Splitting):
    1. Half-step exact analytical logistic proliferation (dt / 2):
           c* = K * c / (c + (K - c) * exp(-rho * dt / 2))   for rho > 0, c > 0.
    2. Full-step 3D Crank-Nicolson diffusion on active Finite Volume DOFs:
           (I - 0.5 * dt_sub * L_h) c^{**} = (I + 0.5 * dt_sub * L_h) c*,
       where L_h is the symmetric negative semi-definite zero-row-sum 7-point FV
       divergence operator with harmonic-mean face diffusivities, solved via
       Conjugate Gradient (`scipy.sparse.linalg.cg`) to rtol = 1e-13.
    3. Half-step exact analytical logistic proliferation (dt / 2).
    4. Coupled 1-compartment TMZ PK/PD step and scheduled discrete events
       (`t_surg` resection + boundary update, `rt_days` LQ irradiation).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any, Callable
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from bm002_3d_therapy.geometry import (
    BrainGeometry,
    build_brain_geometry,
)
from bm002_3d_therapy.therapy_ops import (
    TMZ_HALF_LIFE_HOURS,
    apply_resection,
    apply_rt_fraction,
    step_tmz_pharmacokinetics,
)

DEFAULT_SEED: int = 42


@dataclass(frozen=True)
class Solver3DParams:
    """Physical and numerical parameters for the 3D reaction-diffusion-therapy solver."""

    rho: float = 0.03
    K: float = 1.0e5
    T: float = 180.0
    dt: float = 0.5
    spacing: tuple[float, float, float] | None = None
    rt_dose_gy: float = 2.0
    rt_alpha: float = 0.03
    rt_alpha_beta: float = 10.0
    tmz_gamma: float = 0.25
    tmz_half_life_hours: float = TMZ_HALF_LIFE_HOURS
    cg_rtol: float = 1.0e-13
    cg_maxiter: int = 500
    seed: int = DEFAULT_SEED


@dataclass
class Simulation3DResult:
    """Outputs, clinical state snapshots, and conservation/therapy trajectories."""

    c_initial: np.ndarray
    c_final: np.ndarray
    c_pre_surg: np.ndarray | None
    c_post_surg: np.ndarray | None
    cavity_mask: np.ndarray | None
    snapshots: dict[float, np.ndarray]
    t_history: np.ndarray
    mass_history: np.ndarray
    tmz_history: np.ndarray
    geometry_final: BrainGeometry
    params: Solver3DParams
    n_steps: int
    dt: float
    runtime_seconds: float


def compute_3d_mass(c: np.ndarray, spacing: tuple[float, float, float]) -> float:
    """Compute exact discrete 3D tumor cell count M_h = dx*dy*dz * sum_{i,j,k} c [cells]."""
    arr = np.asarray(c, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(f"c must be a 3D array, got shape {arr.shape}.")
    vol = float(spacing[0]) * float(spacing[1]) * float(spacing[2])
    if not math.isfinite(vol) or vol <= 0.0:
        raise ValueError(f"Invalid voxel spacing {spacing!r}.")
    return float(np.sum(arr, dtype=np.float64) * vol)


def _step_logistic_exact(
    c_act: np.ndarray,
    rho: float,
    K: float,
    tau: float,
) -> np.ndarray:
    """Advance dc/dt = rho * c * (1 - c / K) analytically over interval `tau` [day]."""
    if rho == 0.0 or tau == 0.0:
        return c_act
    pos = c_act > 0.0
    if not np.any(pos):
        return c_act
    out = np.zeros_like(c_act)
    c_pos = c_act[pos]
    exp_factor = math.exp(-rho * tau)
    out[pos] = (K * c_pos) / (c_pos + (K - c_pos) * exp_factor)
    return out


def build_fv_diffusion_operator(
    geometry: BrainGeometry,
) -> tuple[sp.csr_matrix, np.ndarray]:
    """Assemble the symmetric zero-row-sum 3D FV diffusion operator L_h on active DOFs.

    Returns:
        `(L_csr, active_idx)` where `active_idx` are flat indices into `c.ravel()` for
        active parenchymal voxels and `L_csr` has shape `(n_active, n_active)` [1/day].
    """
    active_idx = np.flatnonzero(geometry.domain_mask)
    n_act = int(active_idx.size)
    if n_act == 0:
        return sp.csr_matrix((0, 0), dtype=np.float64), active_idx

    dof_map = np.full(geometry.shape, -1, dtype=np.int64)
    dof_map.ravel()[active_idx] = np.arange(n_act, dtype=np.int64)

    dx, dy, dz = geometry.spacing
    inv_dx2 = 1.0 / (dx * dx)
    inv_dy2 = 1.0 / (dy * dy)
    inv_dz2 = 1.0 / (dz * dz)

    rows_list: list[np.ndarray] = []
    cols_list: list[np.ndarray] = []
    vals_list: list[np.ndarray] = []
    diag_accum = np.zeros(n_act, dtype=np.float64)

    # X-interior faces
    fx = geometry.faces.Dx[1:-1, :, :]
    ix, iy, iz = np.nonzero(fx > 0.0)
    if ix.size > 0:
        p = dof_map[ix, iy, iz]
        q = dof_map[ix + 1, iy, iz]
        w = fx[ix, iy, iz] * inv_dx2
        rows_list.extend((p, q))
        cols_list.extend((q, p))
        vals_list.extend((w, w))
        np.add.at(diag_accum, p, -w)
        np.add.at(diag_accum, q, -w)

    # Y-interior faces
    fy = geometry.faces.Dy[:, 1:-1, :]
    ix, iy, iz = np.nonzero(fy > 0.0)
    if ix.size > 0:
        p = dof_map[ix, iy, iz]
        q = dof_map[ix, iy + 1, iz]
        w = fy[ix, iy, iz] * inv_dy2
        rows_list.extend((p, q))
        cols_list.extend((q, p))
        vals_list.extend((w, w))
        np.add.at(diag_accum, p, -w)
        np.add.at(diag_accum, q, -w)

    # Z-interior faces
    fz = geometry.faces.Dz[:, :, 1:-1]
    ix, iy, iz = np.nonzero(fz > 0.0)
    if ix.size > 0:
        p = dof_map[ix, iy, iz]
        q = dof_map[ix, iy, iz + 1]
        w = fz[ix, iy, iz] * inv_dz2
        rows_list.extend((p, q))
        cols_list.extend((q, p))
        vals_list.extend((w, w))
        np.add.at(diag_accum, p, -w)
        np.add.at(diag_accum, q, -w)

    diag_idx = np.arange(n_act, dtype=np.int64)
    rows_list.append(diag_idx)
    cols_list.append(diag_idx)
    vals_list.append(diag_accum)

    rows = np.concatenate(rows_list)
    cols = np.concatenate(cols_list)
    vals = np.concatenate(vals_list)
    L_csr = sp.coo_matrix((vals, (rows, cols)), shape=(n_act, n_act)).tocsr()
    return L_csr, active_idx


def _prepare_cn_matrices(
    L_csr: sp.csr_matrix,
    dt_eff: float,
) -> tuple[sp.csr_matrix, sp.csr_matrix, int]:
    """Build Crank-Nicolson (A, B, n_sub) matrices guaranteeing M-matrix positivity."""
    n_act = L_csr.shape[0]
    if n_act == 0 or L_csr.nnz == 0:
        ident = sp.eye(n_act, format="csr", dtype=np.float64)
        return ident, ident, 1

    max_abs_diag = float(np.max(-L_csr.diagonal()))
    if max_abs_diag <= 0.0:
        ident = sp.eye(n_act, format="csr", dtype=np.float64)
        return ident, ident, 1

    # Ensure 0.5 * dt_sub * |L_ii| <= 0.85 so B = I + 0.5 * dt_sub * L_h >= 0 entrywise
    n_sub = max(1, int(math.ceil(0.5 * dt_eff * max_abs_diag / 0.85)))
    dt_sub = dt_eff / n_sub
    ident = sp.eye(n_act, format="csr", dtype=np.float64)
    half = 0.5 * dt_sub
    A = (ident - half * L_csr).tocsr()
    B = (ident + half * L_csr).tocsr()
    return A, B, n_sub


def _parse_event_schedule(
    schedule: dict[str, Any] | None,
    dt_eff: float,
    n_steps: int,
    default_rt_dose: float,
    default_tmz_dose: float = 75.0,
) -> tuple[int | None, Any, dict[int, float], dict[int, float]]:
    """Map continuous clinical event days (`t_surg`, `rt_days`, `tmz_days`) to step indices."""
    if not schedule:
        return None, None, {}, {}

    t_max = n_steps * dt_eff
    surg_step: int | None = None
    t_surg = schedule.get("t_surg")
    if t_surg is not None:
        ts = float(t_surg)
        if 0.0 <= ts <= t_max + 1e-9:
            surg_step = min(n_steps, max(0, int(round(ts / dt_eff))))

    cavity_spec = schedule.get("cavity_mask")

    rt_step_doses: dict[int, float] = {}
    rt_raw = schedule.get("rt_days")
    if isinstance(rt_raw, dict):
        for day_k, dose_v in rt_raw.items():
            d_t = float(day_k)
            if 0.0 <= d_t <= t_max + 1e-9:
                idx = min(n_steps, max(0, int(round(d_t / dt_eff))))
                rt_step_doses[idx] = rt_step_doses.get(idx, 0.0) + float(dose_v)
    elif rt_raw is not None:
        for day_k in rt_raw:
            d_t = float(day_k)
            if 0.0 <= d_t <= t_max + 1e-9:
                idx = min(n_steps, max(0, int(round(d_t / dt_eff))))
                rt_step_doses[idx] = rt_step_doses.get(idx, 0.0) + float(default_rt_dose)

    tmz_step_doses: dict[int, float] = {}
    tmz_raw = schedule.get("tmz_days")
    if isinstance(tmz_raw, dict):
        for day_k, dose_v in tmz_raw.items():
            d_t = float(day_k)
            if 0.0 <= d_t < t_max - 1e-12 or (n_steps == 0 and d_t == 0.0):
                idx = min(max(0, n_steps - 1), max(0, int(round(d_t / dt_eff))))
                tmz_step_doses[idx] = tmz_step_doses.get(idx, 0.0) + float(dose_v)
    elif tmz_raw is not None:
        for item in tmz_raw:
            if isinstance(item, (tuple, list)) and len(item) == 2:
                d_t, dose_v = float(item[0]), float(item[1])
            else:
                d_t, dose_v = float(item), float(default_tmz_dose)
            if 0.0 <= d_t < t_max - 1e-12:
                idx = min(max(0, n_steps - 1), max(0, int(round(d_t / dt_eff))))
                tmz_step_doses[idx] = tmz_step_doses.get(idx, 0.0) + dose_v

    return surg_step, cavity_spec, rt_step_doses, tmz_step_doses


def solve_3d(
    geometry: BrainGeometry,
    c0: np.ndarray,
    params: Solver3DParams | None = None,
    schedule: dict[str, Any] | None = None,
    *,
    cavity_mask: np.ndarray | Callable[[np.ndarray, BrainGeometry], np.ndarray] | None = None,
    snapshot_days: list[float] | tuple[float, ...] | None = None,
) -> Simulation3DResult:
    """Solve the 3D anisotropic reaction-diffusion-therapy PDE with event scheduling.

    Args:
        geometry: `BrainGeometry` specifying 3D masks, spacing, and face diffusivities.
        c0: Initial 3D tumor cell density [cells/mm^3], shape matching `geometry.shape`.
        params: `Solver3DParams` physical and time-stepping configuration.
        schedule: Optional dictionary containing `'t_surg'`, `'rt_days'`, `'tmz_days'`,
            and optionally `'cavity_mask'`.
        cavity_mask: Optional 3D boolean mask (or `callable(c_pre, geom) -> mask`) used at
            `t_surg` if not already supplied inside `schedule['cavity_mask']`.
        snapshot_days: Optional sequence of simulation days at which full 3D volumes are saved.

    Returns:
        `Simulation3DResult` with final state, pre/post-op volumes, and mass/TMZ trajectories.
    """
    t_wall0 = time.perf_counter()
    p = Solver3DParams() if params is None else params

    if p.rho < 0.0 or not math.isfinite(p.rho):
        raise ValueError(f"rho must be finite and >= 0, got {p.rho!r}.")
    if p.K <= 0.0 or not math.isfinite(p.K):
        raise ValueError(f"K must be finite and > 0, got {p.K!r}.")
    if p.T < 0.0 or not math.isfinite(p.T):
        raise ValueError(f"T must be finite and >= 0, got {p.T!r}.")
    if p.dt <= 0.0 or not math.isfinite(p.dt):
        raise ValueError(f"dt must be finite and > 0, got {p.dt!r}.")

    np.random.seed(int(p.seed))

    if p.spacing is not None and tuple(p.spacing) != geometry.spacing:
        geom = build_brain_geometry(
            wm_mask=geometry.wm_mask,
            gm_mask=geometry.gm_mask,
            csf_mask=geometry.csf_mask,
            spacing=p.spacing,
            affine=geometry.affine,
            d_gray=geometry.d_gray,
            d_white=geometry.d_white,
            d_csf=geometry.d_csf,
        )
        if np.any(geometry.cavity_mask):
            geom.update_cavity(geometry.cavity_mask)
    else:
        geom = geometry.copy()

    c_init = np.asarray(c0, dtype=np.float64).copy()
    if c_init.shape != geom.shape or not np.all(np.isfinite(c_init)) or np.any(c_init < 0.0):
        raise ValueError(f"c0 must match geometry shape {geom.shape}, be finite, and be >= 0.")
    # Enforce zero initial tumor density outside active brain parenchyma (CSF/skull/cavity)
    c_init[~geom.domain_mask] = 0.0
    c = c_init.copy()

    n_steps = int(round(p.T / p.dt)) if p.T > 0.0 else 0
    if p.T > 0.0 and n_steps == 0:
        n_steps = 1
    dt_eff = (p.T / n_steps) if n_steps > 0 else p.dt

    sched_dict = dict(schedule) if schedule is not None else {}
    if cavity_mask is not None and "cavity_mask" not in sched_dict:
        sched_dict["cavity_mask"] = cavity_mask

    surg_step, cav_spec, rt_step_doses, tmz_step_doses = _parse_event_schedule(
        sched_dict, dt_eff, n_steps, default_rt_dose=p.rt_dose_gy
    )

    snap_step_map: dict[int, float] = {}
    if snapshot_days is not None:
        for sd in snapshot_days:
            sd_f = float(sd)
            if 0.0 <= sd_f <= p.T + 1e-9:
                snap_step_map[min(n_steps, max(0, int(round(sd_f / dt_eff))))] = sd_f

    c_pre_surg: np.ndarray | None = None
    c_post_surg: np.ndarray | None = None
    cavity_used: np.ndarray | None = None

    def _execute_resection(c_curr: np.ndarray) -> np.ndarray:
        nonlocal c_pre_surg, c_post_surg, cavity_used
        c_pre_surg = c_curr.copy()
        if cav_spec is None:
            cav_arr = (c_curr >= 0.16 * p.K) & geom.domain_mask
        elif callable(cav_spec):
            cav_arr = np.asarray(cav_spec(c_curr, geom), dtype=bool)
        else:
            cav_arr = np.asarray(cav_spec, dtype=bool)
        cavity_used = cav_arr.copy()
        c_after = apply_resection(c_curr, cav_arr, geometry=geom)
        c_post_surg = c_after.copy()
        return c_after

    if surg_step == 0:
        c = _execute_resection(c)
    if 0 in rt_step_doses:
        c = apply_rt_fraction(c, dose_gy=rt_step_doses[0], alpha=p.rt_alpha, alpha_beta=p.rt_alpha_beta)

    L_csr, active_idx = build_fv_diffusion_operator(geom)
    A_cn, B_cn, n_diff_sub = _prepare_cn_matrices(L_csr, dt_eff)
    has_diffusion = L_csr.nnz > 0

    t_history = np.linspace(0.0, p.T, n_steps + 1, dtype=np.float64)
    mass_history = np.empty(n_steps + 1, dtype=np.float64)
    tmz_history = np.zeros(n_steps + 1, dtype=np.float64)
    mass_history[0] = compute_3d_mass(c, geom.spacing)

    snapshots: dict[float, np.ndarray] = {}
    if 0 in snap_step_map:
        snapshots[snap_step_map[0]] = c.copy()

    tmz_conc: float = 0.0
    c_act = c.ravel()[active_idx].copy()

    for step in range(1, n_steps + 1):
        # 1. Half-step exact analytical logistic proliferation
        if p.rho > 0.0 and c_act.size > 0:
            c_act = _step_logistic_exact(c_act, p.rho, p.K, 0.5 * dt_eff)

        # 2. Full-step 3D Crank-Nicolson diffusion via symmetric zero-sum CG
        if has_diffusion and c_act.size > 0:
            for _ in range(n_diff_sub):
                rhs = B_cn.dot(c_act)
                c_act, info = spla.cg(
                    A_cn, rhs, x0=c_act, rtol=p.cg_rtol, atol=0.0, maxiter=p.cg_maxiter
                )
                if info != 0:
                    raise RuntimeError(f"3D Crank-Nicolson CG failed to converge at step {step} (info={info}).")

        # 3. Half-step exact analytical logistic proliferation
        if p.rho > 0.0 and c_act.size > 0:
            c_act = _step_logistic_exact(c_act, p.rho, p.K, 0.5 * dt_eff)

        # Synchronize full 3D grid when therapy or diagnostics occur
        tmz_dose_today = tmz_step_doses.get(step - 1, 0.0)
        if tmz_dose_today > 0.0 or tmz_conc > 1.0e-15:
            c.fill(0.0)
            c.ravel()[active_idx] = c_act
            c, tmz_conc = step_tmz_pharmacokinetics(
                c,
                tmz_conc,
                dt_eff,
                tmz_dose_today,
                p.tmz_gamma,
                half_life_hours=p.tmz_half_life_hours,
            )
            c_act = c.ravel()[active_idx].copy()

        # Scheduled surgical resection at t = t_surg (rebuilds zero-flux cavity operator)
        if surg_step is not None and step == surg_step and surg_step > 0:
            c.fill(0.0)
            c.ravel()[active_idx] = c_act
            c = _execute_resection(c)
            L_csr, active_idx = build_fv_diffusion_operator(geom)
            A_cn, B_cn, n_diff_sub = _prepare_cn_matrices(L_csr, dt_eff)
            has_diffusion = L_csr.nnz > 0
            c_act = c.ravel()[active_idx].copy()

        # Scheduled Linear-Quadratic radiotherapy fraction
        if step in rt_step_doses:
            c.fill(0.0)
            c.ravel()[active_idx] = c_act
            c = apply_rt_fraction(
                c, dose_gy=rt_step_doses[step], alpha=p.rt_alpha, alpha_beta=p.rt_alpha_beta
            )
            c_act = c.ravel()[active_idx].copy()

        mass_history[step] = float(np.sum(c_act, dtype=np.float64) * geom.voxel_volume)
        tmz_history[step] = tmz_conc

        if step in snap_step_map:
            c.fill(0.0)
            c.ravel()[active_idx] = c_act
            snapshots[snap_step_map[step]] = c.copy()

    c_final = np.zeros(geom.shape, dtype=np.float64)
    c_final.ravel()[active_idx] = c_act

    return Simulation3DResult(
        c_initial=c_init,
        c_final=c_final,
        c_pre_surg=c_pre_surg,
        c_post_surg=c_post_surg,
        cavity_mask=cavity_used,
        snapshots=snapshots,
        t_history=t_history,
        mass_history=mass_history,
        tmz_history=tmz_history,
        geometry_final=geom,
        params=p,
        n_steps=n_steps,
        dt=dt_eff,
        runtime_seconds=time.perf_counter() - t_wall0,
    )
