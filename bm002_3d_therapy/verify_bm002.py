"""Automated Verification Suite & Clinical Visualization for MoLab-BM-002 (3D Therapy).

Executes comprehensive physical, mathematical, and clinical assertions for:
    (a) Exact 3D Finite-Volume mass conservation (< 1e-10) under rho = 0 and disabled
        therapy across heterogeneous WM/GM and zero-flux CSF/skull Neumann boundaries.
    (b) Measurable anisotropic tumor elongation into White Matter (D_white = 5 * D_gray)
        versus Cortical Gray Matter across a 3D WM/GM interface.
    (c) Gross Total Resection + Stupp-protocol chemoradiation (60 Gy / 30 fractions +
        concurrent/adjuvant TMZ) reducing tumor burden, preserving zero-flux cavity BCs,
        and leaving realistic microscopic residual infiltration & day-180 recurrence margin.
    (d) Auxiliary unit checks on NIfTI (.nii.gz) I/O, harmonic face diffusivities,
        Linear-Quadratic survival, TMZ 1.8-hour half-life PK, and D = 0 logistic ODE.

Saves a 300-DPI multi-planar (Axial / Coronal / Sagittal) 3-timepoint visualization to
`results/bm002_verification.png`.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import tempfile
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.gridspec import GridSpec
import numpy as np
from scipy.ndimage import binary_dilation

from bm002_3d_therapy.geometry import (
    BrainGeometry,
    build_brain_geometry,
    generate_spherical_brain_phantom,
    load_nifti_tissue_masks,
    save_nifti_tissue_masks,
)
from bm002_3d_therapy.solver_3d import (
    Simulation3DResult,
    Solver3DParams,
    compute_3d_mass,
    solve_3d,
)
from bm002_3d_therapy.therapy_ops import (
    apply_resection,
    apply_rt_fraction,
    generate_stupp_schedule,
    step_tmz_pharmacokinetics,
)


def _gaussian_seed_3d(
    geometry: BrainGeometry,
    center_mm: tuple[float, float, float],
    sigma_mm: float,
    amplitude: float,
) -> np.ndarray:
    """Create a 3D isotropic Gaussian tumor seed restricted to active brain parenchyma."""
    nx, ny, nz = geometry.shape
    dx, dy, dz = geometry.spacing
    x = (np.arange(nx, dtype=np.float64) + 0.5) * dx
    y = (np.arange(ny, dtype=np.float64) + 0.5) * dy
    z = (np.arange(nz, dtype=np.float64) + 0.5) * dz
    xx, yy, zz = np.meshgrid(
        x - center_mm[0], y - center_mm[1], z - center_mm[2], indexing="ij"
    )
    r2 = xx * xx + yy * yy + zz * zz
    c0 = amplitude * np.exp(-0.5 * r2 / (sigma_mm * sigma_mm))
    c0[~geometry.domain_mask] = 0.0
    return c0


def test_nifti_io_and_harmonic_diffusivities() -> dict[str, float]:
    """Verify nibabel .nii.gz round-trip loading, D_w = 5*D_g, and zero-flux CSF/skull faces."""
    phantom = generate_spherical_brain_phantom(
        shape=(32, 32, 32),
        spacing=(2.0, 2.0, 2.0),
        r_csf=8.0,
        r_wm=20.0,
        r_gm=28.0,
        d_gray=0.01,
    )
    assert math.isclose(phantom.d_white, 0.05, rel_tol=1e-15)
    assert math.isclose(phantom.d_gray, 0.01, rel_tol=1e-15)
    assert phantom.d_csf == 0.0

    with tempfile.TemporaryDirectory() as tmpdir:
        paths = save_nifti_tissue_masks(phantom, tmpdir, prefix="test_brain")
        loaded = load_nifti_tissue_masks(
            paths["wm"], paths["gm"], paths["csf"], d_gray=0.01
        )

    assert np.array_equal(loaded.wm_mask, phantom.wm_mask)
    assert np.array_equal(loaded.gm_mask, phantom.gm_mask)
    assert np.array_equal(loaded.csf_mask, phantom.csf_mask)
    assert loaded.spacing == phantom.spacing
    assert np.allclose(loaded.D_cell, phantom.D_cell, rtol=0.0, atol=1e-15)

    # Harmonic mean across WM (0.05) and GM (0.01) interface must equal 2*0.05*0.01/0.06 = 1/60
    wm_gm_x = (phantom.wm_mask[:-1, :, :] & phantom.gm_mask[1:, :, :]) | (
        phantom.gm_mask[:-1, :, :] & phantom.wm_mask[1:, :, :]
    )
    expected_harm = 2.0 * 0.05 * 0.01 / (0.05 + 0.01)
    assert np.any(wm_gm_x)
    assert np.allclose(phantom.faces.Dx[1:-1, :, :][wm_gm_x], expected_harm, rtol=1e-14, atol=0.0)

    # Strict zero-flux across all CSF and exterior skull faces
    non_domain = ~phantom.domain_mask
    csf_or_skull_x = non_domain[:-1, :, :] | non_domain[1:, :, :]
    assert float(np.max(np.abs(phantom.faces.Dx[1:-1, :, :][csf_or_skull_x]))) == 0.0
    assert float(np.max(np.abs(phantom.faces.Dx[0, :, :]))) == 0.0
    assert float(np.max(np.abs(phantom.faces.Dx[-1, :, :]))) == 0.0
    return {"harmonic_wm_gm_mm2_day": expected_harm}


def test_therapy_operators_unit_invariants() -> dict[str, float]:
    """Verify exact LQ survival, 1.8-hour TMZ PK decay/time-step invariance, and D=0 ODE."""
    c = np.full((10, 10, 10), 1000.0, dtype=np.float64)

    # 1. LQ 2 Gy fraction: alpha=0.03, alpha/beta=10 => beta=0.003 => S = exp(-0.072)
    c_rt = apply_rt_fraction(c, dose_gy=2.0, alpha=0.03, alpha_beta=10.0)
    expected_s = math.exp(-0.03 * 2.0 - 0.003 * 4.0)
    assert np.allclose(c_rt, c * expected_s, rtol=1e-15, atol=0.0)

    # 2. TMZ 1.8-hour half-life: after dt = 1.8 / 24 days, C decays by exact factor 0.5
    _, c_half = step_tmz_pharmacokinetics(
        c, tmz_conc=0.0, dt=1.8 / 24.0, dose_mg_m2=75.0, gamma_tmz=0.25, half_life_hours=1.8
    )
    assert math.isclose(c_half, 0.5, rel_tol=1e-14)

    # Time-step invariance: 1 step of dt=1.0 day vs 10 substeps of dt=0.1 day
    c_1step, tmz_1step = step_tmz_pharmacokinetics(c, 0.0, 1.0, 150.0, 0.25)
    c_sub, tmz_sub = c.copy(), 0.0
    for k in range(10):
        c_sub, tmz_sub = step_tmz_pharmacokinetics(
            c_sub, tmz_sub, 0.1, 150.0 if k == 0 else 0.0, 0.25
        )
    assert math.isclose(tmz_1step, tmz_sub, rel_tol=1e-13)
    assert np.allclose(c_1step, c_sub, rtol=1e-13, atol=0.0)

    # 3. Pure logistic proliferation (D = 0) in solve_3d matches closed-form ODE
    wm = np.ones((12, 12, 12), dtype=bool)
    gm = np.zeros_like(wm)
    geom_d0 = build_brain_geometry(wm, gm, spacing=(2.0, 2.0, 2.0), d_gray=0.0, d_white=0.0)
    c0 = np.linspace(0.0, 0.8e5, wm.size, dtype=np.float64).reshape(wm.shape)
    res_ode = solve_3d(geom_d0, c0, Solver3DParams(rho=0.04, K=1.0e5, T=20.0, dt=0.5))
    pos = c0 > 0.0
    c_exact = np.zeros_like(c0)
    c_exact[pos] = 1.0e5 / (1.0 + ((1.0e5 - c0[pos]) / c0[pos]) * math.exp(-0.04 * 20.0))
    ode_rel_err = float(np.linalg.norm(res_ode.c_final - c_exact) / np.linalg.norm(c_exact))
    assert ode_rel_err < 1e-13, f"3D D=0 logistic ODE rel error {ode_rel_err:.3e} >= 1e-13"
    return {"lq_2gy_survival": expected_s, "tmz_half_life_conc": c_half, "d0_ode_rel_err": ode_rel_err}


def test_assertion_a_mass_conservation_and_zero_flux() -> dict[str, float]:
    """Assertion (a): Total tumor mass conserved within 1e-10 when rho=0 & therapy disabled."""
    # Test anisotropic spacing (1.5, 2.0, 2.5) mm to verify full 3D FV conservation
    geom = generate_spherical_brain_phantom(
        shape=(44, 40, 36),
        spacing=(1.5, 2.0, 2.5),
        r_csf=9.0,
        r_wm=23.0,
        r_gm=31.0,
        d_gray=0.02,
        d_white=0.10,
    )
    # Place asymmetric tumor seed intersecting both periventricular WM and cortical GM
    cx, cy, cz = 0.5 * 44 * 1.5, 0.5 * 40 * 2.0, 0.5 * 36 * 2.5
    c0_raw = _gaussian_seed_3d(geom, (cx + 15.0, cy - 6.0, cz + 4.0), sigma_mm=6.0, amplitude=1.0)
    # Normalize initial mass to 1.0 so absolute and relative conservation errors coincide
    m_raw = compute_3d_mass(c0_raw, geom.spacing)
    c0 = c0_raw / m_raw

    params = Solver3DParams(rho=0.0, K=1.0, T=40.0, dt=0.5)
    res = solve_3d(geom, c0, params=params, schedule=None)

    m0 = float(res.mass_history[0])
    max_abs_drift = float(np.max(np.abs(res.mass_history - m0)))
    rel_drift = max_abs_drift / m0
    csf_leak = float(np.max(np.abs(res.c_final[geom.csf_mask])))
    skull_leak = float(np.max(np.abs(res.c_final[~geom.domain_mask])))
    c_min = float(np.min(res.c_final))

    print(
        f"[Assertion (a) Mass Conservation] M(0)={m0:.12f}, max|M(t)-M(0)|={max_abs_drift:.3e}, "
        f"rel_drift={rel_drift:.3e}, CSF_leak={csf_leak:.1e}, skull_leak={skull_leak:.1e}"
    )

    assert max_abs_drift < 1.0e-10, f"Mass drift {max_abs_drift:.3e} exceeded 1e-10!"
    assert rel_drift < 1.0e-10, f"Relative mass drift {rel_drift:.3e} exceeded 1e-10!"
    assert csf_leak == 0.0, f"Non-zero CSF ventricular leakage: {csf_leak}"
    assert skull_leak == 0.0, f"Non-zero exterior skull leakage: {skull_leak}"
    assert c_min >= -1.0e-15, f"Negative density undershoot: {c_min}"
    return {"mass_abs_drift": max_abs_drift, "mass_rel_drift": rel_drift}


def _compact_seed_3d(
    geometry: BrainGeometry,
    center_mm: tuple[float, float, float],
    radius_mm: float,
    amplitude: float,
) -> np.ndarray:
    """Create a compact-support spherical tumor seed (zero tail outside `radius_mm`)."""
    nx, ny, nz = geometry.shape
    dx, dy, dz = geometry.spacing
    x = (np.arange(nx, dtype=np.float64) + 0.5) * dx
    y = (np.arange(ny, dtype=np.float64) + 0.5) * dy
    z = (np.arange(nz, dtype=np.float64) + 0.5) * dz
    xx, yy, zz = np.meshgrid(
        x - center_mm[0], y - center_mm[1], z - center_mm[2], indexing="ij"
    )
    r = np.sqrt(xx * xx + yy * yy + zz * zz)
    c0 = np.where(r <= radius_mm, amplitude * np.cos(0.5 * math.pi * np.minimum(r / radius_mm, 1.0)) ** 2, 0.0)
    c0[~geometry.domain_mask] = 0.0
    return c0


def test_assertion_b_anisotropic_wm_gm_elongation() -> dict[str, float]:
    """Assertion (b): Tumor near WM/GM interface elongates significantly farther into WM."""
    # 1. Planar 3D WM/GM interface: x < 48 mm is White Matter (D_w = 0.05 mm^2/day),
    #    x >= 48 mm is Gray Matter (D_g = 0.01 mm^2/day, D_w = 5 * D_g).
    #    Compact seed avoids infinite Gaussian tail in-situ amplification so measured
    #    front advance reflects true Fisher-KPP infiltration speed (~sqrt(D_w/D_g) = 2.24x).
    nx, ny, nz = 64, 48, 48
    dx = dy = dz = 1.5  # 96 x 72 x 72 mm
    wm_slab = np.zeros((nx, ny, nz), dtype=bool)
    gm_slab = np.zeros((nx, ny, nz), dtype=bool)
    wm_slab[4 : nx // 2, 4:-4, 4:-4] = True
    gm_slab[nx // 2 : nx - 4, 4:-4, 4:-4] = True
    geom_slab = build_brain_geometry(wm_slab, gm_slab, spacing=(dx, dy, dz), d_gray=0.01, d_white=0.05)

    x_int = (nx // 2) * dx  # Exact WM/GM interface at x = 48.0 mm
    y_mid, z_mid = 0.5 * ny * dy, 0.5 * nz * dz
    K = 1.0e5
    seed_radius_mm = 3.0
    c0_slab = _compact_seed_3d(geom_slab, (x_int, y_mid, z_mid), radius_mm=seed_radius_mm, amplitude=0.5 * K)

    res_slab = solve_3d(geom_slab, c0_slab, Solver3DParams(rho=0.03, K=K, T=150.0, dt=0.5))

    x_coords = (np.arange(nx, dtype=np.float64) + 0.5) * dx
    profile_x = res_slab.c_final[:, ny // 2, nz // 2]
    threshold = 0.01 * K
    infiltrated_x = x_coords[profile_x >= threshold]
    wm_reach_mm = float(x_int - np.min(infiltrated_x))
    gm_reach_mm = float(np.max(infiltrated_x) - x_int)
    elongation_ratio = wm_reach_mm / gm_reach_mm

    wm_mass = compute_3d_mass(np.where(geom_slab.wm_mask, res_slab.c_final, 0.0), geom_slab.spacing)
    gm_mass = compute_3d_mass(np.where(geom_slab.gm_mask, res_slab.c_final, 0.0), geom_slab.spacing)

    # 2. Curved 3D spherical brain phantom WM/GM interface (r_wm = 34 mm)
    phantom = generate_spherical_brain_phantom(
        shape=(64, 64, 64), spacing=(2.0, 2.0, 2.0), r_csf=10.0, r_wm=34.0, r_gm=58.0, d_gray=0.01, d_white=0.05
    )
    c_center = 64.0
    c0_sph = _compact_seed_3d(phantom, (c_center + 34.0, c_center, c_center), radius_mm=4.0, amplitude=0.5 * K)
    res_sph = solve_3d(phantom, c0_sph, Solver3DParams(rho=0.03, K=K, T=150.0, dt=0.5))
    xs_sph = (np.arange(64, dtype=np.float64) + 0.5) * 2.0
    prof_sph = res_sph.c_final[:, 32, 32]
    inf_sph = xs_sph[prof_sph >= threshold]
    sph_wm_reach = float((c_center + 34.0) - np.min(inf_sph))
    sph_gm_reach = float(np.max(inf_sph) - (c_center + 34.0))

    print(
        f"[Assertion (b) Anisotropy] Slab WM_reach={wm_reach_mm:.2f} mm vs GM_reach={gm_reach_mm:.2f} mm "
        f"(ratio={elongation_ratio:.2f}x, mass_ratio={wm_mass / gm_mass:.2f}x); "
        f"Spherical phantom WM_reach={sph_wm_reach:.2f} mm vs GM_reach={sph_gm_reach:.2f} mm"
    )

    assert wm_reach_mm > 1.5 * gm_reach_mm, (
        f"Expected pronounced WM elongation (>1.5x GM), got WM={wm_reach_mm:.2f} mm vs GM={gm_reach_mm:.2f} mm"
    )
    assert wm_mass > 1.4 * gm_mass, f"Expected higher infiltrated tumor mass in WM, got {wm_mass:.3e} vs {gm_mass:.3e}"
    assert sph_wm_reach > 1.4 * sph_gm_reach, (
        f"Expected spherical phantom inward WM elongation > 1.4x outward GM, got {sph_wm_reach:.2f} vs {sph_gm_reach:.2f}"
    )
    return {
        "wm_reach_mm": wm_reach_mm,
        "gm_reach_mm": gm_reach_mm,
        "wm_gm_elongation_ratio": elongation_ratio,
        "wm_gm_mass_ratio": wm_mass / gm_mass,
    }


def run_clinical_stupp_scenario_and_verify() -> tuple[Simulation3DResult, Simulation3DResult, BrainGeometry, tuple[int, int, int], dict[str, float]]:
    """Assertion (c): Surgical resection + Stupp protocol & day-180 recurrence margin."""
    geom = generate_spherical_brain_phantom(
        shape=(64, 64, 64),
        spacing=(2.0, 2.0, 2.0),
        r_csf=12.0,
        r_wm=42.0,
        r_gm=56.0,
        d_gray=0.012,
        d_white=0.060,  # 5x WM/GM ratio, faster clinical GBM infiltration
    )
    K = 1.0e5
    # Right periventricular-to-cortical lesion centered near WM/GM transition
    seed_mm = (64.0 + 26.0, 64.0 + 6.0, 64.0 + 4.0)
    lesion_ijk = (int(seed_mm[0] // 2.0), int(seed_mm[1] // 2.0), int(seed_mm[2] // 2.0))
    c0 = _gaussian_seed_3d(geom, seed_mm, sigma_mm=5.2, amplitude=0.62 * K)

    # Gross Total Resection removes T1Gd-enhancing core (c >= 0.16 * K) at day 30
    def enhancing_core_cavity(c_pre: np.ndarray, g: BrainGeometry) -> np.ndarray:
        return (c_pre >= 0.16 * K) & g.domain_mask

    schedule = generate_stupp_schedule(
        t_surg=30.0,
        rt_start_delay_days=14.0,  # RT + concurrent TMZ days 44..85
        n_rt_weeks=6,
        concurrent_tmz_dose_mg_m2=75.0,
        n_adjuvant_cycles=2,       # Adjuvant cycles days 114..118 (150 mg/m^2) & 142..146 (200 mg/m^2)
        t_max=180.0,
    )
    schedule["cavity_mask"] = enhancing_core_cavity

    params = Solver3DParams(
        rho=0.036,
        K=K,
        T=180.0,
        dt=0.5,
        rt_dose_gy=2.0,
        rt_alpha=0.035,
        rt_alpha_beta=10.0,
        tmz_gamma=0.22,
    )

    res_stupp = solve_3d(geom, c0, params=params, schedule=schedule)
    res_untreated = solve_3d(geom, c0, params=params, schedule=None)

    assert res_stupp.c_pre_surg is not None and res_stupp.c_post_surg is not None
    assert res_stupp.cavity_mask is not None
    cav = res_stupp.cavity_mask
    assert int(np.sum(cav)) >= 25, f"Surgical cavity too small ({int(np.sum(cav))} voxels)."

    m_pre = compute_3d_mass(res_stupp.c_pre_surg, geom.spacing)
    m_post = compute_3d_mass(res_stupp.c_post_surg, geom.spacing)
    step_end_rt = int(round(86.0 / res_stupp.dt))
    m_end_rt = float(res_stupp.mass_history[step_end_rt])
    m_day180_stupp = float(res_stupp.mass_history[-1])
    m_day180_untreated = float(res_untreated.mass_history[-1])

    # 2-voxel (~4 mm) perilesional margin shell outside cavity within brain parenchyma
    margin_shell = binary_dilation(cav, iterations=2) & (~cav) & res_stupp.geometry_final.domain_mask
    post_margin_max = float(np.max(res_stupp.c_post_surg[margin_shell]))
    day180_margin_max = float(np.max(res_stupp.c_final[margin_shell]))
    cavity_leak_post = float(np.max(np.abs(res_stupp.c_post_surg[cav])))
    cavity_leak_180 = float(np.max(np.abs(res_stupp.c_final[cav])))

    print(
        f"[Assertion (c) Resection + Stupp] M_pre={m_pre:.3e}, M_post={m_post:.3e}, "
        f"M_end_RT(d86)={m_end_rt:.3e}, M_d180_Stupp={m_day180_stupp:.3e} vs "
        f"M_d180_untreated={m_day180_untreated:.3e}; "
        f"post_margin_max/K={post_margin_max / K:.3f}, d180_margin_max/K={day180_margin_max / K:.3f}"
    )

    # Assertions for (c):
    # 1. Resection evacuates enhancing core and cavity remains strictly zero-flux through day 180
    assert cavity_leak_post == 0.0
    assert cavity_leak_180 == 0.0, f"Tumor leaked back into zero-flux cavity: {cavity_leak_180}"
    assert m_post < 0.45 * m_pre, f"Resection did not substantially debulk tumor: {m_post:.3e} vs {m_pre:.3e}"
    # 2. Stupp chemoradiation further reduces tumor burden below post-op residual and vs untreated
    assert m_end_rt < 0.50 * m_post, f"Stupp RT+TMZ failed to reduce residual tumor burden: {m_end_rt:.3e} vs {m_post:.3e}"
    assert m_day180_stupp < 0.15 * m_day180_untreated, "Stupp day-180 burden not substantially below untreated progression"
    # 3. Realistic microscopic sub-threshold residual (< 0.16 K) post-op that regrows at cavity margin by day 180
    assert 0.01 * K < post_margin_max < 0.16 * K, (
        f"Expected microscopic sub-enhancing residual (0.01K..0.16K) at cavity margin, got {post_margin_max / K:.4f}K"
    )
    assert day180_margin_max > post_margin_max, (
        f"Expected day-180 perilesional margin recurrence above post-op residual, got {day180_margin_max / K:.4f}K"
    )

    metrics = {
        "cavity_voxels": float(np.sum(cav)),
        "cavity_volume_mm3": float(np.sum(cav) * geom.voxel_volume),
        "mass_pre_surg_cells": m_pre,
        "mass_post_surg_cells": m_post,
        "mass_end_rt_day86_cells": m_end_rt,
        "mass_day180_stupp_cells": m_day180_stupp,
        "mass_day180_untreated_cells": m_day180_untreated,
        "post_op_margin_max_over_K": post_margin_max / K,
        "day180_margin_max_over_K": day180_margin_max / K,
    }
    return res_stupp, res_untreated, geom, lesion_ijk, metrics


def test_assertion_c_surgical_resection_and_stupp_chemoradiation() -> None:
    """Pytest wrapper for Assertion (c) clinical resection + Stupp chemoradiation check."""
    _ = run_clinical_stupp_scenario_and_verify()


def save_verification_figure(
    res_stupp: Simulation3DResult,
    res_untreated: Simulation3DResult,
    geom_init: BrainGeometry,
    lesion_ijk: tuple[int, int, int],
    output_path: str | Path,
) -> Path:
    """Render 300-DPI 3-panel (Pre-Op, Post-Resection, Day-180) Axial/Coronal/Sagittal figure."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    K = res_stupp.params.K
    assert res_stupp.c_pre_surg is not None and res_stupp.c_post_surg is not None
    cav = res_stupp.cavity_mask if res_stupp.cavity_mask is not None else np.zeros(geom_init.shape, dtype=bool)
    ix, iy, iz = lesion_ijk
    dx, dy, dz = geom_init.spacing
    nx, ny, nz = geom_init.shape
    fov_x, fov_y, fov_z = nx * dx, ny * dy, nz * dz

    # Anatomical label volume: 0=Skull/Exterior, 1=CSF, 2=GM, 3=WM, 4=Surgical Cavity
    anat_pre = np.zeros(geom_init.shape, dtype=np.int32)
    anat_pre[geom_init.csf_mask] = 1
    anat_pre[geom_init.gm_mask] = 2
    anat_pre[geom_init.wm_mask] = 3
    anat_post = anat_pre.copy()
    anat_post[cav] = 4

    anat_cmap = ListedColormap(["#0b0f19", "#1d3557", "#4a5568", "#8d99ae", "#0a2229"])
    base_inferno = plt.get_cmap("inferno")(np.linspace(0.12, 1.0, 256))
    base_inferno[:, 3] = np.clip(np.linspace(0.0, 1.0, 256) ** 0.55 * 0.96, 0.0, 0.96)
    base_inferno[0, 3] = 0.0
    tumor_cmap = ListedColormap(base_inferno)

    states = [
        ("Panel A: Pre-Op Growth (Day 30)", res_stupp.c_pre_surg / K, anat_pre, False),
        ("Panel B: Post-Resection Cavity (Day 30+)", res_stupp.c_post_surg / K, anat_post, True),
        ("Panel C: Day-180 Recurrence Margin", res_stupp.c_final / K, anat_post, True),
    ]
    row_specs = [
        ("Axial (z = {:.0f} mm)".format((iz + 0.5) * dz), lambda vol: vol[:, :, iz].T, [0.0, fov_x, 0.0, fov_y]),
        ("Coronal (y = {:.0f} mm)".format((iy + 0.5) * dy), lambda vol: vol[:, iy, :].T, [0.0, fov_x, 0.0, fov_z]),
        ("Sagittal (x = {:.0f} mm)".format((ix + 0.5) * dx), lambda vol: vol[ix, :, :].T, [0.0, fov_y, 0.0, fov_z]),
    ]

    fig = plt.figure(figsize=(14.5, 14.0), facecolor="#0b0f19")
    gs = GridSpec(
        4, 4, figure=fig,
        height_ratios=[1.0, 1.0, 1.0, 0.62],
        width_ratios=[1.0, 1.0, 1.0, 0.045],
        hspace=0.22, wspace=0.14,
    )

    fig.suptitle(
        "MoLab-BM-002 Verification: 3D Anisotropic Glioblastoma Resection & Stupp Chemoradiation",
        color="#f8fafc", fontsize=14, fontweight="bold", y=0.975,
    )

    last_im = None
    for row_idx, (plane_label, slicer, extent) in enumerate(row_specs):
        for col_idx, (col_title, c_norm, anat_vol, show_cav) in enumerate(states):
            ax = fig.add_subplot(gs[row_idx, col_idx])
            ax.set_facecolor("#0b0f19")

            anat_slice = slicer(anat_vol)
            c_slice = slicer(c_norm)
            cav_slice = slicer(cav.astype(np.float64))

            ax.imshow(
                anat_slice, origin="lower", extent=extent,
                cmap=anat_cmap, vmin=0, vmax=4, interpolation="nearest",
            )
            last_im = ax.imshow(
                c_slice, origin="lower", extent=extent,
                cmap=tumor_cmap, vmin=0.0, vmax=0.65, interpolation="bilinear",
            )

            # T2/FLAIR microscopic infiltration contour (0.02 K) & T1Gd enhancing contour (0.16 K)
            if float(np.max(c_slice)) >= 0.02:
                ax.contour(
                    c_slice, levels=[0.02], extent=extent, origin="lower",
                    colors=["#38bdf8"], linewidths=0.9, linestyles="--",
                )
            if float(np.max(c_slice)) >= 0.16:
                ax.contour(
                    c_slice, levels=[0.16], extent=extent, origin="lower",
                    colors=["#fde047"], linewidths=1.1,
                )
            if show_cav and float(np.max(cav_slice)) > 0.5:
                ax.contour(
                    cav_slice, levels=[0.5], extent=extent, origin="lower",
                    colors=["#2dd4bf"], linewidths=1.35,
                )

            if row_idx == 0:
                ax.set_title(col_title, color="#f1f5f9", fontsize=11, fontweight="bold", pad=8)
            if col_idx == 0:
                ax.set_ylabel(plane_label, color="#e2e8f0", fontsize=10, fontweight="bold")
            ax.tick_params(colors="#94a3b8", labelsize=8)
            for spine in ax.spines.values():
                spine.set_edgecolor("#334155")

    cax = fig.add_subplot(gs[0:3, 3])
    cbar = fig.colorbar(last_im, cax=cax)
    cbar.set_label("Normalized Tumor Cell Density  c(x, t) / K", color="#e2e8f0", fontsize=10)
    cbar.ax.yaxis.set_tick_params(color="#94a3b8", labelcolor="#cbd5e1", labelsize=8.5)

    # Bottom row: Total tumor cell burden timeline M(t) across 180-day Stupp protocol
    ax_ts = fig.add_subplot(gs[3, 0:3])
    ax_ts.set_facecolor("#111827")
    ax_ts.plot(
        res_untreated.t_history, res_untreated.mass_history / 1e8,
        color="#f87171", linestyle="--", linewidth=1.8, label="Untreated Progression (No Surgery / No RT-TMZ)",
    )
    ax_ts.plot(
        res_stupp.t_history, res_stupp.mass_history / 1e8,
        color="#38bdf8", linewidth=2.3, label="Gross Total Resection (d30) + Stupp RT (60 Gy) + Concurrent/Adjuvant TMZ",
    )
    ax_ts.axvline(30.0, color="#2dd4bf", linestyle=":", linewidth=1.4, label="Surgical Resection (t = 30 d)")
    ax_ts.axvspan(44.0, 86.0, color="#fbbf24", alpha=0.16, label="Concurrent RT (30x2 Gy) + Daily TMZ (75 mg/m²)")
    ax_ts.axvspan(114.0, 119.0, color="#a78bfa", alpha=0.22, label="Adjuvant TMZ Cycles (150-200 mg/m², d1-5 q28d)")
    ax_ts.axvspan(142.0, 147.0, color="#a78bfa", alpha=0.22)
    ax_ts.set_xlim(0.0, 180.0)
    ax_ts.set_yscale("log")
    ax_ts.set_xlabel("Time [days]", color="#e2e8f0", fontsize=10)
    ax_ts.set_ylabel("Total Tumor Cells [x 10⁸]", color="#e2e8f0", fontsize=10)
    ax_ts.set_title(
        "Contours: Cyan = Zero-Flux Cavity Wall | Dashed Blue = Microscopic Infiltration (0.02 K) | Yellow = Enhancing Rim (0.16 K)",
        color="#cbd5e1", fontsize=9.2, pad=6,
    )
    ax_ts.grid(True, which="both", color="#1f2937", linestyle="-", linewidth=0.6)
    ax_ts.tick_params(colors="#94a3b8", labelsize=8.5)
    for spine in ax_ts.spines.values():
        spine.set_edgecolor("#334155")
    ax_ts.legend(loc="upper left", fontsize=8.2, facecolor="#0f172a", edgecolor="#334155", labelcolor="#f1f5f9", ncol=2)

    fig.savefig(str(out_file), dpi=300, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_file


def main() -> None:
    """Execute all MoLab-BM-002 verification checks and save `results/bm002_verification.png`."""
    print("=" * 78)
    print("MoLab-BM-002: 3D Reaction-Diffusion-Therapy Benchmark Verification Suite")
    print("=" * 78)

    geom_metrics = test_nifti_io_and_harmonic_diffusivities()
    print("[PASS] NIfTI (.nii.gz) I/O, D_white = 5 * D_gray, and zero-flux CSF/skull faces verified.")

    ops_metrics = test_therapy_operators_unit_invariants()
    print("[PASS] LQ radiotherapy, 1.8h TMZ pharmacokinetics, and 3D D=0 logistic ODE verified.")

    mass_metrics = test_assertion_a_mass_conservation_and_zero_flux()
    print("[PASS] Assertion (a): 3D mass conservation (< 1e-10) under rho=0 & zero-flux BCs verified.")

    aniso_metrics = test_assertion_b_anisotropic_wm_gm_elongation()
    print("[PASS] Assertion (b): Anisotropic elongation into White Matter vs Gray Matter verified.")

    res_stupp, res_untreated, geom, lesion_ijk, clinical_metrics = run_clinical_stupp_scenario_and_verify()
    print("[PASS] Assertion (c): Resection + Stupp chemoradiation & perilesional margin verified.")

    fig_path = PROJECT_ROOT / "results" / "bm002_verification.png"
    save_verification_figure(res_stupp, res_untreated, geom, lesion_ijk, fig_path)
    assert fig_path.exists() and fig_path.stat().st_size > 50_000
    print(f"[PASS] Saved 300-DPI 3-panel multi-planar figure -> {fig_path}")

    summary: dict[str, Any] = {
        "benchmark": "MoLab-BM-002",
        "status": "PASSED",
        "geometry_checks": geom_metrics,
        "therapy_operator_checks": ops_metrics,
        "assertion_a_mass_conservation": mass_metrics,
        "assertion_b_anisotropy": aniso_metrics,
        "assertion_c_clinical_stupp": clinical_metrics,
        "figure_path": str(fig_path.relative_to(PROJECT_ROOT)),
    }
    log_file = PROJECT_ROOT / "results" / "bm002_verification_summary.json"
    log_file.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[PASS] Saved verification metrics -> {log_file}")
    print("=" * 78)
    print("ALL MOLAB-BM-002 ASSERTIONS PASSED SUCCESSFULLY.")
    print("=" * 78)


if __name__ == "__main__":
    main()
