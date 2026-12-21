"""Patient-Specific Invasion-Proliferation Fitting via Optuna Bayesian Optimization.

Wraps `bm002_3d_therapy.solver_3d` inside an `optuna` Tree-structured Parzen Estimator
(TPE) optimizer to infer patient-specific `(D_white, rho)` from longitudinal MRI:
    - Initializes 3D cell density c(x, y, z, t_0) from post-op baseline residual
      `enhancing_tumor` (T1Gd) and `edema_infiltration` (T2-FLAIR) masks.
    - Simulates forward to `t_followup_days` under the patient's recorded RT/TMZ
      schedule with `D_gray = 0.2 * D_white` (or constant isotropic D in baseline mode).
    - Maximizes composite Dice Similarity Coefficient combining T1Gd enhancing margin
      (`c > 0.80 * K`) and T2-FLAIR infiltration margin (`c > 0.16 * K`).
    - Supports multi-patient parallel optimization via `ProcessPoolExecutor`.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sys
import time
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import optuna
from scipy.ndimage import binary_erosion, distance_transform_edt
import SimpleITK as sitk

from bm002_3d_therapy.geometry import BrainGeometry, build_brain_geometry
from bm002_3d_therapy.solver_3d import Solver3DParams, solve_3d
from bm003_mri_benchmark.preprocess_cohort import (
    DEFAULT_PREPROCESSED_DIR,
    initialize_postop_density_from_masks,
    sitk_to_arr_xyz,
)

optuna.logging.set_verbosity(optuna.logging.WARNING)

T1GD_THRESHOLD_FRAC: float = 0.80
FLAIR_THRESHOLD_FRAC: float = 0.16
CARRYING_CAPACITY_K: float = 1.0e5


@dataclass
class PatientFitResult:
    """Fitted biophysical parameters and spatial recurrence accuracy metrics."""

    patient_id: str
    model_name: str
    fitted_d_white: float
    fitted_d_gray: float
    fitted_rho: float
    d_over_rho_mm2: float
    t1gd_dice: float
    flair_dice: float
    composite_dice: float
    t1gd_hd95_mm: float
    flair_hd95_mm: float
    n_trials: int
    runtime_seconds: float


def compute_dice(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    """Compute binary 3D Dice Similarity Coefficient `2|P & G| / (|P| + |G|)`."""
    p = np.asarray(pred_mask, dtype=bool)
    g = np.asarray(gt_mask, dtype=bool)
    p_sum = int(np.sum(p))
    g_sum = int(np.sum(g))
    if p_sum == 0 and g_sum == 0:
        return 1.0
    if p_sum == 0 or g_sum == 0:
        return 0.0
    inter = int(np.sum(p & g))
    return float((2.0 * inter) / (p_sum + g_sum))


def compute_hd95_mm(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    spacing: tuple[float, float, float] = (2.0, 2.0, 2.0),
) -> float:
    """Compute 95th-percentile symmetric surface Hausdorff Distance [mm]."""
    p = np.asarray(pred_mask, dtype=bool)
    g = np.asarray(gt_mask, dtype=bool)
    if not np.any(p) and not np.any(g):
        return 0.0
    if not np.any(p) or not np.any(g):
        # Penalize empty prediction or ground truth by maximum physical grid diagonal
        diag = float(np.linalg.norm(np.array(p.shape, dtype=np.float64) * np.array(spacing)))
        return diag

    p_surf = p & (~binary_erosion(p, iterations=1, border_value=0))
    g_surf = g & (~binary_erosion(g, iterations=1, border_value=0))
    if not np.any(p_surf):
        p_surf = p
    if not np.any(g_surf):
        g_surf = g

    dt_to_g = distance_transform_edt(~g_surf, sampling=spacing)
    dt_to_p = distance_transform_edt(~p_surf, sampling=spacing)
    d_pg = dt_to_g[p_surf]
    d_gp = dt_to_p[g_surf]
    all_dists = np.concatenate([d_pg, d_gp])
    return float(np.percentile(all_dists, 95.0))


def load_preprocessed_patient(patient_dir: str | Path) -> dict[str, Any]:
    """Load preprocessed 2.0 mm NIfTI masks, MRI volumes, and clinical schedule."""
    pdir = Path(patient_dir)
    meta = json.loads((pdir / "patient_metadata.json").read_text(encoding="utf-8"))
    spacing_list = meta.get("spacing_mm", [2.0, 2.0, 2.0])
    spacing = (float(spacing_list[0]), float(spacing_list[1]), float(spacing_list[2]))

    def _read_mask(fname: str) -> np.ndarray:
        return sitk_to_arr_xyz(sitk.ReadImage(str(pdir / fname))) > 0.5

    return {
        "patient_id": str(meta["patient_id"]),
        "patient_dir": pdir,
        "metadata": meta,
        "spacing": spacing,
        "wm_mask": _read_mask("wm.nii.gz"),
        "gm_mask": _read_mask("gm.nii.gz"),
        "csf_mask": _read_mask("csf.nii.gz"),
        "cavity_mask": _read_mask("resection_cavity.nii.gz"),
        "baseline_enh": _read_mask("baseline_enhancing_tumor.nii.gz"),
        "baseline_ede": _read_mask("baseline_edema_infiltration.nii.gz"),
        "followup_enh": _read_mask("followup_enhancing_tumor.nii.gz"),
        "followup_ede": _read_mask("followup_edema_infiltration.nii.gz"),
        "baseline_t1gd": sitk_to_arr_xyz(sitk.ReadImage(str(pdir / "baseline_t1gd.nii.gz"))),
        "followup_t1gd": sitk_to_arr_xyz(sitk.ReadImage(str(pdir / "followup_t1gd.nii.gz"))),
        "followup_flair": sitk_to_arr_xyz(sitk.ReadImage(str(pdir / "followup_flair.nii.gz"))),
    }


def simulate_patient_forward(
    pdata: dict[str, Any],
    d_white: float,
    rho: float,
    *,
    isotropic_baseline: bool = False,
    dt: float = 1.0,
) -> np.ndarray:
    """Run forward 3D PDE simulation from baseline post-op masks to `t_followup_days`."""
    meta = pdata["metadata"]
    spacing: tuple[float, float, float] = pdata["spacing"]
    cavity_mask: np.ndarray = pdata["cavity_mask"]
    K = CARRYING_CAPACITY_K

    if isotropic_baseline:
        # BM-001 equivalent: homogeneous constant-diffusion Fisher-KPP across cranial brain hull
        # (no WM/GM diffusivity contrast, no internal CSF barrier, no Stupp therapy operators)
        brain_hull = (pdata["wm_mask"] | pdata["gm_mask"] | pdata["csf_mask"]) & (~cavity_mask)
        geom: BrainGeometry = build_brain_geometry(
            wm_mask=brain_hull,
            gm_mask=np.zeros_like(brain_hull),
            csf_mask=np.zeros_like(brain_hull),
            spacing=spacing,
            d_gray=float(d_white),
            d_white=float(d_white),
        )
        schedule = None
    else:
        geom = build_brain_geometry(
            wm_mask=pdata["wm_mask"],
            gm_mask=pdata["gm_mask"],
            csf_mask=pdata["csf_mask"],
            spacing=spacing,
            d_gray=0.2 * float(d_white),
            d_white=float(d_white),
        )
        geom.update_cavity(cavity_mask)
        raw_tmz = meta.get("tmz_days", {})
        tmz_clean = (
            {float(k): float(v) for k, v in raw_tmz.items()}
            if isinstance(raw_tmz, dict)
            else raw_tmz
        )
        schedule = {
            "t_surg": None,
            "rt_days": [float(d) for d in meta.get("rt_days", [])],
            "tmz_days": tmz_clean,
        }

    c0 = initialize_postop_density_from_masks(
        pdata["baseline_enh"],
        pdata["baseline_ede"],
        cavity_mask,
        geom.domain_mask,
        spacing=spacing,
        K=K,
    )

    params = Solver3DParams(
        rho=float(rho),
        K=K,
        T=float(meta["t_followup_days"]),
        dt=float(dt),
        rt_dose_gy=float(meta.get("rt_dose_gy", 2.0)),
        rt_alpha=float(meta.get("rt_alpha", 0.016)),
        rt_alpha_beta=float(meta.get("rt_alpha_beta", 10.0)),
        tmz_gamma=float(meta.get("tmz_gamma", 0.06)),
    )
    res = solve_3d(geom, c0, params=params, schedule=schedule)
    return res.c_final


def fit_single_patient(
    patient_dir: str | Path,
    *,
    n_trials: int = 24,
    isotropic_baseline: bool = False,
    dt: float = 1.0,
    seed: int = 42,
    save_prediction: bool = True,
) -> tuple[PatientFitResult, np.ndarray]:
    """Optimize `(D_white, rho)` via Optuna TPE maximizing composite T1Gd + FLAIR Dice."""
    t0 = time.perf_counter()
    pdata = load_preprocessed_patient(patient_dir)
    pid = pdata["patient_id"]
    gt_enh: np.ndarray = pdata["followup_enh"]
    gt_ede: np.ndarray = pdata["followup_ede"]
    cav: np.ndarray = pdata["cavity_mask"]
    spacing: tuple[float, float, float] = pdata["spacing"]
    K = CARRYING_CAPACITY_K

    model_name = "BM001_Isotropic_Baseline" if isotropic_baseline else "BM002_Heterogeneous_Therapy"

    def objective(trial: optuna.Trial) -> float:
        d_w = trial.suggest_float("D_white", 0.008, 0.25, log=True)
        rho_val = (
            trial.suggest_float("rho", 0.002, 0.065)
            if isotropic_baseline
            else trial.suggest_float("rho", 0.020, 0.095)
        )
        c_pred = simulate_patient_forward(
            pdata, d_w, rho_val, isotropic_baseline=isotropic_baseline, dt=dt
        )
        pred_enh = (c_pred > T1GD_THRESHOLD_FRAC * K) & (~cav)
        pred_ede = (c_pred > FLAIR_THRESHOLD_FRAC * K) & (~cav)

        d_t1 = compute_dice(pred_enh, gt_enh)
        d_fl = compute_dice(pred_ede, gt_ede)
        comp = 0.5 * d_t1 + 0.5 * d_fl

        # Smooth tie-breaker (< 1e-4) guides early TPE trials if hard threshold is uncrossed
        peak_ratio = min(float(np.max(c_pred)) / (T1GD_THRESHOLD_FRAC * K), 1.0)
        return comp + 1.0e-4 * peak_ratio

    sampler = optuna.samplers.TPESampler(seed=int(seed), n_startup_trials=min(8, max(4, n_trials // 3)))
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=int(n_trials), show_progress_bar=False)

    best_dw = float(study.best_params["D_white"])
    best_rho = float(study.best_params["rho"])
    best_dg = best_dw if isotropic_baseline else 0.2 * best_dw

    c_best = simulate_patient_forward(
        pdata, best_dw, best_rho, isotropic_baseline=isotropic_baseline, dt=dt
    )
    pred_enh = (c_best > T1GD_THRESHOLD_FRAC * K) & (~cav)
    pred_ede = (c_best > FLAIR_THRESHOLD_FRAC * K) & (~cav)

    dsc_t1 = compute_dice(pred_enh, gt_enh)
    dsc_fl = compute_dice(pred_ede, gt_ede)
    hd95_t1 = compute_hd95_mm(pred_enh, gt_enh, spacing=spacing)
    hd95_fl = compute_hd95_mm(pred_ede, gt_ede, spacing=spacing)

    fit_res = PatientFitResult(
        patient_id=pid,
        model_name=model_name,
        fitted_d_white=best_dw,
        fitted_d_gray=best_dg,
        fitted_rho=best_rho,
        d_over_rho_mm2=best_dw / best_rho if best_rho > 0.0 else float("inf"),
        t1gd_dice=dsc_t1,
        flair_dice=dsc_fl,
        composite_dice=0.5 * (dsc_t1 + dsc_fl),
        t1gd_hd95_mm=hd95_t1,
        flair_hd95_mm=hd95_fl,
        n_trials=int(n_trials),
        runtime_seconds=time.perf_counter() - t0,
    )

    if save_prediction:
        pdir = Path(patient_dir)
        tag = "bm001_iso" if isotropic_baseline else "bm002_het"
        np.savez_compressed(pdir / f"fit_{tag}.npz", c_pred=c_best.astype(np.float32))
        (pdir / f"fit_{tag}.json").write_text(
            json.dumps(asdict(fit_res), indent=2) + "\n", encoding="utf-8"
        )

    return fit_res, c_best


def _fit_worker_entry(args: tuple[str, int, bool, float, int]) -> PatientFitResult:
    """Top-level picklable worker entry for `ProcessPoolExecutor` on Windows/POSIX."""
    pdir_str, n_trials, iso_flag, dt_val, seed_val = args
    fit_res, _ = fit_single_patient(
        pdir_str,
        n_trials=n_trials,
        isotropic_baseline=iso_flag,
        dt=dt_val,
        seed=seed_val,
        save_prediction=True,
    )
    return fit_res


def fit_cohort_parallel(
    patient_dirs: list[Path],
    *,
    n_trials: int = 24,
    isotropic_baseline: bool = False,
    dt: float = 1.0,
    max_workers: int | None = None,
    seed: int = 42,
) -> list[PatientFitResult]:
    """Fit all patients in `patient_dirs` concurrently using `ProcessPoolExecutor`."""
    if not patient_dirs:
        return []
    tasks = [
        (str(pdir), int(n_trials), bool(isotropic_baseline), float(dt), int(seed + idx))
        for idx, pdir in enumerate(patient_dirs)
    ]
    workers = min(len(tasks), max_workers or 3)
    if workers <= 1:
        return [_fit_worker_entry(t) for t in tasks]

    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(_fit_worker_entry, tasks))
    return results


def main() -> None:
    """CLI entry point for Optuna Bayesian patient parameter fitting."""
    parser = argparse.ArgumentParser(
        description="MoLab-BM-003 Bayesian Patient Parameter Estimator (Optuna TPE)"
    )
    parser.add_argument("--preprocessed-dir", type=Path, default=DEFAULT_PREPROCESSED_DIR)
    parser.add_argument("--n-trials", type=int, default=24)
    parser.add_argument("--max-workers", type=int, default=3)
    parser.add_argument("--isotropic-baseline", action="store_true")
    args = parser.parse_args()

    pdirs = sorted(d for d in args.preprocessed_dir.iterdir() if d.is_dir() and (d / "patient_metadata.json").exists())
    results = fit_cohort_parallel(
        pdirs,
        n_trials=args.n_trials,
        isotropic_baseline=args.isotropic_baseline,
        max_workers=args.max_workers,
    )
    for r in results:
        print(
            f"[Fit {r.model_name}] {r.patient_id}: D_w={r.fitted_d_white:.4f} mm^2/d, "
            f"rho={r.fitted_rho:.4f} /d, T1Gd_Dice={r.t1gd_dice:.3f}, FLAIR_Dice={r.flair_dice:.3f}, "
            f"FLAIR_HD95={r.flair_hd95_mm:.2f} mm ({r.runtime_seconds:.1f}s)"
        )


if __name__ == "__main__":
    main()
