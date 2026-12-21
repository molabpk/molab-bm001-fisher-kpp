"""Longitudinal GBM Cohort Ingestion, SimpleITK Rigid Registration & 2 mm Resampling.

Ingests longitudinal MRI studies from `data/public_mri/` (supporting LUMIERE,
UPenn-GBM, and UCSF-PDGM naming conventions) and `data/local_mri_anon/`:
    1. Rigidly registers follow-up `T1Gd`, `T2-FLAIR`, and tumor segmentation masks
       onto the patient's baseline post-op `T1Gd` physical space via `SimpleITK`
       (`VersorRigid3DTransform` + Mattes Mutual Information).
    2. Resamples all registered volumes onto a uniform isotropic `2.0 x 2.0 x 2.0 mm`
       Finite-Volume solver grid (`sitkLinear` for MRI intensities, `sitkNearestNeighbor`
       for discrete masks).
    3. Extracts standardized binary 3D NIfTI masks for `resection_cavity`,
       `enhancing_tumor` (T1Gd), `edema_infiltration` (T2-FLAIR), and brain tissue
       compartments (`WM`, `GM`, `CSF`), plus `patient_metadata.json`.
    4. Provides `--generate-mock-cohort` to synthesize 3 realistic longitudinal GBM
       cases (post-op baseline + 90-day follow-up across LUMIERE, UPenn-GBM, and
       UCSF-PDGM naming schemas) for immediate end-to-end benchmarking.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt, gaussian_filter
import SimpleITK as sitk

from bm002_3d_therapy.geometry import BrainGeometry, build_brain_geometry
from bm002_3d_therapy.solver_3d import Solver3DParams, solve_3d

DEFAULT_PUBLIC_DIR = PROJECT_ROOT / "data" / "public_mri"
DEFAULT_LOCAL_DIR = PROJECT_ROOT / "data" / "local_mri_anon"
DEFAULT_PREPROCESSED_DIR = PROJECT_ROOT / "data" / "preprocessed"
TARGET_SPACING_MM: tuple[float, float, float] = (2.0, 2.0, 2.0)

# Standard multi-class tumor segmentation label conventions:
# 1 = Resection Cavity / Necrotic Core, 2 = T2-FLAIR Edema/Infiltration, 4 (or 3) = T1Gd Enhancing Tumor
LABEL_CAVITY: int = 1
LABEL_EDEMA: int = 2
LABEL_ENHANCING: int = 4


def arr_xyz_to_sitk(
    arr_xyz: np.ndarray,
    spacing_xyz: tuple[float, float, float] = TARGET_SPACING_MM,
    origin_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0),
    dtype: Any = np.float32,
) -> sitk.Image:
    """Convert an `(nx, ny, nz)` NumPy array into a physical `SimpleITK.Image`."""
    arr_zyx = np.transpose(np.asarray(arr_xyz, dtype=dtype), (2, 1, 0)).copy()
    img = sitk.GetImageFromArray(arr_zyx)
    img.SetSpacing((float(spacing_xyz[0]), float(spacing_xyz[1]), float(spacing_xyz[2])))
    img.SetOrigin((float(origin_xyz[0]), float(origin_xyz[1]), float(origin_xyz[2])))
    return img


def sitk_to_arr_xyz(img: sitk.Image, dtype: Any = np.float64) -> np.ndarray:
    """Extract an `(nx, ny, nz)` NumPy array from a `SimpleITK.Image`."""
    return np.transpose(sitk.GetArrayFromImage(img), (2, 1, 0)).astype(dtype, copy=True)


def build_isotropic_reference_grid(
    fixed_img: sitk.Image,
    target_spacing: tuple[float, float, float] = TARGET_SPACING_MM,
) -> sitk.Image:
    """Construct an isotropic `2.0 x 2.0 x 2.0 mm` reference grid spanning `fixed_img`."""
    orig_size = fixed_img.GetSize()
    orig_spacing = fixed_img.GetSpacing()
    new_size = [
        max(8, int(round(orig_size[i] * orig_spacing[i] / target_spacing[i])))
        for i in range(3)
    ]
    ref = sitk.Image(new_size, sitk.sitkFloat32)
    ref.SetOrigin(fixed_img.GetOrigin())
    ref.SetDirection(fixed_img.GetDirection())
    ref.SetSpacing(target_spacing)
    return ref


def resample_to_reference(
    img: sitk.Image,
    reference_grid: sitk.Image,
    *,
    transform: sitk.Transform | None = None,
    is_label: bool = False,
) -> sitk.Image:
    """Resample `img` onto `reference_grid` using linear (MRI) or nearest-neighbor (mask)."""
    tx = sitk.Transform(3, sitk.sitkIdentity) if transform is None else transform
    interp = sitk.sitkNearestNeighbor if is_label else sitk.sitkLinear
    out_pixel = sitk.sitkUInt8 if is_label else sitk.sitkFloat32
    return sitk.Resample(img, reference_grid, tx, interp, 0.0, out_pixel)


def rigid_register_followup_to_baseline(
    fixed_baseline_t1gd: sitk.Image,
    moving_followup_t1gd: sitk.Image,
) -> sitk.Transform:
    """Compute 3D 6-DOF rigid registration (`VersorRigid3DTransform`) onto baseline T1Gd."""
    fixed_f = sitk.Cast(fixed_baseline_t1gd, sitk.sitkFloat32)
    moving_f = sitk.Cast(moving_followup_t1gd, sitk.sitkFloat32)

    init_tx = sitk.CenteredTransformInitializer(
        fixed_f,
        moving_f,
        sitk.VersorRigid3DTransform(),
        sitk.CenteredTransformInitializerFilter.MOMENTS,
    )

    reg = sitk.ImageRegistrationMethod()
    reg.SetMetricAsMattesMutualInformation(numberOfHistogramBins=32)
    reg.SetMetricSamplingStrategy(reg.REGULAR)
    reg.SetMetricSamplingPercentage(0.25, seed=42)
    reg.SetInterpolator(sitk.sitkLinear)
    reg.SetOptimizerAsRegularStepGradientDescent(
        learningRate=1.0,
        minStep=1.0e-4,
        numberOfIterations=120,
        gradientMagnitudeTolerance=1.0e-6,
    )
    reg.SetOptimizerScalesFromPhysicalShift()
    reg.SetShrinkFactorsPerLevel(shrinkFactors=[4, 2, 1])
    reg.SetSmoothingSigmasPerLevel(smoothingSigmas=[2.0, 1.0, 0.0])
    reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    reg.SetInitialTransform(init_tx, inPlace=False)

    final_tx = reg.Execute(fixed_f, moving_f)
    return final_tx


def initialize_postop_density_from_masks(
    enhancing_mask: np.ndarray,
    edema_mask: np.ndarray,
    cavity_mask: np.ndarray,
    domain_mask: np.ndarray,
    spacing: tuple[float, float, float] = TARGET_SPACING_MM,
    K: float = 1.0e5,
) -> np.ndarray:
    """Reconstruct smooth 3D initial cell density c(x, t_0) from post-op MRI masks.

    Follows Swanson/Rockne visibility thresholds:
        - `resection_cavity` & non-parenchyma: c = 0.0
        - `enhancing_tumor` (T1Gd):            0.80 * K <= c <= 0.92 * K
        - `edema_infiltration` (T2-FLAIR):     0.16 * K <= c <  0.80 * K
        - Sub-threshold perilesional tail:     c = 0.16 * K * exp(-d_mm / 3.5)
    """
    enh = np.asarray(enhancing_mask, dtype=bool) & domain_mask & (~cavity_mask)
    ede = (np.asarray(edema_mask, dtype=bool) | enh) & domain_mask & (~cavity_mask)

    c0 = np.zeros(domain_mask.shape, dtype=np.float64)
    if not np.any(ede):
        return c0

    # Smooth sub-threshold infiltrative tail outside visible FLAIR edema
    dist_outside_ede = distance_transform_edt(~ede, sampling=spacing)
    tail_zone = (~ede) & domain_mask & (~cavity_mask) & (dist_outside_ede <= 10.0)
    c0[tail_zone] = 0.16 * K * np.exp(-dist_outside_ede[tail_zone] / 3.0)

    # Inside FLAIR edema (0.16 K at outer FLAIR margin -> 0.80 K at enhancing/cavity core)
    core_seed = enh if np.any(enh) else (binary_dilation(cavity_mask, iterations=1) & ede)
    dist_to_outer = distance_transform_edt(ede, sampling=spacing)
    dist_to_core = distance_transform_edt(~core_seed, sampling=spacing) if np.any(core_seed) else np.zeros_like(dist_to_outer)

    ede_only = ede & (~enh)
    if np.any(ede_only):
        denom = np.maximum(dist_to_outer[ede_only] + dist_to_core[ede_only], 1.0e-6)
        frac = np.clip(dist_to_outer[ede_only] / denom, 0.0, 1.0)
        # Exponential log-linear profile between 0.16*K and 0.80*K
        c0[ede_only] = 0.16 * K * np.power(0.80 / 0.16, frac)

    if np.any(enh):
        dist_in_enh = distance_transform_edt(enh, sampling=spacing)
        max_d = max(float(np.max(dist_in_enh)), 2.0)
        c0[enh] = K * (0.80 + 0.12 * np.clip(dist_in_enh[enh] / max_d, 0.0, 1.0))

    c0[~domain_mask] = 0.0
    c0[cavity_mask] = 0.0
    return c0


def _segment_brain_compartments_from_mri(
    t1gd_xyz: np.ndarray,
    flair_xyz: np.ndarray,
    cavity_mask: np.ndarray,
    lesion_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Derive 3D (WM, GM, CSF) masks from skull-stripped baseline T1Gd & FLAIR intensities."""
    brain_fg = (t1gd_xyz > np.percentile(t1gd_xyz[t1gd_xyz > 0], 5.0)) if np.any(t1gd_xyz > 0) else np.zeros_like(cavity_mask)
    healthy = brain_fg & (~cavity_mask) & (~lesion_mask)
    if not np.any(healthy):
        wm = brain_fg & (~cavity_mask)
        return wm, np.zeros_like(wm), np.zeros_like(wm)

    # CSF is dark on both T1Gd and FLAIR
    t1_vals = t1gd_xyz[healthy]
    fl_vals = flair_xyz[healthy]
    csf_thr_t1 = float(np.percentile(t1_vals, 14.0))
    csf_thr_fl = float(np.percentile(fl_vals, 18.0))
    csf_mask = brain_fg & (~cavity_mask) & (~lesion_mask) & (t1gd_xyz <= csf_thr_t1) & (flair_xyz <= csf_thr_fl)

    parenchyma = brain_fg & (~csf_mask)
    healthy_par = parenchyma & (~cavity_mask) & (~lesion_mask)
    wm_thr = float(np.percentile(t1gd_xyz[healthy_par], 42.0)) if np.any(healthy_par) else 0.5
    # Smooth T1 intensity slightly to infer underlying WM/GM inside lesion halo cleanly
    t1_smooth = gaussian_filter(t1gd_xyz, sigma=1.2)
    wm_mask = parenchyma & (t1_smooth >= wm_thr)
    gm_mask = parenchyma & (~wm_mask)
    return wm_mask, gm_mask, csf_mask


def _match_file_by_patterns(folder: Path, patterns: tuple[str, ...]) -> Path | None:
    """Find first `.nii` or `.nii.gz` file in `folder` matching any case-insensitive substring."""
    niftis = sorted(
        p for p in folder.iterdir()
        if p.is_file() and (p.name.endswith(".nii.gz") or p.name.endswith(".nii"))
    )
    for pat in patterns:
        for f in niftis:
            stem_low = f.name.lower()
            if pat in stem_low:
                return f
    return None


def _parse_timepoint_days(name: str, default_days: float) -> float:
    """Extract relative follow-up days from folder/file naming (`day_090`, `week-013`, etc.)."""
    low = name.lower()
    m_day = re.search(r"day[_-]?(\d+)", low)
    if m_day:
        return float(int(m_day.group(1)))
    m_wk = re.search(r"week[_-]?(\d+)", low)
    if m_wk:
        return float(int(m_wk.group(1)) * 7)
    return default_days


def discover_patient_studies(
    roots: list[Path],
) -> list[dict[str, Any]]:
    """Discover longitudinal patient folders across LUMIERE, UPenn-GBM, UCSF-PDGM, and local layouts."""
    discovered: list[dict[str, Any]] = []
    for root in roots:
        if not root.exists():
            continue
        for pdir in sorted(d for d in root.iterdir() if d.is_dir()):
            pid = pdir.name
            meta_json = pdir / "study_info.json"
            extra_info = json.loads(meta_json.read_text(encoding="utf-8")) if meta_json.exists() else {}

            subdirs = sorted(sd for sd in pdir.iterdir() if sd.is_dir())
            if len(subdirs) >= 2:
                # Two-timepoint subfolder layout (LUMIERE week-000/week-013, UCSF timepoint_01/02, local day_000/day_090)
                tp0, tp1 = subdirs[0], subdirs[-1]
                b_t1 = _match_file_by_patterns(tp0, ("t1gd", "t1c", "ct1", "t1ce"))
                b_fl = _match_file_by_patterns(tp0, ("flair",))
                b_seg = _match_file_by_patterns(tp0, ("seg", "mask", "tumor"))
                f_t1 = _match_file_by_patterns(tp1, ("t1gd", "t1c", "ct1", "t1ce"))
                f_fl = _match_file_by_patterns(tp1, ("flair",))
                f_seg = _match_file_by_patterns(tp1, ("seg", "mask", "tumor"))
                if b_t1 and b_fl and b_seg and f_t1 and f_fl and f_seg:
                    t_days = float(extra_info.get("t_followup_days", _parse_timepoint_days(tp1.name, 90.0)))
                    discovered.append(
                        {
                            "patient_id": pid,
                            "source_root": root.name,
                            "baseline_t1gd": b_t1,
                            "baseline_flair": b_fl,
                            "baseline_seg": b_seg,
                            "followup_t1gd": f_t1,
                            "followup_flair": f_fl,
                            "followup_seg": f_seg,
                            "wm_path": _match_file_by_patterns(tp0, ("_wm", "wm.", "white")),
                            "gm_path": _match_file_by_patterns(tp0, ("_gm", "gm.", "gray", "grey")),
                            "csf_path": _match_file_by_patterns(tp0, ("_csf", "csf.")),
                            "t_followup_days": t_days,
                            "extra_info": extra_info,
                        }
                    )
            else:
                # Flat UPenn-GBM layout (`*_11_T1GD.nii.gz` baseline, `*_21_T1GD.nii.gz` follow-up)
                b_t1 = _match_file_by_patterns(pdir, ("_11_t1gd", "_11_t1c", "baseline_t1gd"))
                b_fl = _match_file_by_patterns(pdir, ("_11_flair", "baseline_flair"))
                b_seg = _match_file_by_patterns(pdir, ("_11_seg", "baseline_seg"))
                f_t1 = _match_file_by_patterns(pdir, ("_21_t1gd", "_21_t1c", "followup_t1gd"))
                f_fl = _match_file_by_patterns(pdir, ("_21_flair", "followup_flair"))
                f_seg = _match_file_by_patterns(pdir, ("_21_seg", "followup_seg"))
                if b_t1 and b_fl and b_seg and f_t1 and f_fl and f_seg:
                    t_days = float(extra_info.get("t_followup_days", 90.0))
                    discovered.append(
                        {
                            "patient_id": pid,
                            "source_root": root.name,
                            "baseline_t1gd": b_t1,
                            "baseline_flair": b_fl,
                            "baseline_seg": b_seg,
                            "followup_t1gd": f_t1,
                            "followup_flair": f_fl,
                            "followup_seg": f_seg,
                            "wm_path": _match_file_by_patterns(pdir, ("_wm", "wm.")),
                            "gm_path": _match_file_by_patterns(pdir, ("_gm", "gm.")),
                            "csf_path": _match_file_by_patterns(pdir, ("_csf", "csf.")),
                            "t_followup_days": t_days,
                            "extra_info": extra_info,
                        }
                    )
    return discovered


def preprocess_single_patient(
    study: dict[str, Any],
    output_root: Path = DEFAULT_PREPROCESSED_DIR,
) -> Path:
    """Register follow-up MRI to baseline T1Gd, resample to 2.0 mm, and save binary masks."""
    pid = str(study["patient_id"])
    out_dir = output_root / pid
    out_dir.mkdir(parents=True, exist_ok=True)

    b_t1_img = sitk.ReadImage(str(study["baseline_t1gd"]))
    b_fl_img = sitk.ReadImage(str(study["baseline_flair"]))
    b_seg_img = sitk.ReadImage(str(study["baseline_seg"]))

    f_t1_img = sitk.ReadImage(str(study["followup_t1gd"]))
    f_fl_img = sitk.ReadImage(str(study["followup_flair"]))
    f_seg_img = sitk.ReadImage(str(study["followup_seg"]))

    # 1. Rigidly register follow-up T1Gd -> baseline post-op T1Gd
    rigid_tx = rigid_register_followup_to_baseline(b_t1_img, f_t1_img)

    # 2. Build isotropic 2.0 x 2.0 x 2.0 mm solver reference grid in baseline T1Gd space
    ref_2mm = build_isotropic_reference_grid(b_t1_img, TARGET_SPACING_MM)

    b_t1_2mm = resample_to_reference(b_t1_img, ref_2mm, is_label=False)
    b_fl_2mm = resample_to_reference(b_fl_img, ref_2mm, is_label=False)
    b_seg_2mm = resample_to_reference(b_seg_img, ref_2mm, is_label=True)

    f_t1_2mm = resample_to_reference(f_t1_img, ref_2mm, transform=rigid_tx, is_label=False)
    f_fl_2mm = resample_to_reference(f_fl_img, ref_2mm, transform=rigid_tx, is_label=False)
    f_seg_2mm = resample_to_reference(f_seg_img, ref_2mm, transform=rigid_tx, is_label=True)

    b_seg_arr = np.rint(sitk_to_arr_xyz(b_seg_2mm)).astype(np.int32)
    f_seg_arr = np.rint(sitk_to_arr_xyz(f_seg_2mm)).astype(np.int32)

    cavity_mask = b_seg_arr == LABEL_CAVITY
    b_enh_mask = (b_seg_arr == LABEL_ENHANCING) | (b_seg_arr == 3)
    b_ede_mask = (b_seg_arr == LABEL_EDEMA) | b_enh_mask

    f_enh_mask = ((f_seg_arr == LABEL_ENHANCING) | (f_seg_arr == 3)) & (~cavity_mask)
    f_ede_mask = ((f_seg_arr == LABEL_EDEMA) | f_enh_mask) & (~cavity_mask)

    # 3. Extract or resample brain tissue compartments (WM, GM, CSF)
    if study.get("wm_path") and study.get("gm_path"):
        wm_2mm = resample_to_reference(sitk.ReadImage(str(study["wm_path"])), ref_2mm, is_label=True)
        gm_2mm = resample_to_reference(sitk.ReadImage(str(study["gm_path"])), ref_2mm, is_label=True)
        wm_mask = sitk_to_arr_xyz(wm_2mm) > 0.5
        gm_mask = (sitk_to_arr_xyz(gm_2mm) > 0.5) & (~wm_mask)
        if study.get("csf_path"):
            csf_2mm = resample_to_reference(sitk.ReadImage(str(study["csf_path"])), ref_2mm, is_label=True)
            csf_mask = sitk_to_arr_xyz(csf_2mm) > 0.5
        else:
            csf_mask = np.zeros_like(wm_mask)
    else:
        wm_mask, gm_mask, csf_mask = _segment_brain_compartments_from_mri(
            sitk_to_arr_xyz(b_t1_2mm),
            sitk_to_arr_xyz(b_fl_2mm),
            cavity_mask,
            b_ede_mask | f_ede_mask,
        )

    csf_mask = csf_mask & (~cavity_mask)
    wm_mask = wm_mask & (~csf_mask) & (~cavity_mask)
    gm_mask = gm_mask & (~csf_mask) & (~wm_mask) & (~cavity_mask)

    # Save standardized 2.0 mm NIfTI intensities and binary masks
    sitk.WriteImage(b_t1_2mm, str(out_dir / "baseline_t1gd.nii.gz"), useCompression=True)
    sitk.WriteImage(b_fl_2mm, str(out_dir / "baseline_flair.nii.gz"), useCompression=True)
    sitk.WriteImage(f_t1_2mm, str(out_dir / "followup_t1gd.nii.gz"), useCompression=True)
    sitk.WriteImage(f_fl_2mm, str(out_dir / "followup_flair.nii.gz"), useCompression=True)

    mask_exports = {
        "resection_cavity.nii.gz": cavity_mask,
        "baseline_enhancing_tumor.nii.gz": b_enh_mask,
        "baseline_edema_infiltration.nii.gz": b_ede_mask,
        "followup_enhancing_tumor.nii.gz": f_enh_mask,
        "followup_edema_infiltration.nii.gz": f_ede_mask,
        "wm.nii.gz": wm_mask,
        "gm.nii.gz": gm_mask,
        "csf.nii.gz": csf_mask,
    }
    origin_xyz = ref_2mm.GetOrigin()
    for fname, m_arr in mask_exports.items():
        m_img = arr_xyz_to_sitk(m_arr.astype(np.uint8), TARGET_SPACING_MM, origin_xyz, dtype=np.uint8)
        m_img.SetDirection(ref_2mm.GetDirection())
        sitk.WriteImage(m_img, str(out_dir / fname), useCompression=True)

    extra = dict(study.get("extra_info", {}))
    t_fup = float(study["t_followup_days"])
    default_rt = [float(10 + d) for d in range(28) if (d % 7) < 5]
    default_tmz = {str(10 + d): 75.0 for d in range(28)}
    for d in range(56, 61):
        default_tmz[str(d)] = 150.0

    metadata: dict[str, Any] = {
        "patient_id": pid,
        "source_cohort": str(study["source_root"]),
        "t_followup_days": t_fup,
        "spacing_mm": list(TARGET_SPACING_MM),
        "grid_shape_xyz": list(wm_mask.shape),
        "rt_days": extra.get("rt_days", default_rt),
        "tmz_days": extra.get("tmz_days", default_tmz),
        "rt_dose_gy": float(extra.get("rt_dose_gy", 2.0)),
        "rt_alpha": float(extra.get("rt_alpha", 0.016)),
        "rt_alpha_beta": float(extra.get("rt_alpha_beta", 10.0)),
        "tmz_gamma": float(extra.get("tmz_gamma", 0.06)),
        "ground_truth": extra.get("ground_truth"),
    }
    (out_dir / "patient_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return out_dir


def _build_realistic_brain_anatomy(
    shape: tuple[int, int, int] = (48, 56, 48),
    spacing: tuple[float, float, float] = TARGET_SPACING_MM,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build 3D ellipsoidal cerebral hemispheres with bilateral CSF ventricles & WM tracts."""
    nx, ny, nz = shape
    dx, dy, dz = spacing
    x = (np.arange(nx, dtype=np.float64) + 0.5) * dx - 0.5 * nx * dx
    y = (np.arange(ny, dtype=np.float64) + 0.5) * dy - 0.5 * ny * dy
    z = (np.arange(nz, dtype=np.float64) + 0.5) * dz - 0.5 * nz * dz
    xx, yy, zz = np.meshgrid(x, y, z, indexing="ij")

    # Outer cerebral pial surface (ellipsoid 84 x 100 x 82 mm)
    r_brain = (xx / 42.0) ** 2 + (yy / 50.0) ** 2 + (zz / 41.0) ** 2
    brain_mask = r_brain <= 1.0

    # Bilateral lateral CSF ventricles + interhemispheric falx/sulcal CSF modulation
    vent_r = ((xx - 9.5) / 6.5) ** 2 + ((yy + 2.0) / 18.0) ** 2 + ((zz - 1.0) / 8.0) ** 2 <= 1.0
    vent_l = ((xx + 9.5) / 6.5) ** 2 + ((yy + 2.0) / 18.0) ** 2 + ((zz - 1.0) / 8.0) ** 2 <= 1.0
    vent_3rd = (np.abs(xx) <= 2.2) & (np.abs(yy + 2.0) <= 10.0) & (np.abs(zz + 2.0) <= 6.0)
    csf_mask = brain_mask & (vent_r | vent_l | vent_3rd)

    # Undulating gyral/sulcal WM-GM cortical ribbon (~7-9 mm cortex thickness + deep gray nuclei)
    gyral_mod = 0.06 * np.sin(xx / 5.5) * np.cos(yy / 6.5) * np.cos(zz / 6.0)
    wm_core = ((xx / 33.5) ** 2 + (yy / 41.0) ** 2 + (zz / 32.5) ** 2 + gyral_mod) <= 1.0
    # Basal ganglia / thalamic deep gray matter islands
    deep_gm_r = ((xx - 15.0) / 5.5) ** 2 + ((yy - 4.0) / 9.0) ** 2 + ((zz + 3.0) / 6.5) ** 2 <= 1.0
    deep_gm_l = ((xx + 15.0) / 5.5) ** 2 + ((yy - 4.0) / 9.0) ** 2 + ((zz + 3.0) / 6.5) ** 2 <= 1.0

    wm_mask = brain_mask & (~csf_mask) & wm_core & (~deep_gm_r) & (~deep_gm_l)
    gm_mask = brain_mask & (~csf_mask) & (~wm_mask)
    return wm_mask, gm_mask, csf_mask


def _synthesize_mri_intensities(
    wm_mask: np.ndarray,
    gm_mask: np.ndarray,
    csf_mask: np.ndarray,
    cavity_mask: np.ndarray,
    c_norm: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize realistic 3D T1Gd and T2-FLAIR MRI intensities [a.u.] from tissue & c/K."""
    brain = wm_mask | gm_mask | csf_mask | cavity_mask
    t1gd = np.zeros(wm_mask.shape, dtype=np.float32)
    flair = np.zeros(wm_mask.shape, dtype=np.float32)

    t1gd[csf_mask] = 28.0
    t1gd[gm_mask] = 68.0
    t1gd[wm_mask] = 95.0
    t1gd[cavity_mask] = 22.0

    flair[csf_mask] = 24.0
    flair[gm_mask] = 76.0
    flair[wm_mask] = 64.0
    flair[cavity_mask] = 20.0

    # Gadolinium contrast enhancement where c > 0.80 K & FLAIR hyperintensity where c > 0.16 K
    enh_boost = np.clip((c_norm - 0.65) / 0.30, 0.0, 1.0)
    ede_boost = np.clip((c_norm - 0.10) / 0.45, 0.0, 1.0)
    t1gd = t1gd + 85.0 * enh_boost.astype(np.float32) - 12.0 * (ede_boost * (1.0 - enh_boost)).astype(np.float32)
    flair = flair + 92.0 * ede_boost.astype(np.float32)

    noise_t1 = rng.normal(0.0, 2.2, size=wm_mask.shape).astype(np.float32)
    noise_fl = rng.normal(0.0, 2.2, size=wm_mask.shape).astype(np.float32)
    t1gd = np.where(brain, np.clip(t1gd + noise_t1, 1.0, 250.0), 0.0)
    flair = np.where(brain, np.clip(flair + noise_fl, 1.0, 250.0), 0.0)
    return t1gd, flair


def generate_mock_cohort(
    public_dir: Path = DEFAULT_PUBLIC_DIR,
) -> list[Path]:
    """Create 3 synthetic longitudinal GBM patient datasets (Day 0 post-op + Day 90 follow-up)."""
    rng = np.random.default_rng(42)
    public_dir.mkdir(parents=True, exist_ok=True)
    shape = (48, 56, 48)
    wm_base, gm_base, csf_base = _build_realistic_brain_anatomy(shape, TARGET_SPACING_MM)
    K = 1.0e5

    specs = [
        {
            "patient_id": "LUMIERE-Mock-001",
            "style": "lumiere",
            "cav_center_ijk": (36, 33, 25),  # Right frontal juxtacortical/WM border
            "cav_radius_mm": 6.5,
            "res_shift_ijk": (-2, 1, 0),     # Residual points medially into deep WM tract
            "d_white": 0.105,
            "rho": 0.058,
            "rot_deg": (1.8, -1.2, 2.2),
            "shift_mm": (1.4, -1.0, 0.8),
        },
        {
            "patient_id": "UPENN-GBM-Mock02",
            "style": "upenn",
            "cav_center_ijk": (12, 20, 26),  # Left parietal periventricular/cortical border
            "cav_radius_mm": 6.2,
            "res_shift_ijk": (2, 2, 0),      # Residual tracks along periventricular WM
            "d_white": 0.072,
            "rho": 0.064,
            "rot_deg": (-1.5, 2.0, -1.6),
            "shift_mm": (-1.2, 1.5, -0.6),
        },
        {
            "patient_id": "UCSF-PDGM-Mock03",
            "style": "ucsf",
            "cav_center_ijk": (35, 24, 21),  # Right temporal-insular WM/cortex junction
            "cav_radius_mm": 6.5,
            "res_shift_ijk": (-2, -2, 1),    # Diffuse high-motility WM tract phenotype
            "d_white": 0.135,
            "rho": 0.052,
            "rot_deg": (1.2, 1.6, -2.0),
            "shift_mm": (0.8, -1.4, 1.2),
        },
    ]

    rt_days = [float(10 + d) for d in range(28) if (d % 7) < 5]  # 20 weekday fractions
    tmz_days: dict[str, float] = {str(10 + d): 75.0 for d in range(28)}
    for d in range(56, 61):
        tmz_days[str(d)] = 150.0

    created_dirs: list[Path] = []
    ix, iy, iz = np.meshgrid(
        np.arange(shape[0], dtype=np.float64),
        np.arange(shape[1], dtype=np.float64),
        np.arange(shape[2], dtype=np.float64),
        indexing="ij",
    )

    for sp_cfg in specs:
        pid = str(sp_cfg["patient_id"])
        pdir = public_dir / pid
        pdir.mkdir(parents=True, exist_ok=True)

        cx, cy, cz = sp_cfg["cav_center_ijk"]
        sx, sy, sz = sp_cfg["res_shift_ijk"]
        dist_cav_mm = 2.0 * np.sqrt((ix - cx) ** 2 + (iy - cy) ** 2 + (iz - cz) ** 2)
        parenchyma = (wm_base | gm_base) & (~csf_base)
        cavity_mask = parenchyma & (dist_cav_mm <= float(sp_cfg["cav_radius_mm"]))

        # Post-op residual rim skewed slightly toward adjacent white matter + perilesional halo
        dist_res_mm = 2.0 * np.sqrt((ix - (cx + sx)) ** 2 + (iy - (cy + sy)) ** 2 + (iz - (cz + sz)) ** 2)
        b_enh_mask = parenchyma & (~cavity_mask) & (dist_res_mm <= 7.8)
        b_ede_mask = parenchyma & (~cavity_mask) & ((dist_res_mm <= 12.2) | b_enh_mask)

        geom: BrainGeometry = build_brain_geometry(
            wm_mask=wm_base,
            gm_mask=gm_base,
            csf_mask=csf_base,
            spacing=TARGET_SPACING_MM,
            d_gray=0.2 * float(sp_cfg["d_white"]),
            d_white=float(sp_cfg["d_white"]),
        )
        geom.update_cavity(cavity_mask)

        c0 = initialize_postop_density_from_masks(
            b_enh_mask, b_ede_mask, cavity_mask, geom.domain_mask, TARGET_SPACING_MM, K=K
        )
        sim_params = Solver3DParams(
            rho=float(sp_cfg["rho"]),
            K=K,
            T=90.0,
            dt=1.0,
            rt_dose_gy=2.0,
            rt_alpha=0.016,
            rt_alpha_beta=10.0,
            tmz_gamma=0.06,
        )
        sched = {
            "t_surg": None,
            "rt_days": rt_days,
            "tmz_days": {float(k): float(v) for k, v in tmz_days.items()},
        }
        res_gt = solve_3d(geom, c0, params=sim_params, schedule=sched)

        f_enh_mask = (res_gt.c_final > 0.80 * K) & geom.domain_mask
        f_ede_mask = (res_gt.c_final > 0.16 * K) & geom.domain_mask

        b_seg = np.zeros(shape, dtype=np.uint8)
        b_seg[b_ede_mask] = LABEL_EDEMA
        b_seg[b_enh_mask] = LABEL_ENHANCING
        b_seg[cavity_mask] = LABEL_CAVITY

        f_seg = np.zeros(shape, dtype=np.uint8)
        f_seg[f_ede_mask] = LABEL_EDEMA
        f_seg[f_enh_mask] = LABEL_ENHANCING
        f_seg[cavity_mask] = LABEL_CAVITY

        b_t1, b_fl = _synthesize_mri_intensities(wm_base, gm_base, csf_base, cavity_mask, c0 / K, rng)
        f_t1, f_fl = _synthesize_mri_intensities(wm_base, gm_base, csf_base, cavity_mask, res_gt.c_final / K, rng)

        b_t1_img = arr_xyz_to_sitk(b_t1, TARGET_SPACING_MM)
        b_fl_img = arr_xyz_to_sitk(b_fl, TARGET_SPACING_MM)
        b_seg_img = arr_xyz_to_sitk(b_seg, TARGET_SPACING_MM, dtype=np.uint8)

        # Apply small rigid head-position perturbation to follow-up scan so SimpleITK registration is tested
        f_t1_raw = arr_xyz_to_sitk(f_t1, TARGET_SPACING_MM)
        f_fl_raw = arr_xyz_to_sitk(f_fl, TARGET_SPACING_MM)
        f_seg_raw = arr_xyz_to_sitk(f_seg, TARGET_SPACING_MM, dtype=np.uint8)

        rx, ry, rz = [math.radians(a) for a in sp_cfg["rot_deg"]]
        center_phys = [0.5 * shape[i] * TARGET_SPACING_MM[i] for i in range(3)]
        perturb_tx = sitk.Euler3DTransform(center_phys, rx, ry, rz, list(sp_cfg["shift_mm"]))
        f_t1_moved = sitk.Resample(f_t1_raw, b_t1_img, perturb_tx, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
        f_fl_moved = sitk.Resample(f_fl_raw, b_t1_img, perturb_tx, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
        f_seg_moved = sitk.Resample(f_seg_raw, b_t1_img, perturb_tx, sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)

        wm_img = arr_xyz_to_sitk(wm_base.astype(np.uint8), TARGET_SPACING_MM, dtype=np.uint8)
        gm_img = arr_xyz_to_sitk(gm_base.astype(np.uint8), TARGET_SPACING_MM, dtype=np.uint8)
        csf_img = arr_xyz_to_sitk(csf_base.astype(np.uint8), TARGET_SPACING_MM, dtype=np.uint8)

        style = sp_cfg["style"]
        if style == "lumiere":
            tp0, tp1 = pdir / "week-000", pdir / "week-013"
            tp0.mkdir(exist_ok=True)
            tp1.mkdir(exist_ok=True)
            sitk.WriteImage(b_t1_img, str(tp0 / "CT1.nii.gz"), True)
            sitk.WriteImage(b_fl_img, str(tp0 / "FLAIR.nii.gz"), True)
            sitk.WriteImage(b_seg_img, str(tp0 / "hdglio_seg.nii.gz"), True)
            sitk.WriteImage(wm_img, str(tp0 / "atlas_wm.nii.gz"), True)
            sitk.WriteImage(gm_img, str(tp0 / "atlas_gm.nii.gz"), True)
            sitk.WriteImage(csf_img, str(tp0 / "atlas_csf.nii.gz"), True)
            sitk.WriteImage(f_t1_moved, str(tp1 / "CT1.nii.gz"), True)
            sitk.WriteImage(f_fl_moved, str(tp1 / "FLAIR.nii.gz"), True)
            sitk.WriteImage(f_seg_moved, str(tp1 / "hdglio_seg.nii.gz"), True)
        elif style == "upenn":
            sitk.WriteImage(b_t1_img, str(pdir / f"{pid}_11_T1GD.nii.gz"), True)
            sitk.WriteImage(b_fl_img, str(pdir / f"{pid}_11_FLAIR.nii.gz"), True)
            sitk.WriteImage(b_seg_img, str(pdir / f"{pid}_11_segm.nii.gz"), True)
            sitk.WriteImage(wm_img, str(pdir / f"{pid}_wm.nii.gz"), True)
            sitk.WriteImage(gm_img, str(pdir / f"{pid}_gm.nii.gz"), True)
            sitk.WriteImage(csf_img, str(pdir / f"{pid}_csf.nii.gz"), True)
            sitk.WriteImage(f_t1_moved, str(pdir / f"{pid}_21_T1GD.nii.gz"), True)
            sitk.WriteImage(f_fl_moved, str(pdir / f"{pid}_21_FLAIR.nii.gz"), True)
            sitk.WriteImage(f_seg_moved, str(pdir / f"{pid}_21_segm.nii.gz"), True)
        else:
            tp0, tp1 = pdir / "day_000", pdir / "day_090"
            tp0.mkdir(exist_ok=True)
            tp1.mkdir(exist_ok=True)
            sitk.WriteImage(b_t1_img, str(tp0 / f"{pid}_T1c.nii.gz"), True)
            sitk.WriteImage(b_fl_img, str(tp0 / f"{pid}_FLAIR.nii.gz"), True)
            sitk.WriteImage(b_seg_img, str(tp0 / f"{pid}_tumor_segmentation.nii.gz"), True)
            sitk.WriteImage(wm_img, str(tp0 / f"{pid}_wm.nii.gz"), True)
            sitk.WriteImage(gm_img, str(tp0 / f"{pid}_gm.nii.gz"), True)
            sitk.WriteImage(csf_img, str(tp0 / f"{pid}_csf.nii.gz"), True)
            sitk.WriteImage(f_t1_moved, str(tp1 / f"{pid}_T1c.nii.gz"), True)
            sitk.WriteImage(f_fl_moved, str(tp1 / f"{pid}_FLAIR.nii.gz"), True)
            sitk.WriteImage(f_seg_moved, str(tp1 / f"{pid}_tumor_segmentation.nii.gz"), True)

        study_info = {
            "t_followup_days": 90.0,
            "rt_days": rt_days,
            "tmz_days": tmz_days,
            "rt_dose_gy": 2.0,
            "rt_alpha": 0.016,
            "rt_alpha_beta": 10.0,
            "tmz_gamma": 0.06,
            "ground_truth": {
                "D_white_mm2_day": float(sp_cfg["d_white"]),
                "D_gray_mm2_day": 0.2 * float(sp_cfg["d_white"]),
                "rho_per_day": float(sp_cfg["rho"]),
            },
        }
        (pdir / "study_info.json").write_text(json.dumps(study_info, indent=2) + "\n", encoding="utf-8")
        created_dirs.append(pdir)

    return created_dirs


def preprocess_all_cohorts(
    public_dir: Path = DEFAULT_PUBLIC_DIR,
    local_dir: Path = DEFAULT_LOCAL_DIR,
    output_dir: Path = DEFAULT_PREPROCESSED_DIR,
) -> list[Path]:
    """Discover and preprocess all longitudinal patient studies into `output_dir`."""
    studies = discover_patient_studies([public_dir, local_dir])
    processed: list[Path] = []
    for st in studies:
        out_p = preprocess_single_patient(st, output_root=output_dir)
        processed.append(out_p)
        print(
            f"[Preprocess] Registered & resampled (2.0 mm isotropic): {st['patient_id']} "
            f"(followup={st['t_followup_days']:.0f} d) -> {out_p}"
        )
    return processed


def main() -> None:
    """CLI entry point for longitudinal cohort preprocessing & mock cohort generation."""
    parser = argparse.ArgumentParser(
        description="MoLab-BM-003 Longitudinal MRI Registration & 2.0 mm Preprocessing Pipeline"
    )
    parser.add_argument(
        "--generate-mock-cohort",
        action="store_true",
        help="Synthesize 3 longitudinal GBM NIfTI cases (post-op + Day 90) before preprocessing.",
    )
    parser.add_argument("--public-dir", type=Path, default=DEFAULT_PUBLIC_DIR)
    parser.add_argument("--local-dir", type=Path, default=DEFAULT_LOCAL_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_PREPROCESSED_DIR)
    args = parser.parse_args()

    if args.generate_mock_cohort:
        mock_dirs = generate_mock_cohort(args.public_dir)
        print(f"[Mock Cohort] Generated {len(mock_dirs)} synthetic longitudinal GBM cases in {args.public_dir}")

    processed = preprocess_all_cohorts(args.public_dir, args.local_dir, args.output_dir)
    print(f"[MoLab-BM-003 Preprocess] Completed {len(processed)} patient(s) -> {args.output_dir}")


if __name__ == "__main__":
    main()
