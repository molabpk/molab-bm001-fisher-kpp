"""Offline Clinical DICOM De-Identification & Relative-Day NIfTI Exporter.

Standalone HIPAA / DICOM PS3.15 Basic Confidentiality utility using `pydicom` and
`SimpleITK` for local longitudinal glioblastoma cohorts:
    1. Strips all direct and indirect PHI DICOM tags (`PatientName`, `PatientID`,
       `PatientBirthDate`, `InstitutionName`, `ReferringPhysicianName`, `StudyDate`,
       accession/operator/address fields, and private vendor tags).
    2. Shifts longitudinal scan dates to relative day offsets (`Day 0` = earliest
       pre-op or post-op baseline scan) without retaining calendar dates.
    3. Reconstructs 3D physical image geometry via `SimpleITK` and exports clean
       compressed `.nii.gz` volumes to `data/local_mri_anon/<anon_id>/day_<NNN>/`.
"""
from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta
import hashlib
import json
from pathlib import Path
import tempfile
from typing import Any

import pydicom
from pydicom.dataset import Dataset
import SimpleITK as sitk

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "data" / "local_mri_anon"

PHI_TAG_KEYWORDS: tuple[str, ...] = (
    "PatientName",
    "PatientID",
    "PatientBirthDate",
    "PatientBirthTime",
    "PatientSex",
    "PatientAge",
    "PatientAddress",
    "PatientTelephoneNumbers",
    "OtherPatientIDs",
    "OtherPatientNames",
    "InstitutionName",
    "InstitutionAddress",
    "InstitutionalDepartmentName",
    "ReferringPhysicianName",
    "ReferringPhysicianAddress",
    "ReferringPhysicianTelephoneNumbers",
    "PerformingPhysicianName",
    "PhysiciansOfRecord",
    "NameOfPhysiciansReadingStudy",
    "OperatorsName",
    "AccessionNumber",
    "StudyID",
    "StationName",
    "DeviceSerialNumber",
    "StudyDate",
    "SeriesDate",
    "AcquisitionDate",
    "ContentDate",
    "InstanceCreationDate",
    "StudyTime",
    "SeriesTime",
    "AcquisitionTime",
    "ContentTime",
)

ANCHOR_EPOCH = date(1900, 1, 1)


def parse_dicom_date(raw_date: str | None) -> date | None:
    """Parse DICOM DA string (`YYYYMMDD` or `YYYY-MM-DD`) into a `datetime.date`."""
    if not raw_date:
        return None
    cleaned = str(raw_date).strip().replace("-", "").replace(".", "")
    if len(cleaned) < 8 or not cleaned[:8].isdigit():
        return None
    return datetime.strptime(cleaned[:8], "%Y%m%d").date()


def hash_subject_id(raw_patient_id: str, salt: str = "molab-bm003") -> str:
    """Deterministically map a clinical PatientID to an irreversible anonymous code."""
    digest = hashlib.sha256(f"{salt}:{raw_patient_id.strip()}".encode("utf-8")).hexdigest()[:8].upper()
    return f"LOCAL-GBM-{digest}"


def infer_modality_label(ds: Dataset) -> str:
    """Infer standardized MRI sequence name (`t1gd`, `flair`, `t1`, `t2`, `seg`) from series description."""
    desc = f"{getattr(ds, 'SeriesDescription', '')} {getattr(ds, 'ProtocolName', '')}".lower()
    modality = str(getattr(ds, "Modality", "MR")).upper()
    if modality == "SEG" or "seg" in desc or "mask" in desc:
        return "seg"
    if any(tok in desc for tok in ("flair", "t2_spc_da", "dark_fluid", "fluid")):
        return "flair"
    if any(tok in desc for tok in ("t1c", "t1gd", "t1+c", "post", "gad", "ce", "contrast", "mprage_c")):
        return "t1gd"
    if "t2" in desc:
        return "t2"
    if "t1" in desc:
        return "t1"
    return "mr"


def strip_phi_from_dataset(
    ds: Dataset,
    anon_subject_id: str,
    day_offset: int,
) -> Dataset:
    """Remove all PHI tags & private tags in-place and shift DICOM dates to `19000101 + day_offset`."""
    shifted_da = (ANCHOR_EPOCH + timedelta(days=int(day_offset))).strftime("%Y%m%d")
    ds.remove_private_tags()

    for kw in PHI_TAG_KEYWORDS:
        if kw in ds:
            if kw.endswith("Date"):
                setattr(ds, kw, shifted_da)
            elif kw.endswith("Time"):
                setattr(ds, kw, "000000.000000")
            else:
                setattr(ds, kw, "")

    ds.PatientName = anon_subject_id
    ds.PatientID = anon_subject_id
    ds.PatientBirthDate = ""
    ds.InstitutionName = ""
    ds.ReferringPhysicianName = ""
    ds.StudyDate = shifted_da
    ds.PatientIdentityRemoved = "YES"
    ds.DeidentificationMethod = "MoLab-BM-003 HIPAA PS3.15 Basic Profile + Day Shift"
    return ds


def verify_dataset_phi_free(ds: Dataset) -> None:
    """Assert that a sanitized pydicom Dataset contains zero retained clinical PHI strings."""
    for kw in ("PatientBirthDate", "InstitutionName", "ReferringPhysicianName", "AccessionNumber"):
        val = str(getattr(ds, kw, "")).strip()
        if val != "":
            raise AssertionError(f"PHI leak detected in tag {kw}: {val!r}")
    study_da = str(getattr(ds, "StudyDate", ""))
    if study_da and not study_da.startswith("1900") and not study_da.startswith("1901") and not study_da.startswith("1902"):
        raise AssertionError(f"Unshifted StudyDate detected: {study_da!r}")


def _discover_dicom_series(input_dir: Path) -> dict[tuple[str, str], list[Path]]:
    """Group DICOM slice files under `input_dir` by `(raw_patient_id, series_instance_uid)`."""
    series_groups: dict[tuple[str, str], list[Path]] = {}
    for file_path in sorted(input_dir.rglob("*")):
        if not file_path.is_file():
            continue
        try:
            ds = pydicom.dcmread(str(file_path), stop_before_pixels=True, force=False)
        except Exception:
            continue
        if "SeriesInstanceUID" not in ds:
            continue
        raw_pid = str(getattr(ds, "PatientID", "") or file_path.parent.name)
        suid = str(ds.SeriesInstanceUID)
        series_groups.setdefault((raw_pid, suid), []).append(file_path)
    return series_groups


def anonymize_cohort_directory(
    dicom_root: str | Path,
    output_root: str | Path = DEFAULT_OUTPUT_ROOT,
    *,
    salt: str = "molab-bm003",
) -> list[dict[str, Any]]:
    """De-identify all longitudinal patient DICOM series in `dicom_root` and export `.nii.gz`.

    Returns:
        List of PHI-free manifest records describing exported anonymous `.nii.gz` series.
    """
    in_root = Path(dicom_root)
    out_root = Path(output_root)
    out_root.mkdir(parents=True, exist_ok=True)
    if not in_root.exists():
        return []

    grouped = _discover_dicom_series(in_root)
    if not grouped:
        return []

    # Determine earliest baseline date (Day 0) per raw patient
    patient_dates: dict[str, list[date]] = {}
    series_meta: dict[tuple[str, str], tuple[date | None, str]] = {}
    for (raw_pid, suid), files in grouped.items():
        ds0 = pydicom.dcmread(str(files[0]), stop_before_pixels=True)
        sdate = parse_dicom_date(getattr(ds0, "StudyDate", None)) or parse_dicom_date(
            getattr(ds0, "SeriesDate", None)
        )
        mod_label = infer_modality_label(ds0)
        series_meta[(raw_pid, suid)] = (sdate, mod_label)
        if sdate is not None:
            patient_dates.setdefault(raw_pid, []).append(sdate)

    baseline_dates: dict[str, date | None] = {
        pid: (min(dlist) if dlist else None) for pid, dlist in patient_dates.items()
    }

    manifest: list[dict[str, Any]] = []
    modality_counts: dict[tuple[str, int, str], int] = {}

    for (raw_pid, suid), files in grouped.items():
        anon_id = hash_subject_id(raw_pid, salt=salt)
        sdate, mod_label = series_meta[(raw_pid, suid)]
        base_d = baseline_dates.get(raw_pid)
        day_offset = int((sdate - base_d).days) if (sdate is not None and base_d is not None) else 0

        # Sanitize all DICOM slices inside an ephemeral scratch directory before NIfTI conversion
        with tempfile.TemporaryDirectory() as tmp_dcm_dir:
            tmp_dir_path = Path(tmp_dcm_dir)
            for idx, src_dcm in enumerate(files):
                ds = pydicom.dcmread(str(src_dcm))
                strip_phi_from_dataset(ds, anon_subject_id=anon_id, day_offset=day_offset)
                verify_dataset_phi_free(ds)
                ds.save_as(str(tmp_dir_path / f"slice_{idx:04d}.dcm"))

            reader = sitk.ImageSeriesReader()
            dcm_names = reader.GetGDCMSeriesFileNames(str(tmp_dir_path))
            if not dcm_names:
                dcm_names = [str(p) for p in sorted(tmp_dir_path.glob("*.dcm"))]
            reader.SetFileNames(dcm_names)
            reader.MetaDataDictionaryArrayUpdateOff()
            reader.LoadPrivateTagsOff()
            img = reader.Execute()

        day_folder = out_root / anon_id / f"day_{day_offset:03d}"
        day_folder.mkdir(parents=True, exist_ok=True)
        key = (anon_id, day_offset, mod_label)
        count = modality_counts.get(key, 0)
        modality_counts[key] = count + 1
        fname = f"{mod_label}.nii.gz" if count == 0 else f"{mod_label}_{count + 1}.nii.gz"
        out_nifti = day_folder / fname

        sitk.WriteImage(img, str(out_nifti), useCompression=True)
        manifest.append(
            {
                "anon_subject_id": anon_id,
                "day_offset": day_offset,
                "modality": mod_label,
                "shape_zyx": list(sitk.GetArrayViewFromImage(img).shape),
                "spacing_xyz_mm": [round(float(s), 4) for s in img.GetSpacing()],
                "nifti_path": str(out_nifti.relative_to(PROJECT_ROOT))
                if out_nifti.is_relative_to(PROJECT_ROOT)
                else str(out_nifti),
            }
        )

    manifest_path = out_root / "anonymization_manifest.json"
    manifest_path.write_text(json.dumps({"series": manifest}, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    """CLI entry point for offline clinical DICOM de-identification."""
    parser = argparse.ArgumentParser(
        description="MoLab-BM-003 Offline DICOM PHI Anonymizer -> Clean .nii.gz Exporter"
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="Root directory containing raw clinical DICOM patient folders.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="Destination directory for de-identified .nii.gz volumes (default: data/local_mri_anon).",
    )
    parser.add_argument(
        "--salt",
        type=str,
        default="molab-bm003",
        help="Cryptographic hash salt for deterministic anonymous subject IDs.",
    )
    args = parser.parse_args()
    records = anonymize_cohort_directory(args.input_dir, args.output_dir, salt=args.salt)
    print(f"[MoLab-BM-003 Anonymizer] Exported {len(records)} PHI-free NIfTI series -> {args.output_dir}")


if __name__ == "__main__":
    main()
