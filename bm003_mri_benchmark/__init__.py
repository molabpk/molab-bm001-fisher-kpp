"""MoLab-BM-003: Longitudinal Clinical MRI Registration, Bayesian Fitting & Benchmarking.

Integrates offline DICOM PHI de-identification (`anonymize_dicom`), `SimpleITK`
longitudinal rigid registration and 2.0 mm isotropic resampling (`preprocess_cohort`),
`optuna` TPE Bayesian patient-specific parameter estimation (`fit_patient`), and
cohort-wide recurrence benchmarking against an isotropic constant-diffusion baseline
(`evaluate_benchmark`).
"""
from __future__ import annotations

__version__ = "1.0.0"
