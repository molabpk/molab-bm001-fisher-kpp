"""MoLab-BM-002: 3D Anisotropic Glioblastoma Reaction-Diffusion-Therapy Benchmark.

Provides 3D NIfTI/synthetic brain geometry with harmonic-mean finite-volume
diffusivities, surgical resection, Stupp-protocol radiotherapy (Linear-Quadratic)
and temozolomide (TMZ) pharmacokinetics, and a fast 3D operator-splitting
Crank-Nicolson + analytical logistic solver.
"""
from __future__ import annotations

from bm002_3d_therapy.geometry import (
    BrainGeometry,
    FaceDiffusivities,
    compute_cell_diffusivity,
    compute_harmonic_face_diffusivities,
    generate_spherical_brain_phantom,
    load_nifti_tissue_masks,
    save_nifti_tissue_masks,
)
from bm002_3d_therapy.therapy_ops import (
    apply_resection,
    apply_rt_fraction,
    generate_stupp_schedule,
    step_tmz_pharmacokinetics,
)
from bm002_3d_therapy.solver_3d import (
    Simulation3DResult,
    Solver3DParams,
    build_fv_diffusion_operator,
    compute_3d_mass,
    solve_3d,
)

__version__ = "1.0.0"
__all__ = [
    "BrainGeometry",
    "FaceDiffusivities",
    "Simulation3DResult",
    "Solver3DParams",
    "apply_resection",
    "apply_rt_fraction",
    "build_fv_diffusion_operator",
    "compute_3d_mass",
    "compute_cell_diffusivity",
    "compute_harmonic_face_diffusivities",
    "generate_spherical_brain_phantom",
    "generate_stupp_schedule",
    "load_nifti_tissue_masks",
    "save_nifti_tissue_masks",
    "solve_3d",
    "step_tmz_pharmacokinetics",
]
