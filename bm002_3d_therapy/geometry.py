"""3D Brain Tissue Geometry and Finite-Volume Harmonic Face Diffusivities.

Governing spatial operator on a 3D cell-centered Finite Volume grid Omega subset R^3:
    div(D(x) grad c)  with homogeneous Neumann BCs  n . (D grad c) = 0  on dOmega,
where dOmega includes the outer skull boundary, internal CSF/ventricular surfaces,
and any post-operative surgical resection cavity walls.

Tissue diffusivity hierarchy [mm^2/day]:
    D_white = 5.0 * D_gray  (default D_white = 0.05 mm^2/day, D_gray = 0.01 mm^2/day)
    D_csf   = 0.0 mm^2/day  (strict barrier; zero flux across CSF interfaces)
    D_skull = 0.0 mm^2/day  (exterior non-parenchymal voxels; zero flux across skull)

Across any interior cell interface f between adjacent voxels A and B, the two-point
flux approximation uses the exact harmonic-mean face diffusivity:
    D_f = 2 * D_A * D_B / (D_A + D_B)   if D_A > 0 and D_B > 0,   else 0.0.
Whenever either voxel has D = 0 (skull, CSF/ventricle, or surgical cavity), D_f = 0
identically, enforcing strict zero-flux Neumann conditions n . grad c = 0 without
ghost-cell leakage and guaranteeing exact discrete mass conservation.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import nibabel as nib
import numpy as np

DEFAULT_D_GRAY: float = 0.01
DEFAULT_WM_GM_RATIO: float = 5.0
DEFAULT_D_WHITE: float = DEFAULT_WM_GM_RATIO * DEFAULT_D_GRAY  # 0.05 mm^2/day
DEFAULT_D_CSF: float = 0.0


def _validate_positive_spacing(spacing: tuple[float, float, float]) -> tuple[float, float, float]:
    """Validate 3D voxel spacing (dx, dy, dz) in millimeters."""
    if len(spacing) != 3:
        raise ValueError(f"spacing must have length 3 (dx, dy, dz), got {spacing!r}.")
    out: list[float] = []
    for axis, val in zip(("dx", "dy", "dz"), spacing):
        if isinstance(val, bool) or not isinstance(val, (int, float, np.number)):
            raise ValueError(f"{axis} must be a positive real number, got {val!r}.")
        fval = float(val)
        if not math.isfinite(fval) or fval <= 0.0:
            raise ValueError(f"{axis} must be finite and > 0, got {val!r}.")
        out.append(fval)
    return (out[0], out[1], out[2])


def _validate_nonneg_diffusivity(name: str, val: float) -> float:
    """Validate non-negative scalar diffusivity [mm^2/day]."""
    if isinstance(val, bool) or not isinstance(val, (int, float, np.number)):
        raise ValueError(f"{name} must be a non-negative real number, got {val!r}.")
    fval = float(val)
    if not math.isfinite(fval) or fval < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {val!r}.")
    return fval


@dataclass(frozen=True)
class FaceDiffusivities:
    """Harmonic-mean face diffusivities [mm^2/day] on a 3D staggered FV grid.

    Shapes for cell grid (nx, ny, nz):
        Dx: (nx + 1, ny, nz) — x-normal faces; Dx[0, :, :] == 0 and Dx[nx, :, :] == 0.
        Dy: (nx, ny + 1, nz) — y-normal faces; Dy[:, 0, :] == 0 and Dy[:, ny, :] == 0.
        Dz: (nx, ny, nz + 1) — z-normal faces; Dz[:, :, 0] == 0 and Dz[:, :, nz] == 0.
    """

    Dx: np.ndarray
    Dy: np.ndarray
    Dz: np.ndarray


@dataclass
class BrainGeometry:
    """3D anatomical brain tissue masks, diffusivity map, and FV face diffusivities.

    Attributes:
        wm_mask: Boolean 3D mask (nx, ny, nz) of White Matter voxels.
        gm_mask: Boolean 3D mask (nx, ny, nz) of Cortical/Deep Gray Matter voxels.
        csf_mask: Boolean 3D mask (nx, ny, nz) of CSF / Ventricular voxels.
        cavity_mask: Boolean 3D mask (nx, ny, nz) of resected surgical cavity voxels.
        domain_mask: Active parenchymal mask (wm_mask | gm_mask) & ~csf_mask & ~cavity_mask.
        spacing: Voxel dimensions (dx, dy, dz) [mm].
        affine: (4, 4) NIfTI voxel-to-world affine matrix [mm].
        d_white: White matter scalar diffusivity [mm^2/day].
        d_gray: Gray matter scalar diffusivity [mm^2/day].
        d_csf: CSF diffusivity [mm^2/day] (0.0 for strict zero-flux barrier).
        D_cell: Cell-centered diffusivity array (nx, ny, nz) [mm^2/day].
        faces: Staggered harmonic-mean FaceDiffusivities enforcing zero-flux BCs.
    """

    wm_mask: np.ndarray
    gm_mask: np.ndarray
    csf_mask: np.ndarray
    cavity_mask: np.ndarray
    domain_mask: np.ndarray
    spacing: tuple[float, float, float]
    affine: np.ndarray
    d_white: float
    d_gray: float
    d_csf: float
    D_cell: np.ndarray
    faces: FaceDiffusivities

    @property
    def shape(self) -> tuple[int, int, int]:
        """Return 3D grid dimensions (nx, ny, nz)."""
        s = self.D_cell.shape
        return (int(s[0]), int(s[1]), int(s[2]))

    @property
    def voxel_volume(self) -> float:
        """Return single-voxel physical volume dx * dy * dz [mm^3]."""
        return float(self.spacing[0] * self.spacing[1] * self.spacing[2])

    def copy(self) -> BrainGeometry:
        """Return a deep copy of this BrainGeometry instance."""
        return BrainGeometry(
            wm_mask=self.wm_mask.copy(),
            gm_mask=self.gm_mask.copy(),
            csf_mask=self.csf_mask.copy(),
            cavity_mask=self.cavity_mask.copy(),
            domain_mask=self.domain_mask.copy(),
            spacing=self.spacing,
            affine=self.affine.copy(),
            d_white=self.d_white,
            d_gray=self.d_gray,
            d_csf=self.d_csf,
            D_cell=self.D_cell.copy(),
            faces=FaceDiffusivities(
                Dx=self.faces.Dx.copy(),
                Dy=self.faces.Dy.copy(),
                Dz=self.faces.Dz.copy(),
            ),
        )

    def update_cavity(self, new_cavity_mask: np.ndarray) -> None:
        """Incorporate a 3D binary surgical cavity mask as a strict zero-flux boundary.

        Zeroes cell diffusivity inside `new_cavity_mask` and recomputes harmonic-mean
        face diffusivities so all cavity-parenchyma interfaces satisfy n . grad c = 0.
        """
        cav = np.asarray(new_cavity_mask, dtype=bool)
        if cav.shape != self.shape:
            raise ValueError(f"cavity_mask shape {cav.shape} does not match geometry shape {self.shape}.")
        self.cavity_mask = self.cavity_mask | cav
        self.domain_mask = (self.wm_mask | self.gm_mask) & (~self.csf_mask) & (~self.cavity_mask)
        self.D_cell = compute_cell_diffusivity(
            self.wm_mask,
            self.gm_mask,
            self.csf_mask,
            cavity_mask=self.cavity_mask,
            d_gray=self.d_gray,
            d_white=self.d_white,
            d_csf=self.d_csf,
        )
        self.faces = compute_harmonic_face_diffusivities(self.D_cell, self.domain_mask)


def compute_cell_diffusivity(
    wm_mask: np.ndarray,
    gm_mask: np.ndarray,
    csf_mask: np.ndarray | None = None,
    *,
    cavity_mask: np.ndarray | None = None,
    d_gray: float = DEFAULT_D_GRAY,
    d_white: float | None = None,
    d_csf: float = DEFAULT_D_CSF,
) -> np.ndarray:
    """Compute 3D cell-centered diffusivity field D_{i,j,k} [mm^2/day].

    By default D_white = 5.0 * D_gray (0.05 vs 0.01 mm^2/day) and D_csf = 0.0.
    CSF, skull/background, and surgical cavity voxels receive D = 0.0.
    """
    wm = np.asarray(wm_mask, dtype=bool)
    gm = np.asarray(gm_mask, dtype=bool)
    if wm.ndim != 3 or gm.shape != wm.shape:
        raise ValueError(f"wm_mask and gm_mask must be matching 3D arrays, got {wm.shape} and {gm.shape}.")
    csf = np.zeros_like(wm) if csf_mask is None else np.asarray(csf_mask, dtype=bool)
    cav = np.zeros_like(wm) if cavity_mask is None else np.asarray(cavity_mask, dtype=bool)
    if csf.shape != wm.shape or cav.shape != wm.shape:
        raise ValueError("csf_mask and cavity_mask must match wm_mask 3D shape.")

    dg = _validate_nonneg_diffusivity("d_gray", d_gray)
    dw = (DEFAULT_WM_GM_RATIO * dg) if d_white is None else _validate_nonneg_diffusivity("d_white", d_white)
    dc = _validate_nonneg_diffusivity("d_csf", d_csf)

    d_cell = np.zeros(wm.shape, dtype=np.float64)
    d_cell[gm] = dg
    d_cell[wm] = dw  # White matter takes precedence if probabilistic masks overlap at threshold
    if dc > 0.0:
        d_cell[csf] = dc
    else:
        d_cell[csf] = 0.0
    d_cell[cav] = 0.0
    return d_cell


def _harmonic_pair(d_left: np.ndarray, d_right: np.ndarray) -> np.ndarray:
    """Compute exact harmonic mean 2*d_L*d_R/(d_L + d_R) where both > 0, else 0.0."""
    both_pos = (d_left > 0.0) & (d_right > 0.0)
    out = np.zeros_like(d_left, dtype=np.float64)
    denom = np.where(both_pos, d_left + d_right, 1.0)
    out[both_pos] = (2.0 * d_left[both_pos] * d_right[both_pos]) / denom[both_pos]
    return out


def compute_harmonic_face_diffusivities(
    D_cell: np.ndarray,
    domain_mask: np.ndarray | None = None,
) -> FaceDiffusivities:
    """Compute staggered 3D harmonic-mean face diffusivities with strict zero-flux BCs.

    All outer grid boundary faces and all interfaces adjacent to non-domain voxels
    (skull exterior, CSF/ventricles with D_csf=0, or resection cavities) are set
    strictly to 0.0, enforcing n . (D grad c) = 0 everywhere on dOmega.
    """
    d_arr = np.asarray(D_cell, dtype=np.float64)
    if d_arr.ndim != 3 or any(n < 2 for n in d_arr.shape):
        raise ValueError(f"D_cell must be a 3D array with each dimension >= 2, got {d_arr.shape}.")
    if not np.all(np.isfinite(d_arr)) or np.any(d_arr < 0.0):
        raise ValueError("D_cell must contain finite non-negative diffusivities.")

    if domain_mask is not None:
        dom = np.asarray(domain_mask, dtype=bool)
        if dom.shape != d_arr.shape:
            raise ValueError(f"domain_mask shape {dom.shape} must match D_cell shape {d_arr.shape}.")
        d_eff = np.where(dom, d_arr, 0.0)
    else:
        d_eff = d_arr

    nx, ny, nz = d_eff.shape
    dx_faces = np.zeros((nx + 1, ny, nz), dtype=np.float64)
    dy_faces = np.zeros((nx, ny + 1, nz), dtype=np.float64)
    dz_faces = np.zeros((nx, ny, nz + 1), dtype=np.float64)

    dx_faces[1:-1, :, :] = _harmonic_pair(d_eff[:-1, :, :], d_eff[1:, :, :])
    dy_faces[:, 1:-1, :] = _harmonic_pair(d_eff[:, :-1, :], d_eff[:, 1:, :])
    dz_faces[:, :, 1:-1] = _harmonic_pair(d_eff[:, :, :-1], d_eff[:, :, 1:])

    return FaceDiffusivities(Dx=dx_faces, Dy=dy_faces, Dz=dz_faces)


def build_brain_geometry(
    wm_mask: np.ndarray,
    gm_mask: np.ndarray,
    csf_mask: np.ndarray | None = None,
    *,
    spacing: tuple[float, float, float] = (2.0, 2.0, 2.0),
    affine: np.ndarray | None = None,
    d_gray: float = DEFAULT_D_GRAY,
    d_white: float | None = None,
    d_csf: float = DEFAULT_D_CSF,
) -> BrainGeometry:
    """Assemble a complete BrainGeometry object from 3D boolean tissue masks."""
    wm = np.asarray(wm_mask, dtype=bool).copy()
    gm = np.asarray(gm_mask, dtype=bool).copy()
    if wm.ndim != 3 or gm.shape != wm.shape:
        raise ValueError("wm_mask and gm_mask must be 3D arrays of identical shape.")
    csf = np.zeros_like(wm) if csf_mask is None else np.asarray(csf_mask, dtype=bool).copy()
    if csf.shape != wm.shape:
        raise ValueError("csf_mask shape must match wm_mask shape.")

    # Enforce mutually exclusive tissue compartments (CSF > WM > GM priority)
    wm = wm & (~csf)
    gm = gm & (~csf) & (~wm)
    cavity = np.zeros_like(wm)
    domain = (wm | gm) & (~csf)

    sp = _validate_positive_spacing(spacing)
    dg = _validate_nonneg_diffusivity("d_gray", d_gray)
    dw = (DEFAULT_WM_GM_RATIO * dg) if d_white is None else _validate_nonneg_diffusivity("d_white", d_white)
    dc = _validate_nonneg_diffusivity("d_csf", d_csf)
    if dc != 0.0:
        raise ValueError("Strict CSF zero-flux boundary condition requires d_csf == 0.0.")

    if affine is None:
        aff = np.diag([sp[0], sp[1], sp[2], 1.0]).astype(np.float64)
    else:
        aff = np.asarray(affine, dtype=np.float64).copy()
        if aff.shape != (4, 4):
            raise ValueError(f"affine must have shape (4, 4), got {aff.shape}.")

    d_cell = compute_cell_diffusivity(wm, gm, csf, cavity_mask=cavity, d_gray=dg, d_white=dw, d_csf=dc)
    faces = compute_harmonic_face_diffusivities(d_cell, domain)
    return BrainGeometry(
        wm_mask=wm,
        gm_mask=gm,
        csf_mask=csf,
        cavity_mask=cavity,
        domain_mask=domain,
        spacing=sp,
        affine=aff,
        d_white=dw,
        d_gray=dg,
        d_csf=dc,
        D_cell=d_cell,
        faces=faces,
    )


def generate_spherical_brain_phantom(
    shape: tuple[int, int, int] = (64, 64, 64),
    spacing: tuple[float, float, float] = (2.0, 2.0, 2.0),
    *,
    r_csf: float = 12.0,
    r_wm: float = 42.0,
    r_gm: float = 56.0,
    center_mm: tuple[float, float, float] | None = None,
    d_gray: float = DEFAULT_D_GRAY,
    d_white: float | None = None,
) -> BrainGeometry:
    """Generate a synthetic 3D concentric spherical brain phantom.

    Concentric anatomical shells about `center_mm` (default: physical center of grid):
        - Inner CSF ventricle sphere:    r <= r_csf           (D_csf = 0.0, zero-flux)
        - White matter core shell:       r_csf < r <= r_wm    (D_white = 5 * D_gray)
        - Cortical gray matter shell:    r_wm < r <= r_gm     (D_gray = 0.01 mm^2/day)
        - Outer skull / exterior space:  r > r_gm             (D_skull = 0.0, zero-flux)
    """
    if len(shape) != 3 or any(int(n) < 8 for n in shape):
        raise ValueError(f"shape must be a 3-tuple of ints >= 8, got {shape!r}.")
    nx, ny, nz = int(shape[0]), int(shape[1]), int(shape[2])
    dx, dy, dz = _validate_positive_spacing(spacing)
    if not (0.0 <= r_csf < r_wm < r_gm):
        raise ValueError(f"Radii must satisfy 0 <= r_csf < r_wm < r_gm, got ({r_csf}, {r_wm}, {r_gm}).")

    x = (np.arange(nx, dtype=np.float64) + 0.5) * dx
    y = (np.arange(ny, dtype=np.float64) + 0.5) * dy
    z = (np.arange(nz, dtype=np.float64) + 0.5) * dz
    cx, cy, cz = (
        (0.5 * nx * dx, 0.5 * ny * dy, 0.5 * nz * dz)
        if center_mm is None
        else (float(center_mm[0]), float(center_mm[1]), float(center_mm[2]))
    )

    xx, yy, zz = np.meshgrid(x - cx, y - cy, z - cz, indexing="ij")
    r = np.sqrt(xx * xx + yy * yy + zz * zz)

    csf_mask = r <= r_csf
    wm_mask = (r > r_csf) & (r <= r_wm)
    gm_mask = (r > r_wm) & (r <= r_gm)

    affine = np.array(
        [
            [dx, 0.0, 0.0, 0.5 * dx],
            [0.0, dy, 0.0, 0.5 * dy],
            [0.0, 0.0, dz, 0.5 * dz],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return build_brain_geometry(
        wm_mask=wm_mask,
        gm_mask=gm_mask,
        csf_mask=csf_mask,
        spacing=(dx, dy, dz),
        affine=affine,
        d_gray=d_gray,
        d_white=d_white,
        d_csf=0.0,
    )


def load_nifti_tissue_masks(
    wm_path: str | Path,
    gm_path: str | Path,
    csf_path: str | Path | None = None,
    *,
    threshold: float = 0.5,
    d_gray: float = DEFAULT_D_GRAY,
    d_white: float | None = None,
) -> BrainGeometry:
    """Load 3D NIfTI (.nii / .nii.gz) White Matter, Gray Matter, and CSF masks via nibabel.

    Supports binary masks or probabilistic tissue segmentation maps (thresholded at
    `threshold`, assigning ambiguous overlapping voxels to the higher-probability tissue).
    """
    wm_img = nib.load(str(Path(wm_path)))
    gm_img = nib.load(str(Path(gm_path)))
    wm_data = np.asarray(wm_img.get_fdata(), dtype=np.float64)
    gm_data = np.asarray(gm_img.get_fdata(), dtype=np.float64)
    if wm_data.ndim != 3 or gm_data.shape != wm_data.shape:
        raise ValueError(f"WM and GM NIfTI volumes must have matching 3D shapes, got {wm_data.shape} vs {gm_data.shape}.")

    if csf_path is not None:
        csf_img = nib.load(str(Path(csf_path)))
        csf_data = np.asarray(csf_img.get_fdata(), dtype=np.float64)
        if csf_data.shape != wm_data.shape:
            raise ValueError(f"CSF NIfTI shape {csf_data.shape} does not match WM shape {wm_data.shape}.")
    else:
        csf_data = np.zeros_like(wm_data)

    thr = float(threshold)
    csf_mask = (csf_data >= thr) & (csf_data >= wm_data) & (csf_data >= gm_data)
    wm_mask = (~csf_mask) & (wm_data >= thr) & (wm_data >= gm_data)
    gm_mask = (~csf_mask) & (~wm_mask) & (gm_data >= thr)

    zooms = wm_img.header.get_zooms()[:3]
    spacing = (float(zooms[0]), float(zooms[1]), float(zooms[2]))
    return build_brain_geometry(
        wm_mask=wm_mask,
        gm_mask=gm_mask,
        csf_mask=csf_mask,
        spacing=spacing,
        affine=np.asarray(wm_img.affine, dtype=np.float64),
        d_gray=d_gray,
        d_white=d_white,
        d_csf=0.0,
    )


def save_nifti_tissue_masks(
    geometry: BrainGeometry,
    output_dir: str | Path,
    prefix: str = "phantom",
) -> dict[str, Path]:
    """Save BrainGeometry tissue masks (WM, GM, CSF) as compressed 3D NIfTI (.nii.gz) files."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "wm": out_dir / f"{prefix}_wm.nii.gz",
        "gm": out_dir / f"{prefix}_gm.nii.gz",
        "csf": out_dir / f"{prefix}_csf.nii.gz",
    }
    for key, mask in (("wm", geometry.wm_mask), ("gm", geometry.gm_mask), ("csf", geometry.csf_mask)):
        img = nib.Nifti1Image(mask.astype(np.uint8), geometry.affine)
        nib.save(img, str(paths[key]))
    return paths
