"""Batch Cohort Evaluation: BM-002 Heterogeneous Therapy vs BM-001 Isotropic Baseline.

Evaluates longitudinal GBM recurrence prediction accuracy across all preprocessed
patients in `data/preprocessed/`, comparing:
    - `BM002_Heterogeneous_Therapy`: 3D anisotropic WM/GM diffusivity (`D_gray = 0.2 * D_white`),
      strict zero-flux CSF/cavity Neumann boundaries, and recorded Stupp RT/TMZ schedule.
    - `BM001_Isotropic_Baseline`: Homogeneous constant-diffusion Fisher-KPP baseline.

Outputs:
    1. `results/bm003_benchmark_summary.csv`: Per-patient and cohort-wide (`COHORT_MEAN`,
       `COHORT_STD`) metrics (`fitted_D_white`, `fitted_rho`, `D_over_rho_mm2`,
       `t1gd_dice`, `flair_dice`, `t1gd_hd95_mm`, `flair_hd95_mm`).
    2. `results/bm003_recurrence_comparison.png`: 300-DPI clinical MRI contour overlay
       comparing predicted vs ground-truth T1Gd and T2-FLAIR recurrence margins.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from bm003_mri_benchmark.fit_patient import (
    CARRYING_CAPACITY_K,
    FLAIR_THRESHOLD_FRAC,
    T1GD_THRESHOLD_FRAC,
    PatientFitResult,
    fit_cohort_parallel,
    load_preprocessed_patient,
)
from bm003_mri_benchmark.preprocess_cohort import DEFAULT_PREPROCESSED_DIR

DEFAULT_CSV_OUT = PROJECT_ROOT / "results" / "bm003_benchmark_summary.csv"
DEFAULT_FIG_OUT = PROJECT_ROOT / "results" / "bm003_recurrence_comparison.png"


def build_summary_dataframe(
    bm002_results: list[PatientFitResult],
    bm001_results: list[PatientFitResult],
) -> pd.DataFrame:
    """Assemble per-patient and cohort-wide mean/std benchmark summary DataFrame."""
    rows: list[dict[str, Any]] = []
    by_pid_001 = {r.patient_id: r for r in bm001_results}

    for r2 in bm002_results:
        for r in (r2, by_pid_001[r2.patient_id]):
            rows.append(
                {
                    "record_type": "PATIENT",
                    "patient_id": r.patient_id,
                    "model": r.model_name,
                    "fitted_D_white_mm2_day": round(r.fitted_d_white, 6),
                    "fitted_rho_per_day": round(r.fitted_rho, 6),
                    "D_over_rho_mm2": round(r.d_over_rho_mm2, 4),
                    "t1gd_dice": round(r.t1gd_dice, 4),
                    "flair_dice": round(r.flair_dice, 4),
                    "composite_dice": round(r.composite_dice, 4),
                    "t1gd_hd95_mm": round(r.t1gd_hd95_mm, 3),
                    "flair_hd95_mm": round(r.flair_hd95_mm, 3),
                    "runtime_seconds": round(r.runtime_seconds, 2),
                }
            )

    df_patients = pd.DataFrame(rows)
    metric_cols = [
        "fitted_D_white_mm2_day",
        "fitted_rho_per_day",
        "D_over_rho_mm2",
        "t1gd_dice",
        "flair_dice",
        "composite_dice",
        "t1gd_hd95_mm",
        "flair_hd95_mm",
        "runtime_seconds",
    ]

    summary_rows: list[dict[str, Any]] = []
    for model_label in ("BM002_Heterogeneous_Therapy", "BM001_Isotropic_Baseline"):
        sub = df_patients[df_patients["model"] == model_label]
        mean_row: dict[str, Any] = {
            "record_type": "COHORT_MEAN",
            "patient_id": "ALL_PATIENTS_MEAN",
            "model": model_label,
        }
        std_row: dict[str, Any] = {
            "record_type": "COHORT_STD",
            "patient_id": "ALL_PATIENTS_STD",
            "model": model_label,
        }
        for col in metric_cols:
            mean_row[col] = round(float(sub[col].mean()), 4)
            std_row[col] = round(float(sub[col].std(ddof=0)), 4)
        summary_rows.extend((mean_row, std_row))

    return pd.concat([df_patients, pd.DataFrame(summary_rows)], ignore_index=True)


def render_recurrence_comparison_figure(
    patient_dirs: list[Path],
    bm002_results: list[PatientFitResult],
    bm001_results: list[PatientFitResult],
    output_path: Path = DEFAULT_FIG_OUT,
) -> Path:
    """Render 300-DPI follow-up MRI contour comparison (BM-002 vs BM-001 vs Ground Truth)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    n_pat = len(patient_dirs)
    res002_map = {r.patient_id: r for r in bm002_results}
    res001_map = {r.patient_id: r for r in bm001_results}
    K = CARRYING_CAPACITY_K

    fig_height = max(11.5, 3.35 * n_pat + 3.2)
    fig = plt.figure(figsize=(15.0, fig_height), facecolor="#0b0f19")
    gs = GridSpec(
        n_pat + 1,
        3,
        figure=fig,
        height_ratios=[1.0] * n_pat + [0.82],
        hspace=0.28,
        wspace=0.14,
    )

    fig.suptitle(
        "MoLab-BM-003 Longitudinal MRI Benchmark: Predicted Day-90 Recurrence vs Ground-Truth MRI",
        color="#f8fafc",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    for row_idx, pdir in enumerate(patient_dirs):
        pdata = load_preprocessed_patient(pdir)
        pid = pdata["patient_id"]
        r2 = res002_map[pid]
        r1 = res001_map[pid]

        c_bm002 = np.load(pdir / "fit_bm002_het.npz")["c_pred"]
        c_bm001 = np.load(pdir / "fit_bm001_iso.npz")["c_pred"]
        cav = pdata["cavity_mask"]
        dx, dy, dz = pdata["spacing"]
        nx, ny, _ = cav.shape
        extent = [0.0, nx * dx, 0.0, ny * dy]

        # Select axial slice maximizing ground-truth follow-up enhancing + FLAIR area
        slice_scores = np.sum(pdata["followup_enh"], axis=(0, 1)) * 3 + np.sum(
            pdata["followup_ede"], axis=(0, 1)
        )
        iz = int(np.argmax(slice_scores))
        z_mm = (iz + 0.5) * dz

        # Column 0: Baseline Post-Op T1Gd + Cavity & Residual
        ax0 = fig.add_subplot(gs[row_idx, 0])
        ax0.set_facecolor("#0b0f19")
        ax0.imshow(
            pdata["baseline_t1gd"][:, :, iz].T,
            origin="lower",
            extent=extent,
            cmap="gray",
            vmin=10.0,
            vmax=185.0,
        )
        if np.any(cav[:, :, iz]):
            ax0.contour(
                cav[:, :, iz].T.astype(float),
                levels=[0.5],
                extent=extent,
                origin="lower",
                colors=["#2dd4bf"],
                linewidths=1.3,
                linestyles=":",
            )
        if np.any(pdata["baseline_ede"][:, :, iz]):
            ax0.contour(
                pdata["baseline_ede"][:, :, iz].T.astype(float),
                levels=[0.5],
                extent=extent,
                origin="lower",
                colors=["#38bdf8"],
                linewidths=1.1,
                linestyles="--",
            )
        if np.any(pdata["baseline_enh"][:, :, iz]):
            ax0.contour(
                pdata["baseline_enh"][:, :, iz].T.astype(float),
                levels=[0.5],
                extent=extent,
                origin="lower",
                colors=["#fde047"],
                linewidths=1.2,
            )
        if row_idx == 0:
            ax0.set_title("Baseline Post-Op T1Gd\n(Day 0 Cavity & Residual)", color="#f1f5f9", fontsize=10.5, fontweight="bold", pad=7)
        ax0.set_ylabel(f"{pid}\nAxial z = {z_mm:.0f} mm", color="#e2e8f0", fontsize=9.5, fontweight="bold")

        # Column 1: Day-90 Follow-Up T1Gd + Enhancing Margin (c > 0.80 K)
        ax1 = fig.add_subplot(gs[row_idx, 1])
        ax1.set_facecolor("#0b0f19")
        ax1.imshow(
            pdata["followup_t1gd"][:, :, iz].T,
            origin="lower",
            extent=extent,
            cmap="gray",
            vmin=10.0,
            vmax=185.0,
        )
        gt_t1_sl = pdata["followup_enh"][:, :, iz].T.astype(float)
        p2_t1_sl = ((c_bm002[:, :, iz] > T1GD_THRESHOLD_FRAC * K) & (~cav[:, :, iz])).T.astype(float)
        p1_t1_sl = ((c_bm001[:, :, iz] > T1GD_THRESHOLD_FRAC * K) & (~cav[:, :, iz])).T.astype(float)

        if np.any(cav[:, :, iz]):
            ax1.contour(cav[:, :, iz].T.astype(float), levels=[0.5], extent=extent, origin="lower", colors=["#2dd4bf"], linewidths=1.0, linestyles=":")
        if np.max(gt_t1_sl) > 0.5:
            ax1.contour(gt_t1_sl, levels=[0.5], extent=extent, origin="lower", colors=["#4ade80"], linewidths=1.8)
        if np.max(p1_t1_sl) > 0.5:
            ax1.contour(p1_t1_sl, levels=[0.5], extent=extent, origin="lower", colors=["#fb7185"], linewidths=1.35, linestyles="--")
        if np.max(p2_t1_sl) > 0.5:
            ax1.contour(p2_t1_sl, levels=[0.5], extent=extent, origin="lower", colors=["#facc15"], linewidths=1.5)

        if row_idx == 0:
            ax1.set_title("Follow-Up Day-90 T1Gd\nEnhancing Margin (c > 0.80 K)", color="#f1f5f9", fontsize=10.5, fontweight="bold", pad=7)
        ax1.text(
            0.03,
            0.05,
            f"BM-002 DSC={r2.t1gd_dice:.3f} (HD95={r2.t1gd_hd95_mm:.1f}mm)\n"
            f"BM-001 DSC={r1.t1gd_dice:.3f} (HD95={r1.t1gd_hd95_mm:.1f}mm)",
            transform=ax1.transAxes,
            color="#f8fafc",
            fontsize=7.8,
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "#0f172a", "alpha": 0.82, "edgecolor": "#334155"},
        )

        # Column 2: Day-90 Follow-Up T2-FLAIR + Infiltration Margin (c > 0.16 K)
        ax2 = fig.add_subplot(gs[row_idx, 2])
        ax2.set_facecolor("#0b0f19")
        ax2.imshow(
            pdata["followup_flair"][:, :, iz].T,
            origin="lower",
            extent=extent,
            cmap="gray",
            vmin=10.0,
            vmax=185.0,
        )
        gt_fl_sl = pdata["followup_ede"][:, :, iz].T.astype(float)
        p2_fl_sl = ((c_bm002[:, :, iz] > FLAIR_THRESHOLD_FRAC * K) & (~cav[:, :, iz])).T.astype(float)
        p1_fl_sl = ((c_bm001[:, :, iz] > FLAIR_THRESHOLD_FRAC * K) & (~cav[:, :, iz])).T.astype(float)

        if np.any(cav[:, :, iz]):
            ax2.contour(cav[:, :, iz].T.astype(float), levels=[0.5], extent=extent, origin="lower", colors=["#2dd4bf"], linewidths=1.0, linestyles=":")
        if np.max(gt_fl_sl) > 0.5:
            ax2.contour(gt_fl_sl, levels=[0.5], extent=extent, origin="lower", colors=["#4ade80"], linewidths=1.8)
        if np.max(p1_fl_sl) > 0.5:
            ax2.contour(p1_fl_sl, levels=[0.5], extent=extent, origin="lower", colors=["#fb7185"], linewidths=1.35, linestyles="--")
        if np.max(p2_fl_sl) > 0.5:
            ax2.contour(p2_fl_sl, levels=[0.5], extent=extent, origin="lower", colors=["#38bdf8"], linewidths=1.5)

        if row_idx == 0:
            ax2.set_title("Follow-Up Day-90 T2-FLAIR\nInfiltration Margin (c > 0.16 K)", color="#f1f5f9", fontsize=10.5, fontweight="bold", pad=7)
        ax2.text(
            0.03,
            0.05,
            f"BM-002 DSC={r2.flair_dice:.3f} (HD95={r2.flair_hd95_mm:.1f}mm)\n"
            f"BM-001 DSC={r1.flair_dice:.3f} (HD95={r1.flair_hd95_mm:.1f}mm)",
            transform=ax2.transAxes,
            color="#f8fafc",
            fontsize=7.8,
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "#0f172a", "alpha": 0.82, "edgecolor": "#334155"},
        )

        for ax in (ax0, ax1, ax2):
            ax.tick_params(colors="#94a3b8", labelsize=7.5)
            for sp_line in ax.spines.values():
                sp_line.set_edgecolor("#334155")

    # Legend banner across middle
    legend_handles = [
        Line2D([0], [0], color="#4ade80", lw=2.0, label="Ground-Truth Follow-Up Margin"),
        Line2D([0], [0], color="#facc15", lw=1.8, label="BM-002 Pred T1Gd (Heterogeneous + Stupp)"),
        Line2D([0], [0], color="#38bdf8", lw=1.8, label="BM-002 Pred FLAIR (Heterogeneous + Stupp)"),
        Line2D([0], [0], color="#fb7185", lw=1.6, ls="--", label="BM-001 Pred (Isotropic Constant-D Baseline)"),
        Line2D([0], [0], color="#2dd4bf", lw=1.4, ls=":", label="Zero-Flux Resection Cavity"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.955),
        ncol=3,
        fontsize=8.5,
        facecolor="#0f172a",
        edgecolor="#334155",
        labelcolor="#f1f5f9",
    )

    # Bottom Row: Quantitative Cohort Comparison (Dice & HD95)
    pids = [r.patient_id for r in bm002_results]
    x_pos = np.arange(len(pids), dtype=np.float64)
    w = 0.34

    ax_dice = fig.add_subplot(gs[n_pat, 0:2])
    ax_dice.set_facecolor("#111827")
    ax_dice.bar(x_pos - w / 2, [res002_map[p].composite_dice for p in pids], width=w, color="#38bdf8", label="BM-002 Heterogeneous Therapy (Composite DSC)")
    ax_dice.bar(x_pos + w / 2, [res001_map[p].composite_dice for p in pids], width=w, color="#fb7185", label="BM-001 Isotropic Baseline (Composite DSC)")
    ax_dice.set_xticks(x_pos)
    ax_dice.set_xticklabels(pids, color="#e2e8f0", fontsize=9)
    ax_dice.set_ylim(0.0, 1.05)
    ax_dice.set_ylabel("Composite Dice (T1Gd + FLAIR)", color="#e2e8f0", fontsize=9.5)
    ax_dice.set_title("Per-Patient Spatial Overlap Accuracy (Higher = Better)", color="#f1f5f9", fontsize=10.5, fontweight="bold")
    ax_dice.grid(True, axis="y", color="#1f2937", linewidth=0.7)
    ax_dice.tick_params(colors="#94a3b8", labelsize=8.5)
    ax_dice.legend(loc="lower right", fontsize=8.2, facecolor="#0f172a", edgecolor="#334155", labelcolor="#f1f5f9")
    for sp_line in ax_dice.spines.values():
        sp_line.set_edgecolor("#334155")

    ax_hd = fig.add_subplot(gs[n_pat, 2])
    ax_hd.set_facecolor("#111827")
    ax_hd.bar(x_pos - w / 2, [res002_map[p].flair_hd95_mm for p in pids], width=w, color="#2dd4bf", label="BM-002 FLAIR HD95")
    ax_hd.bar(x_pos + w / 2, [res001_map[p].flair_hd95_mm for p in pids], width=w, color="#f97316", label="BM-001 FLAIR HD95")
    ax_hd.set_xticks(x_pos)
    ax_hd.set_xticklabels([p.split("-")[0] for p in pids], color="#e2e8f0", fontsize=8.5)
    ax_hd.set_ylabel("HD95 Boundary Error [mm]", color="#e2e8f0", fontsize=9.5)
    ax_hd.set_title("95% Hausdorff Distance (Lower = Better)", color="#f1f5f9", fontsize=10.5, fontweight="bold")
    ax_hd.grid(True, axis="y", color="#1f2937", linewidth=0.7)
    ax_hd.tick_params(colors="#94a3b8", labelsize=8.5)
    ax_hd.legend(loc="upper right", fontsize=8.0, facecolor="#0f172a", edgecolor="#334155", labelcolor="#f1f5f9")
    for sp_line in ax_hd.spines.values():
        sp_line.set_edgecolor("#334155")

    fig.savefig(str(output_path), dpi=300, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return output_path


def run_benchmark_evaluation(
    preprocessed_dir: Path = DEFAULT_PREPROCESSED_DIR,
    csv_out: Path = DEFAULT_CSV_OUT,
    fig_out: Path = DEFAULT_FIG_OUT,
    *,
    n_trials: int = 24,
    max_workers: int = 3,
) -> pd.DataFrame:
    """Fit BM-002 & BM-001 across all preprocessed patients and export CSV + PNG."""
    patient_dirs = sorted(
        d for d in preprocessed_dir.iterdir()
        if d.is_dir() and (d / "patient_metadata.json").exists()
    )
    if not patient_dirs:
        raise FileNotFoundError(
            f"No preprocessed patient folders found in {preprocessed_dir}. "
            "Run `preprocess_cohort.py --generate-mock-cohort` first."
        )

    print(f"[BM-003 Benchmark] Evaluating {len(patient_dirs)} longitudinal patient(s) ({n_trials} Optuna TPE trials/model)...")
    bm002_results = fit_cohort_parallel(
        patient_dirs, n_trials=n_trials, isotropic_baseline=False, max_workers=max_workers, seed=42
    )
    bm001_results = fit_cohort_parallel(
        patient_dirs, n_trials=n_trials, isotropic_baseline=True, max_workers=max_workers, seed=142
    )

    df_summary = build_summary_dataframe(bm002_results, bm001_results)
    csv_out.parent.mkdir(parents=True, exist_ok=True)
    df_summary.to_csv(csv_out, index=False)

    json_out = csv_out.with_suffix(".json")
    json_out.write_text(
        json.dumps({"records": df_summary.to_dict(orient="records")}, indent=2) + "\n",
        encoding="utf-8",
    )

    render_recurrence_comparison_figure(patient_dirs, bm002_results, bm001_results, output_path=fig_out)
    return df_summary


def main() -> None:
    """CLI entry point for longitudinal GBM cohort benchmarking."""
    parser = argparse.ArgumentParser(
        description="MoLab-BM-003 Batch Cohort Evaluation & Recurrence Contour Visualization"
    )
    parser.add_argument("--preprocessed-dir", type=Path, default=DEFAULT_PREPROCESSED_DIR)
    parser.add_argument("--csv-out", type=Path, default=DEFAULT_CSV_OUT)
    parser.add_argument("--fig-out", type=Path, default=DEFAULT_FIG_OUT)
    parser.add_argument("--n-trials", type=int, default=24)
    parser.add_argument("--max-workers", type=int, default=3)
    args = parser.parse_args()

    df = run_benchmark_evaluation(
        preprocessed_dir=args.preprocessed_dir,
        csv_out=args.csv_out,
        fig_out=args.fig_out,
        n_trials=args.n_trials,
        max_workers=args.max_workers,
    )
    print("\n" + "=" * 92)
    print("MoLab-BM-003 Longitudinal MRI Benchmark Summary")
    print("=" * 92)
    print(df.to_string(index=False))
    print("=" * 92)
    print(f"[Saved CSV] -> {args.csv_out}")
    print(f"[Saved PNG] -> {args.fig_out}")


if __name__ == "__main__":
    main()
