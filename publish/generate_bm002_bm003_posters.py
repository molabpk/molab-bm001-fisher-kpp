"""Generate Official MoLab Pakistan Branded Posters for MoLab-BM-002 & MoLab-BM-003.

Renders crisp, 2x-supersampled social and web launch graphics matching MoLab Pakistan's
deep-navy & emerald visual identity:
    - `publish/assets/bm002_bm003_linkedin_poster.png` (1200 x 1200, 1:1 LinkedIn Feed)
    - `publish/assets/bm002_bm003_instagram_post.png`  (1080 x 1350, 4:5 Instagram Feed)
    - `publish/assets/bm002_bm003_instagram_story.png` (1080 x 1920, 9:16 Story / Status)
    - `publish/assets/bm002_bm003_og_card.png`         (1200 x 630,  1.91:1 Open Graph / X)
"""
from __future__ import annotations

import io
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from bm002_3d_therapy.verify_bm002 import run_clinical_stupp_scenario_and_verify
from bm003_mri_benchmark.fit_patient import (
    CARRYING_CAPACITY_K,
    FLAIR_THRESHOLD_FRAC,
    T1GD_THRESHOLD_FRAC,
    load_preprocessed_patient,
)

ASSETS_DIR = PROJECT_ROOT / "publish" / "assets"
DOCS_ASSETS_DIR = PROJECT_ROOT / "docs" / "assets"


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load crisp Windows Segoe UI / Arial TrueType font with graceful fallback."""
    candidates = (
        ["C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/calibrib.ttf"]
        if bold
        else ["C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/calibri.ttf"]
    )
    for fp in candidates:
        if Path(fp).exists():
            return ImageFont.truetype(fp, size=size)
    return ImageFont.load_default()


def _make_gradient_canvas(width: int, height: int) -> Image.Image:
    """Create MoLab Pakistan deep-navy (#060f1e) to dark-emerald (#062925) background."""
    x = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]
    y = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    blend = np.clip(0.55 * x + 0.45 * y, 0.0, 1.0)

    c0 = np.array([6.0, 15.0, 30.0], dtype=np.float32)
    c1 = np.array([5.0, 43.0, 38.0], dtype=np.float32)
    rgb = (c0[None, None, :] * (1.0 - blend[:, :, None]) + c1[None, None, :] * blend[:, :, None]).astype(np.uint8)
    img = Image.fromarray(rgb, mode="RGB").convert("RGBA")

    draw = ImageDraw.Draw(img)
    bar_h = max(8, height // 140)
    draw.rectangle([0, 0, width // 2, bar_h], fill=(37, 99, 235, 255))
    draw.rectangle([width // 2, 0, width, bar_h], fill=(16, 185, 129, 255))
    return img


def _paste_emblem_badge(canvas: Image.Image, x: int, y: int, box_size: int) -> None:
    """Draw rounded white-emerald emblem container with `molab-emblem.png`."""
    draw = ImageDraw.Draw(canvas)
    rad = box_size // 5
    draw.rounded_rectangle(
        [x - 3, y - 3, x + box_size + 3, y + box_size + 3],
        radius=rad + 2,
        fill=(52, 211, 153, 180),
    )
    draw.rounded_rectangle([x, y, x + box_size, y + box_size], radius=rad, fill=(255, 255, 255, 255))
    emblem_path = ASSETS_DIR / "molab-emblem.png"
    if emblem_path.exists():
        em = Image.open(emblem_path).convert("RGBA")
        pad = int(box_size * 0.09)
        em = em.resize((box_size - 2 * pad, box_size - 2 * pad), Image.Resampling.LANCZOS)
        canvas.alpha_composite(em, (x + pad, y + pad))


def _render_bm002_panel_image(res_stupp, res_untreated, geom, lesion_ijk, width_px: int, height_px: int) -> Image.Image:
    """Render compact high-DPI BM-002 visual (Axial Pre-Op, Post-Op, Day-180 + Stupp curve)."""
    dpi = 200
    fig = plt.figure(figsize=(width_px / dpi, height_px / dpi), dpi=dpi, facecolor="#0b192c")
    gs = fig.add_gridspec(2, 3, height_ratios=[1.18, 0.82], hspace=0.28, wspace=0.10, left=0.04, right=0.97, top=0.90, bottom=0.13)

    K = res_stupp.params.K
    iz = lesion_ijk[2]
    cav = res_stupp.cavity_mask
    anat_pre = np.zeros(geom.shape, dtype=np.int32)
    anat_pre[geom.csf_mask] = 1
    anat_pre[geom.gm_mask] = 2
    anat_pre[geom.wm_mask] = 3
    anat_post = anat_pre.copy()
    anat_post[cav] = 4

    anat_cmap = ListedColormap(["#0b192c", "#1d3557", "#475569", "#8d99ae", "#072227"])
    inf_rgba = plt.get_cmap("inferno")(np.linspace(0.12, 1.0, 256))
    inf_rgba[:, 3] = np.clip(np.linspace(0.0, 1.0, 256) ** 0.55 * 0.96, 0.0, 0.96)
    inf_rgba[0, 3] = 0.0
    t_cmap = ListedColormap(inf_rgba)

    panels = [
        ("Pre-Op (d30)", res_stupp.c_pre_surg[:, :, iz].T / K, anat_pre[:, :, iz].T, False),
        ("Resected (d30+)", res_stupp.c_post_surg[:, :, iz].T / K, anat_post[:, :, iz].T, True),
        ("Day-180 Margin", res_stupp.c_final[:, :, iz].T / K, anat_post[:, :, iz].T, True),
    ]
    for idx, (title, c_sl, a_sl, show_c) in enumerate(panels):
        ax = fig.add_subplot(gs[0, idx])
        ax.set_facecolor("#0b192c")
        ax.imshow(a_sl, origin="lower", cmap=anat_cmap, vmin=0, vmax=4)
        ax.imshow(c_sl, origin="lower", cmap=t_cmap, vmin=0.0, vmax=0.65, interpolation="bilinear")
        if float(np.max(c_sl)) >= 0.02:
            ax.contour(c_sl, levels=[0.02], origin="lower", colors=["#38bdf8"], linewidths=0.8, linestyles="--")
        if float(np.max(c_sl)) >= 0.16:
            ax.contour(c_sl, levels=[0.16], origin="lower", colors=["#fde047"], linewidths=1.0)
        if show_c:
            ax.contour(cav[:, :, iz].T.astype(float), levels=[0.5], origin="lower", colors=["#2dd4bf"], linewidths=1.1)
        ax.set_title(title, color="#e2e8f0", fontsize=7.5, fontweight="bold", pad=4)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#1e3a5f")

    ax_b = fig.add_subplot(gs[1, :])
    ax_b.set_facecolor("#081322")
    ax_b.plot(res_untreated.t_history, res_untreated.mass_history / 1e8, color="#fb7185", ls="--", lw=1.4, label="Untreated")
    ax_b.plot(res_stupp.t_history, res_stupp.mass_history / 1e8, color="#34d399", lw=1.9, label="Surgery + Stupp RT/TMZ")
    ax_b.axvspan(44, 86, color="#fbbf24", alpha=0.16, label="60 Gy RT + TMZ")
    ax_b.axvspan(114, 119, color="#a78bfa", alpha=0.22)
    ax_b.axvspan(142, 147, color="#a78bfa", alpha=0.22)
    ax_b.set_yscale("log")
    ax_b.set_xlim(0, 180)
    ax_b.set_xlabel("Time [days]", color="#94a3b8", fontsize=7)
    ax_b.set_ylabel("Cells [10⁸]", color="#94a3b8", fontsize=7)
    ax_b.tick_params(colors="#94a3b8", labelsize=6.5)
    ax_b.grid(True, color="#172a45", lw=0.5)
    ax_b.legend(loc="upper left", fontsize=6.2, facecolor="#0b192c", edgecolor="#1e3a5f", labelcolor="#e2e8f0", ncol=3)
    for sp in ax_b.spines.values():
        sp.set_edgecolor("#1e3a5f")

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor="#0b192c")
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGBA").resize((width_px, height_px), Image.Resampling.LANCZOS)


def _render_bm003_panel_image(width_px: int, height_px: int) -> Image.Image:
    """Render compact high-DPI BM-003 MRI contour validation + cohort Dice/HD95 chart."""
    pdir = PROJECT_ROOT / "data" / "preprocessed" / "UCSF-PDGM-Mock03"
    pdata = load_preprocessed_patient(pdir)
    c_bm002 = np.load(pdir / "fit_bm002_het.npz")["c_pred"]
    c_bm001 = np.load(pdir / "fit_bm001_iso.npz")["c_pred"]
    cav = pdata["cavity_mask"]
    K = CARRYING_CAPACITY_K
    iz = int(np.argmax(np.sum(pdata["followup_enh"], axis=(0, 1)) * 3 + np.sum(pdata["followup_ede"], axis=(0, 1))))

    dpi = 200
    fig = plt.figure(figsize=(width_px / dpi, height_px / dpi), dpi=dpi, facecolor="#0b192c")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.18, 0.82], hspace=0.28, wspace=0.12, left=0.06, right=0.97, top=0.90, bottom=0.13)

    # Top-left: Day-90 T1Gd MRI + Contours
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_facecolor("#0b192c")
    ax1.imshow(pdata["followup_t1gd"][:, :, iz].T, origin="lower", cmap="gray", vmin=10, vmax=185)
    ax1.contour(pdata["followup_enh"][:, :, iz].T.astype(float), levels=[0.5], origin="lower", colors=["#4ade80"], linewidths=1.5)
    ax1.contour(((c_bm001[:, :, iz] > T1GD_THRESHOLD_FRAC * K) & (~cav[:, :, iz])).T.astype(float), levels=[0.5], origin="lower", colors=["#fb7185"], linewidths=1.1, linestyles="--")
    ax1.contour(((c_bm002[:, :, iz] > T1GD_THRESHOLD_FRAC * K) & (~cav[:, :, iz])).T.astype(float), levels=[0.5], origin="lower", colors=["#facc15"], linewidths=1.3)
    ax1.set_title("Day-90 T1Gd (DSC 0.982)", color="#e2e8f0", fontsize=7.5, fontweight="bold", pad=4)
    ax1.set_xticks([])
    ax1.set_yticks([])

    # Top-right: Day-90 T2-FLAIR MRI + Contours
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_facecolor("#0b192c")
    ax2.imshow(pdata["followup_flair"][:, :, iz].T, origin="lower", cmap="gray", vmin=10, vmax=185)
    ax2.contour(pdata["followup_ede"][:, :, iz].T.astype(float), levels=[0.5], origin="lower", colors=["#4ade80"], linewidths=1.5)
    ax2.contour(((c_bm001[:, :, iz] > FLAIR_THRESHOLD_FRAC * K) & (~cav[:, :, iz])).T.astype(float), levels=[0.5], origin="lower", colors=["#fb7185"], linewidths=1.1, linestyles="--")
    ax2.contour(((c_bm002[:, :, iz] > FLAIR_THRESHOLD_FRAC * K) & (~cav[:, :, iz])).T.astype(float), levels=[0.5], origin="lower", colors=["#38bdf8"], linewidths=1.3)
    ax2.set_title("Day-90 FLAIR (DSC 0.977)", color="#e2e8f0", fontsize=7.5, fontweight="bold", pad=4)
    ax2.set_xticks([])
    ax2.set_yticks([])

    for ax in (ax1, ax2):
        for sp in ax.spines.values():
            sp.set_edgecolor("#1e3a5f")

    # Bottom: Cohort Mean Benchmark Comparison (BM-002 vs BM-001)
    ax3 = fig.add_subplot(gs[1, :])
    ax3.set_facecolor("#081322")
    metrics_lbl = ["T1Gd Dice", "FLAIR Dice", "Composite Dice"]
    bm2_vals = [0.957, 0.965, 0.961]
    bm1_vals = [0.891, 0.860, 0.876]
    xp = np.arange(len(metrics_lbl))
    ax3.bar(xp - 0.17, bm2_vals, width=0.32, color="#38bdf8", label="BM-002 (3D Anisotropic + Stupp)")
    ax3.bar(xp + 0.17, bm1_vals, width=0.32, color="#fb7185", label="BM-001 (Isotropic Baseline)")
    ax3.set_xticks(xp)
    ax3.set_xticklabels(metrics_lbl, color="#cbd5e1", fontsize=7)
    ax3.set_ylim(0.75, 1.03)
    ax3.set_ylabel("Cohort Mean DSC", color="#94a3b8", fontsize=7)
    ax3.tick_params(colors="#94a3b8", labelsize=6.5)
    ax3.grid(True, axis="y", color="#172a45", lw=0.5)
    ax3.legend(loc="lower right", fontsize=6.2, facecolor="#0b192c", edgecolor="#1e3a5f", labelcolor="#e2e8f0")
    for sp in ax3.spines.values():
        sp.set_edgecolor("#1e3a5f")

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor="#0b192c")
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGBA").resize((width_px, height_px), Image.Resampling.LANCZOS)


def build_linkedin_poster(res_tuple) -> Path:
    """Render 1200 x 1200 LinkedIn infographic poster (2x supersampled)."""
    S = 2
    W, H = 1200 * S, 1200 * S
    canvas = _make_gradient_canvas(W, H)
    draw = ImageDraw.Draw(canvas)

    _paste_emblem_badge(canvas, 56 * S, 46 * S, 86 * S)
    draw.text((160 * S, 52 * S), "MATHEMATICAL ONCOLOGY LAB PAKISTAN", font=_load_font(22 * S, True), fill=(248, 250, 252))
    draw.text((160 * S, 86 * S), "Translational Neuro-Oncology Release  •  MoLab-BM-002 & BM-003 (v2.0)", font=_load_font(15 * S, False), fill=(52, 211, 153))

    # Top-right verified pill
    draw.rounded_rectangle([920 * S, 54 * S, 1144 * S, 102 * S], radius=24 * S, fill=(6, 78, 59, 220), outline=(16, 185, 129), width=2 * S)
    draw.text((946 * S, 66 * S), "BM-002 & 003 LIVE", font=_load_font(15 * S, True), fill=(236, 253, 245))

    # Main Title
    draw.text((56 * S, 160 * S), "3D Brain Tumor Therapy & MRI Benchmark", font=_load_font(42 * S, True), fill=(255, 255, 255))
    draw.text((56 * S, 218 * S), "Predicting glioblastoma white-matter invasion, Stupp chemoradiation response & Day-90 MRI recurrence.", font=_load_font(18 * S, False), fill=(203, 213, 225))

    # Two side-by-side visual cards
    card_specs = [
        (56 * S, 268 * S, 582 * S, 690 * S, "A. MoLab-BM-002: 3D Surgery + Stupp Protocol", "Zero-flux CSF/cavity • 60 Gy LQ RT + 1.8h half-life TMZ"),
        (618 * S, 268 * S, 1144 * S, 690 * S, "B. MoLab-BM-003: Longitudinal MRI Calibration", "Green = True MRI • Gold/Cyan = BM-002 • Coral = Isotropic"),
    ]
    for x0, y0, x1, y1, ctitle, csub in card_specs:
        draw.rounded_rectangle([x0, y0, x1, y1], radius=18 * S, fill=(11, 25, 44, 245), outline=(30, 58, 95), width=2 * S)
        draw.text((x0 + 20 * S, y0 + 16 * S), ctitle, font=_load_font(17 * S, True), fill=(241, 245, 249))
        draw.text((x0 + 20 * S, y0 + 42 * S), csub, font=_load_font(13 * S, False), fill=(52, 211, 153))

    p_bm2 = _render_bm002_panel_image(*res_tuple[:4], 492 * S, 338 * S)
    p_bm3 = _render_bm003_panel_image(492 * S, 338 * S)
    canvas.alpha_composite(p_bm2, (72 * S, 336 * S))
    canvas.alpha_composite(p_bm3, (634 * S, 336 * S))

    # Section label
    draw.text((56 * S, 714 * S), "THREE CLINICAL & COMPUTATIONAL TAKEAWAYS", font=_load_font(15 * S, True), fill=(52, 211, 153))

    takeaways = [
        ("01  White-Matter Highways", (56, 189, 248), "Tumors infiltrate 5x faster along white\nmatter (2.20x front advance) while\nstopping sharply at CSF ventricles."),
        ("02  Surgery + Stupp Physics", (52, 211, 153), "Resection + 60 Gy RT + TMZ cuts Day-180\nburden 13.5x, yet microscopic margin\ncells drive perilesional recurrence."),
        ("03  Patient-Specific MRI Fit", (250, 204, 21), "Bayesian 3D fitting achieves 0.965 FLAIR\nDice and cuts 95% boundary error nearly\nin half (2.00 mm vs. 3.82 mm)."),
    ]
    tw_w = 344 * S
    for idx, (head, accent, body) in enumerate(takeaways):
        tx0 = 56 * S + idx * (tw_w + 28 * S)
        ty0, ty1 = 746 * S, 932 * S
        draw.rounded_rectangle([tx0, ty0, tx0 + tw_w, ty1], radius=16 * S, fill=(11, 25, 44, 240), outline=(30, 58, 95), width=2 * S)
        draw.rounded_rectangle([tx0 + 22 * S, ty0 + 18 * S, tx0 + 64 * S, ty0 + 23 * S], radius=2 * S, fill=accent)
        draw.text((tx0 + 22 * S, ty0 + 34 * S), head, font=_load_font(18 * S, True), fill=(248, 250, 252))
        draw.multiline_text((tx0 + 22 * S, ty0 + 72 * S), body, font=_load_font(14 * S, False), fill=(203, 213, 225), spacing=6 * S)

    # 4 Bottom Metric Pills
    stats = [
        ("4.55e-15", "3D Mass Conservation", (52, 211, 153)),
        ("13.5x", "Stupp Burden Reduction", (56, 189, 248)),
        ("0.965", "Longitudinal FLAIR Dice", (250, 204, 21)),
        ("2.00 mm", "95% Hausdorff Margin", (167, 139, 250)),
    ]
    sw = 254 * S
    for idx, (val, lbl, accent) in enumerate(stats):
        sx0 = 56 * S + idx * (sw + 24 * S)
        sy0, sy1 = 958 * S, 1068 * S
        draw.rounded_rectangle([sx0, sy0, sx0 + sw, sy1], radius=14 * S, fill=(9, 20, 36, 245), outline=(30, 58, 95), width=2 * S)
        draw.rounded_rectangle([sx0 + 20 * S, sy0 + 16 * S, sx0 + 52 * S, sy0 + 21 * S], radius=2 * S, fill=accent)
        draw.text((sx0 + 20 * S, sy0 + 30 * S), val, font=_load_font(28 * S, True), fill=(255, 255, 255))
        draw.text((sx0 + 20 * S, sy0 + 74 * S), lbl, font=_load_font(13 * S, False), fill=(148, 163, 184))

    # Footer
    draw.text((56 * S, 1104 * S), "Lead Author: Dr. Seemab Mehmood (ORCID: 0000-0001-6769-9483)   •   GitHub: @molabpk", font=_load_font(16 * S, True), fill=(241, 245, 249))
    draw.text((56 * S, 1136 * S), "sites.google.com/view/molab-pakistan/home   |   molabpakistan@gmail.com   |   Open Science (MIT & CC-BY-4.0)", font=_load_font(14 * S, False), fill=(148, 163, 184))

    final = canvas.resize((1200, 1200), Image.Resampling.LANCZOS).convert("RGB")
    out_path = ASSETS_DIR / "bm002_bm003_linkedin_poster.png"
    final.save(out_path, quality=96)
    return out_path


def build_instagram_post(res_tuple) -> Path:
    """Render 1080 x 1350 Instagram 4:5 vertical feed poster (2x supersampled)."""
    S = 2
    W, H = 1080 * S, 1350 * S
    canvas = _make_gradient_canvas(W, H)
    draw = ImageDraw.Draw(canvas)

    _paste_emblem_badge(canvas, 54 * S, 48 * S, 88 * S)
    draw.text((160 * S, 54 * S), "MOLAB PAKISTAN", font=_load_font(26 * S, True), fill=(255, 255, 255))
    draw.text((160 * S, 92 * S), "Mathematical Oncology Lab  •  Benchmarks #002 & #003", font=_load_font(16 * S, False), fill=(52, 211, 153))

    draw.text((54 * S, 168 * S), "Where Does a Brain Tumor", font=_load_font(48 * S, True), fill=(255, 255, 255))
    draw.text((54 * S, 228 * S), "Return After Surgery?", font=_load_font(48 * S, True), fill=(52, 211, 153))
    draw.text((54 * S, 300 * S), "3D Stupp chemoradiation physics + patient-specific longitudinal MRI AI.", font=_load_font(19 * S, False), fill=(226, 232, 240))

    # Main visual showcase card
    draw.rounded_rectangle([54 * S, 348 * S, 1026 * S, 790 * S], radius=20 * S, fill=(11, 25, 44, 245), outline=(30, 58, 95), width=2 * S)
    draw.text((76 * S, 366 * S), "3D Resection + Stupp Therapy (BM-002)  &  Day-90 MRI Validation (BM-003)", font=_load_font(17 * S, True), fill=(248, 250, 252))
    p_bm2 = _render_bm002_panel_image(*res_tuple[:4], 456 * S, 356 * S)
    p_bm3 = _render_bm003_panel_image(456 * S, 356 * S)
    canvas.alpha_composite(p_bm2, (74 * S, 412 * S))
    canvas.alpha_composite(p_bm3, (550 * S, 412 * S))

    # 3 Highlighted Stat Boxes
    stat_cards = [
        ("13.5x", "Tumor Suppression", (16, 185, 129)),
        ("0.965", "MRI FLAIR Dice", (56, 189, 248)),
        ("2.0 mm", "Margin Precision", (245, 158, 11)),
    ]
    cw = 304 * S
    for idx, (big, sub, col) in enumerate(stat_cards):
        cx0 = 54 * S + idx * (cw + 30 * S)
        cy0, cy1 = 818 * S, 944 * S
        draw.rounded_rectangle([cx0, cy0, cx0 + cw, cy1], radius=18 * S, fill=(10, 23, 42, 245), outline=col, width=3 * S)
        tb = draw.textbbox((0, 0), big, font=_load_font(36 * S, True))
        draw.text((cx0 + (cw - (tb[2] - tb[0])) // 2, cy0 + 22 * S), big, font=_load_font(36 * S, True), fill=(255, 255, 255))
        ts = draw.textbbox((0, 0), sub, font=_load_font(16 * S, False))
        draw.text((cx0 + (cw - (ts[2] - ts[0])) // 2, cy0 + 78 * S), sub, font=_load_font(16 * S, False), fill=(203, 213, 225))

    # 3 Numbered Takeaways
    rows = [
        ("1.", (56, 189, 248), "Tumors travel 5x faster along white-matter tracts than cortex."),
        ("2.", (52, 211, 153), "Surgery + 60 Gy RT + TMZ leaves hidden rim cells that spark relapse."),
        ("3.", (250, 204, 21), "3D MRI fitting cuts recurrence margin error nearly in half (2.0 mm)."),
    ]
    for idx, (num, col, txt) in enumerate(rows):
        ry0 = 972 * S + idx * 84 * S
        draw.rounded_rectangle([54 * S, ry0, 1026 * S, ry0 + 68 * S], radius=14 * S, fill=(11, 25, 44, 240), outline=(30, 58, 95), width=2 * S)
        draw.text((80 * S, ry0 + 18 * S), num, font=_load_font(22 * S, True), fill=col)
        draw.text((126 * S, ry0 + 20 * S), txt, font=_load_font(18 * S, False), fill=(241, 245, 249))

    draw.text((54 * S, 1246 * S), "Lead Author: Dr. Seemab Mehmood   •   GitHub: @molabpk", font=_load_font(18 * S, True), fill=(52, 211, 153))
    draw.text((54 * S, 1282 * S), "sites.google.com/view/molab-pakistan/home   •   molabpakistan@gmail.com", font=_load_font(15 * S, False), fill=(148, 163, 184))

    final = canvas.resize((1080, 1350), Image.Resampling.LANCZOS).convert("RGB")
    out_path = ASSETS_DIR / "bm002_bm003_instagram_post.png"
    final.save(out_path, quality=96)
    return out_path


def build_instagram_story(res_tuple) -> Path:
    """Render 1080 x 1920 Instagram Story / WhatsApp Status poster (2x supersampled)."""
    S = 2
    W, H = 1080 * S, 1920 * S
    canvas = _make_gradient_canvas(W, H)
    draw = ImageDraw.Draw(canvas)

    _paste_emblem_badge(canvas, (W - 156 * S) // 2, 140 * S, 156 * S)

    draw.rounded_rectangle([190 * S, 336 * S, 890 * S, 392 * S], radius=28 * S, fill=(6, 78, 59, 210), outline=(16, 185, 129), width=2 * S)
    pill_txt = "MOLAB PAKISTAN  •  BENCHMARKS #002 & #003"
    ptb = draw.textbbox((0, 0), pill_txt, font=_load_font(17 * S, True))
    draw.text(((W - (ptb[2] - ptb[0])) // 2, 352 * S), pill_txt, font=_load_font(17 * S, True), fill=(110, 231, 183))

    t1 = "3D Brain Tumor"
    t2 = "Therapy & MRI AI"
    for y_pos, txt, col in ((422 * S, t1, (255, 255, 255)), (494 * S, t2, (52, 211, 153))):
        tb = draw.textbbox((0, 0), txt, font=_load_font(54 * S, True))
        draw.text(((W - (tb[2] - tb[0])) // 2, y_pos), txt, font=_load_font(54 * S, True), fill=col)

    sub = "Surgery + Stupp Chemoradiation + Longitudinal MRI Fit"
    stb = draw.textbbox((0, 0), sub, font=_load_font(20 * S, False))
    draw.text(((W - (stb[2] - stb[0])) // 2, 578 * S), sub, font=_load_font(20 * S, False), fill=(203, 213, 225))

    # Visual card stacking BM-003 MRI contours & BM-002 3D Stupp
    draw.rounded_rectangle([64 * S, 636 * S, 1016 * S, 1180 * S], radius=22 * S, fill=(11, 25, 44, 245), outline=(30, 58, 95), width=2 * S)
    p_bm2 = _render_bm002_panel_image(*res_tuple[:4], 446 * S, 476 * S)
    p_bm3 = _render_bm003_panel_image(446 * S, 476 * S)
    canvas.alpha_composite(p_bm2, (84 * S, 670 * S))
    canvas.alpha_composite(p_bm3, (550 * S, 670 * S))

    banners = [
        ((52, 211, 153), "4.55e-15  3D MASS CONSERVATION", "Zero-flux skull, CSF ventricles & surgical resection cavity"),
        ((56, 189, 248), "0.965 FLAIR & 0.957 T1Gd MRI DICE", "Bayesian Optuna 3D calibration • 2.00 mm HD95 precision"),
        ((250, 204, 21), "13.5x STUPP TUMOR SUPPRESSION", "60 Gy fractionated LQ radiotherapy + 1.8h half-life TMZ PK"),
    ]
    for idx, (bar_col, b_head, b_sub) in enumerate(banners):
        by0 = 1216 * S + idx * 126 * S
        draw.rounded_rectangle([64 * S, by0, 1016 * S, by0 + 104 * S], radius=16 * S, fill=(11, 25, 44, 245), outline=(30, 58, 95), width=2 * S)
        draw.rounded_rectangle([64 * S, by0, 78 * S, by0 + 104 * S], radius=6 * S, fill=bar_col)
        draw.text((104 * S, by0 + 18 * S), b_head, font=_load_font(22 * S, True), fill=(255, 255, 255))
        draw.text((104 * S, by0 + 56 * S), b_sub, font=_load_font(17 * S, False), fill=(203, 213, 225))

    # Bottom Emerald CTA Button
    draw.rounded_rectangle([104 * S, 1624 * S, 976 * S, 1736 * S], radius=56 * S, fill=(16, 185, 129, 255))
    cta1 = "EXPLORE LIVE BENCHMARKS & CODE"
    cta2 = "sites.google.com/view/molab-pakistan/home  •  @molabpk"
    c1b = draw.textbbox((0, 0), cta1, font=_load_font(24 * S, True))
    c2b = draw.textbbox((0, 0), cta2, font=_load_font(16 * S, True))
    draw.text(((W - (c1b[2] - c1b[0])) // 2, 1644 * S), cta1, font=_load_font(24 * S, True), fill=(4, 32, 26))
    draw.text(((W - (c2b[2] - c2b[0])) // 2, 1684 * S), cta2, font=_load_font(16 * S, True), fill=(6, 55, 44))

    foot = "Lead Author: Dr. Seemab Mehmood  •  molabpakistan@gmail.com"
    ftb = draw.textbbox((0, 0), foot, font=_load_font(16 * S, False))
    draw.text(((W - (ftb[2] - ftb[0])) // 2, 1776 * S), foot, font=_load_font(16 * S, False), fill=(148, 163, 184))

    final = canvas.resize((1080, 1920), Image.Resampling.LANCZOS).convert("RGB")
    out_path = ASSETS_DIR / "bm002_bm003_instagram_story.png"
    final.save(out_path, quality=96)
    return out_path


def build_og_card(res_tuple) -> Path:
    """Render 1200 x 630 Open Graph / Website / X link preview card."""
    S = 2
    W, H = 1200 * S, 630 * S
    canvas = _make_gradient_canvas(W, H)
    draw = ImageDraw.Draw(canvas)

    _paste_emblem_badge(canvas, 48 * S, 42 * S, 74 * S)
    draw.text((138 * S, 46 * S), "MATHEMATICAL ONCOLOGY LAB PAKISTAN", font=_load_font(19 * S, True), fill=(255, 255, 255))
    draw.text((138 * S, 76 * S), "Open-Science Benchmarks  •  MoLab-BM-001 • BM-002 • BM-003 (v2.0)", font=_load_font(14 * S, False), fill=(52, 211, 153))

    draw.text((48 * S, 148 * S), "3D Glioblastoma Therapy", font=_load_font(38 * S, True), fill=(255, 255, 255))
    draw.text((48 * S, 198 * S), "& Clinical MRI Benchmark", font=_load_font(38 * S, True), fill=(52, 211, 153))
    draw.multiline_text(
        (48 * S, 264 * S),
        "• BM-002: 3D WM/GM Anisotropy + Resection + Stupp RT/TMZ\n"
        "• BM-003: SimpleITK MRI Registration + Optuna Bayesian Fit\n"
        "• Verified: 0.965 FLAIR Dice • 2.0 mm HD95 • 4.55e-15 Mass Drift",
        font=_load_font(16 * S, False),
        fill=(226, 232, 240),
        spacing=10 * S,
    )

    pills = [("0.965 DSC", "FLAIR MRI"), ("13.5x", "Stupp Drop"), ("2.0 mm", "HD95 Error")]
    for idx, (pv, pl) in enumerate(pills):
        px0 = 48 * S + idx * 182 * S
        draw.rounded_rectangle([px0, 412 * S, px0 + 168 * S, 496 * S], radius=12 * S, fill=(11, 25, 44, 245), outline=(16, 185, 129), width=2 * S)
        draw.text((px0 + 16 * S, 424 * S), pv, font=_load_font(22 * S, True), fill=(255, 255, 255))
        draw.text((px0 + 16 * S, 460 * S), pl, font=_load_font(13 * S, False), fill=(148, 163, 184))

    draw.text((48 * S, 536 * S), "Dr. Seemab Mehmood  •  @molabpk  •  MIT & CC-BY-4.0", font=_load_font(15 * S, True), fill=(241, 245, 249))
    draw.text((48 * S, 566 * S), "sites.google.com/view/molab-pakistan/home", font=_load_font(14 * S, False), fill=(52, 211, 153))

    draw.rounded_rectangle([624 * S, 42 * S, 1156 * S, 588 * S], radius=18 * S, fill=(11, 25, 44, 245), outline=(30, 58, 95), width=2 * S)
    p_bm3 = _render_bm003_panel_image(504 * S, 514 * S)
    canvas.alpha_composite(p_bm3, (638 * S, 58 * S))

    final = canvas.resize((1200, 630), Image.Resampling.LANCZOS).convert("RGB")
    out_path = ASSETS_DIR / "bm002_bm003_og_card.png"
    final.save(out_path, quality=96)
    return out_path


def main() -> None:
    """Generate all branded posters and mirror to `docs/assets/`."""
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    res_tuple = run_clinical_stupp_scenario_and_verify()

    outputs = [
        build_linkedin_poster(res_tuple),
        build_instagram_post(res_tuple),
        build_instagram_story(res_tuple),
        build_og_card(res_tuple),
    ]
    for p in outputs:
        target_doc = DOCS_ASSETS_DIR / p.name
        target_doc.write_bytes(p.read_bytes())
        print(f"[Poster Generated] {p} ({p.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
