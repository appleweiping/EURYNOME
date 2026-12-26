#!/usr/bin/env python3
"""Surgical 2x super-resolution & vector polisher for 16_EURYNOME framework diagram
(papers/shared/figures/eurynome_framework.{png,pdf} & docs/figures/eurynome_framework.png).

Super-resolves raw 1376 x 768 base plate 2x to 2752 x 1536 PNG (and 600-DPI PDF preserving exact
330.24 x 184.32 pt bounding box across all 5 EURYNOME LaTeX manuscripts) while fixing all 10 annotations:
- #10: Top-Band 'Linear ReAct Agent + Grep' card interior (clean ReAct loop + rg code match card, no black magnifier/spider).
- #6: Stage 1 'Base Repo (W_0)' icon (crisp modular repository dependency card replacing deformed puzzle squares).
- #7 & #8: Stage 1 'Program Graph & Slice' 4 icons (crisp vector AST/CFG DAG, DFG Def-Use, StackAnchor+PPR hub-spoke,
  and causal Program Slice card replacing the lock icon).
- #1: Stage 2 'Mock & Contract Carving' icon (crisp formal Pre/Post contract spec sheet replacing melted blue scroll).
- #2: Stage 2 'Carved Suite (T_carve)' 3x3 table (complete unclipped vector grid and centered labels).
- #3 & #4: Stage 2 'Execution & CoT Audit' dashed sub-box (complete 4-sided closed phase-locked rounded dashed border
  and cleanly spaced title with zero border collision or bottom truncation).
- #5: Stage 3 'Dirichlet Simplex Allocation' top row (unclipped 3-facet vector simplex + non-overlapping formula pill).
- #9: Stage 3 'Verified-State Pinning (L_cert)' icon (crisp verified commit-DAG state-pinning diagram, zero shield/lock).
"""

from __future__ import annotations

import io
import math
from pathlib import Path
import shutil
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle
import numpy as np
from PIL import Image, ImageFilter
import pymupdf


REPO = Path(__file__).resolve().parents[1]
BASE_PNG = REPO / "papers" / "shared" / "figures" / "base_plates" / "eurynome_v1_base.png"
SHARED_FIG_DIR = REPO / "papers" / "shared" / "figures"
DOCS_FIG_DIR = REPO / "docs" / "figures"

C_INK = "#111827"
C_DARK = "#1E293B"
C_BORDER = "#334155"
C_MUTED = "#64748B"
C_TEAL = "#4A7C7E"
C_SLATE = "#6C859E"
C_OCHRE = "#C89A58"
C_CORAL = "#C46D58"


def _write_deterministic_pdf(tmp: Path, dst: Path) -> None:
    if shutil.which("qpdf"):
        subprocess.run(["qpdf", "--deterministic-id", str(tmp), str(dst)], check=True)
    else:
        import pikepdf

        with pikepdf.open(tmp) as pdf:
            if "/Metadata" in pdf.Root:
                del pdf.Root["/Metadata"]
            if "/Info" in pdf.trailer:
                del pdf.trailer["/Info"]
            pdf.save(str(dst), deterministic_id=True)


def scrub_fig_pdf(pdf_path: Path) -> None:
    doc = pymupdf.open(pdf_path)
    doc.set_metadata(
        {
            k: ""
            for k in (
                "format",
                "title",
                "author",
                "subject",
                "keywords",
                "creator",
                "producer",
                "creationDate",
                "modDate",
                "trapped",
            )
        }
    )
    doc.del_xml_metadata()
    tmp = pdf_path.with_suffix(".tmp.pdf")
    doc.save(str(tmp), garbage=4, deflate=True, clean=False)
    doc.close()
    _write_deterministic_pdf(tmp, pdf_path)
    tmp.unlink(missing_ok=True)


def preclean_raw(raw: np.ndarray) -> np.ndarray:
    """Erase all 10 defective raster regions in exact 1376 x 768 raw coordinates before 2x super-resolution."""
    arr = raw.copy()

    # Snap near-white paper grain to #FFFFFF
    mx = arr.max(axis=2).astype(np.int32)
    mn = arr.min(axis=2).astype(np.int32)
    arr[(mn >= 249) & ((mx - mn) <= 4)] = 255

    # #10: Top-Band Card 2 ('Linear ReAct Agent + Grep') corner-safe interior (outer border left=350..354, right=552..556, top=109..112, bot=213..216)
    arr[118:206, 358:548] = 255

    # #11: Top-Band Middle Callout ('Weak-Oracle Overfitting') broken funnel + melted maroon blob + X badge (raw x=518..580, y=274..349)
    arr[270:352, 506:588] = 255

    # #6: Stage 1 Left 'Base Repo (W_0)' deformed puzzle icon (between 'Traceback'<=615 and 'Base Repo'>=690)
    arr[617:689, 70:158] = 255

    # #7 & #8: Stage 1 Right 4 icons column (strictly right of text <=380 and strictly left of inner dashed border >=439)
    arr[520:710, 383:436] = 255

    # #1: Stage 2 Left 'Mock & Contract Carving' melted blue scroll (between 'Carving'<=533 and down-arrow>=598)
    arr[534:597, 512:586] = 255

    # #2: Stage 2 Bottom-Left 'Carved Suite (T_carve)' 3x3 table (preserving Stage 2 bottom-left gray corner arc!)
    arr[675:736, 476:640] = 255
    arr[731:737, 484:640] = 255

    # #3 & #4: Stage 2 Right 'Execution & CoT Audit' colliding title + broken 3-sided dashed border
    # (preserving incoming horizontal stem rows 608..614 at x=695..704 and Stage 2 solid gray right border >=901)
    arr[485:514, 695:896] = 255
    arr[485:607, 695:704] = 255
    arr[615:714, 695:704] = 255
    arr[698:712, 695:714] = 255
    arr[485:714, 888:896] = 255
    arr[706:714, 878:896] = 255

    # #5: Stage 3 Top 'Dirichlet Simplex Allocation' clipped triangle & overlapping inner formula box (keeping card left border <=1051)
    arr[506:565, 1053:1191] = 255

    # #9: Stage 3 Bottom 'Verified-State Pinning (L_cert)' green shield + padlock (keeping title below y>=692)
    arr[632:690, 1058:1188] = 255

    return arr


def main() -> int:
    S = 2.0
    W, H = 2752, 1536
    # 600 DPI gives 2752 / 600 * 72 = 330.24 pt, 1536 / 600 * 72 = 184.32 pt (exact 0.00 pt match to existing PDF!)
    dpi = 600.0

    plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "Liberation Sans"]
    plt.rcParams["mathtext.fontset"] = "stixsans"
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42

    raw_im = Image.open(BASE_PNG).convert("RGB")
    assert raw_im.size == (1376, 768), f"Unexpected raw size: {raw_im.size}"
    cleaned = preclean_raw(np.array(raw_im, dtype=np.uint8))

    up_im = Image.fromarray(cleaned).resize((W, H), Image.Resampling.LANCZOS)
    up_im = up_im.filter(ImageFilter.UnsharpMask(radius=0.95, percent=85, threshold=3))
    arr = np.array(up_im, dtype=np.uint8)
    mx = arr.max(axis=2).astype(np.int32)
    mn = arr.min(axis=2).astype(np.int32)
    arr[(mn >= 246) & ((mx - mn) <= 6)] = 255

    fig = plt.figure(figsize=(W / dpi, H / dpi), dpi=dpi, facecolor="#FFFFFF")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], frameon=False, facecolor="#FFFFFF")
    ax.set_xlim(0.0, float(W))
    ax.set_ylim(float(H), 0.0)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.imshow(arr, extent=(0.0, float(W), float(H), 0.0), interpolation="nearest", zorder=1)

    def pt(px_2x: float) -> float:
        """Convert pixel size in 2752x1536 canvas into matplotlib points at 600 DPI."""
        return px_2x * 72.0 / dpi

    def sx(x_raw: float) -> float:
        return x_raw * S

    def sy(y_raw: float) -> float:
        return y_raw * S

    def draw_arrow(
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        lw_px: float = 3.2,
        hl_px: float = 10.5,
        hw_px: float = 11.0,
        color: str = C_DARK,
        zorder: int = 7,
    ) -> None:
        dx, dy = x1 - x0, y1 - y0
        dist = math.hypot(dx, dy)
        if dist < 1e-6:
            return
        ux, uy = dx / dist, dy / dist
        px, py = -uy, ux
        ax.plot(
            [x0, x1 - ux * hl_px * 0.72],
            [y0, y1 - uy * hl_px * 0.72],
            color=color,
            linewidth=pt(lw_px),
            solid_capstyle="round",
            zorder=zorder,
        )
        hx_b, hy_b = x1 - ux * hl_px, y1 - uy * hl_px
        ax.add_patch(
            Polygon(
                [
                    (x1, y1),
                    (hx_b + px * (hw_px * 0.5), hy_b + py * (hw_px * 0.5)),
                    (hx_b - px * (hw_px * 0.5), hy_b - py * (hw_px * 0.5)),
                ],
                closed=True,
                facecolor=color,
                edgecolor="none",
                zorder=zorder + 1,
            )
        )

    def draw_phase_locked_dashed_rbox(
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        r_px: float,
        ec: str,
        lw_px: float,
        target_period_px: float,
        visual_dash_px: float,
        zorder: int = 6,
    ) -> None:
        top_len = max(0.0, (x1 - r_px) - (x0 + r_px))
        right_len = max(0.0, (y1 - r_px) - (y0 + r_px))
        arc_len = 0.5 * math.pi * r_px
        perim = 2.0 * (top_len + right_len) + 4.0 * arc_len
        segs = [
            ("arc", (x0 + r_px, y0 + r_px), math.pi, 1.5 * math.pi, arc_len),
            ("line", (x0 + r_px, y0), (x1 - r_px, y0), 0.0, top_len),
            ("arc", (x1 - r_px, y0 + r_px), 1.5 * math.pi, 2.0 * math.pi, arc_len),
            ("line", (x1, y0 + r_px), (x1, y1 - r_px), 0.0, right_len),
            ("arc", (x1 - r_px, y1 - r_px), 0.0, 0.5 * math.pi, arc_len),
            ("line", (x1 - r_px, y1), (x0 + r_px, y1), 0.0, top_len),
            ("arc", (x0 + r_px, y1 - r_px), 0.5 * math.pi, math.pi, arc_len),
            ("line", (x0, y1 - r_px), (x0, y0 + r_px), 0.0, right_len),
        ]

        def point_at_s(s_val: float) -> tuple[float, float]:
            s_mod = s_val % perim
            acc = 0.0
            for kind, p_a, p_b, p_c, slen in segs:
                if slen <= 1e-9:
                    continue
                if s_mod <= acc + slen + 1e-7:
                    t = max(0.0, min(1.0, (s_mod - acc) / slen))
                    if kind == "line":
                        return (p_a[0] + t * (p_b[0] - p_a[0]), p_a[1] + t * (p_b[1] - p_a[1]))
                    ang = p_b + t * (p_c - p_b)
                    return (p_a[0] + r_px * math.cos(ang), p_a[1] + r_px * math.sin(ang))
                acc += slen
            return (x0, y0 + r_px)

        n_dashes = max(8, int(round(perim / target_period_px)))
        period = perim / n_dashes
        center_dash_len = max(4.0, visual_dash_px - lw_px)
        s_offset = 0.5 * arc_len - 0.5 * center_dash_len

        for i in range(n_dashes):
            s0 = s_offset + i * period
            s1 = s0 + center_dash_len
            n_pts = max(6, int(math.ceil(center_dash_len / 1.5)) + 1)
            pts = [point_at_s(s0 + (s1 - s0) * (k / (n_pts - 1))) for k in range(n_pts)]
            ax.plot(
                [p_xy[0] for p_xy in pts],
                [p_xy[1] for p_xy in pts],
                color=ec,
                linewidth=pt(lw_px),
                solid_capstyle="round",
                solid_joinstyle="round",
                zorder=zorder,
            )

    # ==================================================================
    # #10: Top-Band Card 2 ('Linear ReAct Agent + Grep', raw 362..543, 121..203)
    # ==================================================================
    # Left side: 3-step linear ReAct chain (Thought -> Grep -> Edit)
    react_steps = [
        (131.5, C_SLATE, "Think"),
        (161.5, C_OCHRE, "Grep"),
        (191.5, C_CORAL, "Edit"),
    ]
    for cy_r, acol, lbl in react_steps:
        ax.add_patch(
            FancyBboxPatch(
                (sx(365.0), sy(cy_r - 9.5)),
                sx(54.0),
                sy(19.0),
                boxstyle=f"round,pad=0.0,rounding_size={sx(4.5)}",
                facecolor="#FFFFFF",
                edgecolor=C_BORDER,
                linewidth=pt(2.6),
                zorder=5,
            )
        )
        ax.add_patch(
            FancyBboxPatch(
                (sx(366.3), sy(cy_r - 8.2)),
                sx(5.0),
                sy(16.4),
                boxstyle=f"round,pad=0.0,rounding_size={sx(2.2)}",
                facecolor=acol,
                edgecolor="none",
                zorder=6,
            )
        )
        ax.text(
            sx(394.5),
            sy(cy_r + 0.3),
            lbl,
            fontsize=pt(21.0),
            fontweight="bold",
            color=C_DARK,
            ha="center",
            va="center",
            zorder=7,
        )
    draw_arrow(sx(392.0), sy(141.5), sx(392.0), sy(151.5), lw_px=2.6, hl_px=7.5, hw_px=8.5, color=C_BORDER)
    draw_arrow(sx(392.0), sy(171.5), sx(392.0), sy(181.5), lw_px=2.6, hl_px=7.5, hw_px=8.5, color=C_BORDER)

    # Right side: Clean Grep terminal snippet card (no black magnifying glass covering text!)
    ax.add_patch(
        FancyBboxPatch(
            (sx(429.0), sy(123.0)),
            sx(112.0),
            sy(77.0),
            boxstyle=f"round,pad=0.0,rounding_size={sx(6.5)}",
            facecolor="#FFFFFF",
            edgecolor=C_BORDER,
            linewidth=pt(2.6),
            zorder=5,
        )
    )
    ax.add_patch(
        FancyBboxPatch(
            (sx(430.5), sy(124.5)),
            sx(109.0),
            sy(18.5),
            boxstyle=f"round,pad=0.0,rounding_size={sx(4.5)}",
            facecolor="#E6EEF5",
            edgecolor="none",
            zorder=5,
        )
    )
    ax.plot([sx(430.0), sx(540.0)], [sy(143.5), sy(143.5)], color=C_BORDER, linewidth=pt(2.2), zorder=6)
    ax.text(
        sx(485.0),
        sy(134.2),
        'rg "slugify"',
        fontfamily="monospace",
        fontsize=pt(19.5),
        fontweight="bold",
        color=C_DARK,
        ha="center",
        va="center",
        zorder=7,
    )
    # Highlighted grep match pills + clean code snippet lines
    ax.add_patch(Rectangle((sx(459.0), sy(150.0)), sx(48.0), sy(12.5), facecolor="#F9E8C8", edgecolor="none", zorder=5))
    ax.text(
        sx(435.0),
        sy(156.5),
        "def slugify(s):",
        fontfamily="monospace",
        fontsize=pt(18.0),
        color=C_DARK,
        ha="left",
        va="center",
        zorder=7,
    )
    ax.add_patch(Rectangle((sx(477.0), sy(168.0)), sx(52.0), sy(12.0), facecolor="#F5DDD6", edgecolor="none", zorder=5))
    ax.text(
        sx(435.0),
        sy(174.2),
        "  return s.strip()",
        fontfamily="monospace",
        fontsize=pt(17.0),
        color=C_BORDER,
        ha="left",
        va="center",
        zorder=7,
    )
    # Subtle lexical-match indicator bar at bottom
    ax.plot([sx(436.0), sx(476.0)], [sy(190.0), sy(190.0)], color=C_OCHRE, linewidth=pt(3.4), solid_capstyle="round", zorder=6)
    ax.plot([sx(484.0), sx(531.0)], [sy(190.0), sy(190.0)], color="#CBD5E1", linewidth=pt(3.4), solid_capstyle="round", zorder=6)

    # ==================================================================
    # #11: Top-Band Callout 2 ('Weak-Oracle Overfitting' Filter Funnel, raw 512..584, 273..349)
    # ==================================================================
    # 3 crisp separated geometric candidate nodes + clean arrows above funnel mouth (zero melted Y-blob!)
    draw_arrow(sx(524.0), sy(282.5), sx(534.0), sy(295.5), lw_px=2.4, hl_px=7.2, hw_px=8.0, color=C_SLATE)
    draw_arrow(sx(545.0), sy(282.5), sx(545.0), sy(295.5), lw_px=2.5, hl_px=7.2, hw_px=8.0, color=C_OCHRE)
    draw_arrow(sx(566.0), sy(282.5), sx(556.0), sy(295.5), lw_px=2.4, hl_px=7.2, hw_px=8.0, color=C_CORAL)
    ax.add_patch(Circle((sx(523.0), sy(279.0)), sx(4.2), facecolor=C_SLATE, edgecolor=C_DARK, linewidth=pt(2.1), zorder=8))
    ax.add_patch(
        Polygon(
            [
                (sx(545.0), sy(273.8)),
                (sx(549.8), sy(278.6)),
                (sx(545.0), sy(283.4)),
                (sx(540.2), sy(278.6)),
            ],
            closed=True,
            facecolor=C_OCHRE,
            edgecolor=C_DARK,
            linewidth=pt(2.1),
            zorder=8,
        )
    )
    ax.add_patch(Circle((sx(567.0), sy(279.0)), sx(4.2), facecolor=C_CORAL, edgecolor=C_DARK, linewidth=pt(2.1), zorder=8))

    # Crisp vector coarse-oracle filter funnel (T_pub sieve)
    funnel_pts = [
        (sx(515.0), sy(298.0)),
        (sx(575.0), sy(298.0)),
        (sx(551.0), sy(322.0)),
        (sx(551.0), sy(341.0)),
        (sx(539.0), sy(345.0)),
        (sx(539.0), sy(322.0)),
    ]
    ax.add_patch(Polygon(funnel_pts, closed=True, facecolor="#DCECEB", edgecolor=C_DARK, linewidth=pt(2.6), zorder=5))
    # Inner sage-teal lower cone + dashed coarse oracle gate line
    ax.add_patch(
        Polygon(
            [
                (sx(524.5), sy(307.5)),
                (sx(565.5), sy(307.5)),
                (sx(550.2), sy(322.0)),
                (sx(539.8), sy(322.0)),
            ],
            closed=True,
            facecolor=C_TEAL,
            edgecolor="none",
            zorder=5,
        )
    )
    ax.plot([sx(523.5), sx(566.5)], [sy(307.5), sy(307.5)], color=C_DARK, linewidth=pt(2.2), linestyle=(0, (3.2, 2.2)), zorder=6)
    # Re-stroke funnel outline cleanly on top of inner fill
    ax.add_patch(Polygon(funnel_pts, closed=True, facecolor="none", edgecolor=C_DARK, linewidth=pt(2.6), zorder=6))

    # Bottom-right edge-case divergence mini-card (replaces red X badge!)
    ax.add_patch(
        FancyBboxPatch(
            (sx(555.5), sy(323.5)),
            sx(26.5),
            sy(23.5),
            boxstyle=f"round,pad=0.0,rounding_size={sx(4.0)}",
            facecolor="#FFFFFF",
            edgecolor=C_BORDER,
            linewidth=pt(2.3),
            zorder=7,
        )
    )
    # Passed public literal bar vs failed held-out edge-case diverging trajectory
    ax.plot([sx(559.5), sx(577.5)], [sy(330.5), sy(330.5)], color=C_TEAL, linewidth=pt(3.0), solid_capstyle="round", zorder=8)
    ax.plot([sx(559.5), sx(569.5)], [sy(337.0), sy(337.0)], color=C_CORAL, linewidth=pt(3.0), solid_capstyle="round", zorder=8)
    ax.plot([sx(573.0), sx(578.0)], [sy(337.0), sy(341.5)], color=C_CORAL, linewidth=pt(2.4), linestyle=(0, (2.2, 1.8)), zorder=8)
    ax.add_patch(Circle((sx(578.0), sy(341.8)), sx(1.8), facecolor=C_CORAL, edgecolor="none", zorder=8))

    # ==================================================================
    # #6: Stage 1 Left 'Base Repo (W_0)' Modular Codebase Dependency Card (raw 76..152, 620..684)
    # ==================================================================
    ax.add_patch(
        FancyBboxPatch(
            (sx(76.0), sy(621.0)),
            sx(76.0),
            sy(63.0),
            boxstyle=f"round,pad=0.0,rounding_size={sx(7.0)}",
            facecolor="#FFFFFF",
            edgecolor=C_BORDER,
            linewidth=pt(3.0),
            zorder=5,
        )
    )
    ax.add_patch(
        FancyBboxPatch(
            (sx(77.5), sy(622.5)),
            sx(73.0),
            sy(12.5),
            boxstyle=f"round,pad=0.0,rounding_size={sx(5.0)}",
            facecolor="#E6EEF5",
            edgecolor="none",
            zorder=5,
        )
    )
    ax.plot([sx(77.0), sx(151.0)], [sy(635.5), sy(635.5)], color=C_BORDER, linewidth=pt(2.2), zorder=6)
    for dcx, dcol in [(85.0, C_SLATE), (92.5, C_TEAL), (100.0, C_OCHRE)]:
        ax.add_patch(Circle((sx(dcx), sy(629.0)), sx(2.1), facecolor=dcol, edgecolor="none", zorder=6))

    # 4 clean interconnected repository module blocks inside card
    mod_boxes = [
        (84.0, 642.0, "#E3ECF4", C_SLATE),
        (119.0, 642.0, "#E0EEED", C_TEAL),
        (84.0, 663.0, "#F9EFE0", C_OCHRE),
        (119.0, 663.0, "#E3ECF4", C_SLATE),
    ]
    # Directed edges between modules
    ax.plot([sx(107.0), sx(119.0)], [sy(648.5), sy(648.5)], color=C_BORDER, linewidth=pt(2.6), zorder=5)
    ax.plot([sx(95.5), sx(95.5)], [sy(655.0), sy(663.0)], color=C_BORDER, linewidth=pt(2.6), zorder=5)
    ax.plot([sx(130.5), sx(130.5)], [sy(655.0), sy(663.0)], color=C_BORDER, linewidth=pt(2.6), zorder=5)
    ax.plot([sx(107.0), sx(119.0)], [sy(669.5), sy(669.5)], color=C_BORDER, linewidth=pt(2.6), zorder=5)
    for mx0, my0, mfc, mec in mod_boxes:
        ax.add_patch(
            FancyBboxPatch(
                (sx(mx0), sy(my0)),
                sx(23.0),
                sy(13.0),
                boxstyle=f"round,pad=0.0,rounding_size={sx(3.0)}",
                facecolor=mfc,
                edgecolor=mec,
                linewidth=pt(2.4),
                zorder=6,
            )
        )
        ax.plot([sx(mx0 + 5.0), sx(mx0 + 18.0)], [sy(my0 + 6.5), sy(my0 + 6.5)], color=mec, linewidth=pt(2.2), solid_capstyle="round", zorder=7)

    # ==================================================================
    # #7 & #8: Stage 1 Right 4 Program Graph & Slice Icons (raw cx=410, x=387..433)
    # ==================================================================
    # Row 1: AST / CFG Blocks (4-diamond control-flow DAG centered at raw (410, 543))
    def draw_diamond(cx_r: float, cy_r: float, rx_r: float, ry_r: float, fc: str, ec: str = C_DARK) -> None:
        ax.add_patch(
            Polygon(
                [
                    (sx(cx_r), sy(cy_r - ry_r)),
                    (sx(cx_r + rx_r), sy(cy_r)),
                    (sx(cx_r), sy(cy_r + ry_r)),
                    (sx(cx_r - rx_r), sy(cy_r)),
                ],
                closed=True,
                facecolor=fc,
                edgecolor=ec,
                linewidth=pt(2.4),
                zorder=7,
            )
        )

    for p0, p1 in [
        ((410.0, 529.0), (395.0, 543.0)),
        ((410.0, 529.0), (425.0, 543.0)),
        ((395.0, 543.0), (410.0, 557.0)),
        ((425.0, 543.0), (410.0, 557.0)),
    ]:
        ax.plot([sx(p0[0]), sx(p1[0])], [sy(p0[1]), sy(p1[1])], color=C_DARK, linewidth=pt(2.6), zorder=5)
    draw_diamond(410.0, 528.0, 6.8, 6.2, C_SLATE)
    draw_diamond(394.5, 543.0, 6.8, 6.2, C_TEAL)
    draw_diamond(425.5, 543.0, 6.8, 6.2, C_TEAL)
    draw_diamond(410.0, 558.0, 6.8, 6.2, C_SLATE)

    # Row 2: DFG Def-Use (2 def nodes + central op diamond + 2 use nodes centered at raw (410, 591))
    for p0, p1 in [
        ((393.0, 581.0), (410.0, 591.0)),
        ((393.0, 601.0), (410.0, 591.0)),
        ((410.0, 591.0), (427.0, 581.0)),
        ((410.0, 591.0), (427.0, 601.0)),
    ]:
        ax.plot([sx(p0[0]), sx(p1[0])], [sy(p0[1]), sy(p1[1])], color=C_DARK, linewidth=pt(2.5), zorder=5)
    for ny_r in (581.0, 601.0):
        ax.add_patch(
            FancyBboxPatch(
                (sx(388.0), sy(ny_r - 4.8)),
                sx(9.6),
                sy(9.6),
                boxstyle=f"round,pad=0.0,rounding_size={sx(2.2)}",
                facecolor=C_TEAL,
                edgecolor=C_DARK,
                linewidth=pt(2.2),
                zorder=7,
            )
        )
        ax.add_patch(
            FancyBboxPatch(
                (sx(422.4), sy(ny_r - 4.8)),
                sx(9.6),
                sy(9.6),
                boxstyle=f"round,pad=0.0,rounding_size={sx(2.2)}",
                facecolor=C_OCHRE,
                edgecolor=C_DARK,
                linewidth=pt(2.2),
                zorder=7,
            )
        )
    draw_diamond(410.0, 591.0, 6.8, 6.4, C_SLATE)

    # Row 3: StackAnchor + PPR (concentric anchor hub radiating weighted PPR spokes at raw (410, 641))
    ppr_spokes = [
        (391.0, 639.0, 4.4, C_OCHRE),
        (408.0, 623.5, 3.8, C_SLATE),
        (427.5, 630.5, 3.8, C_TEAL),
        (426.5, 653.5, 3.8, C_SLATE),
        (403.5, 657.0, 3.6, C_TEAL),
    ]
    for nx_r, ny_r, nr_r, ncol in ppr_spokes:
        ax.plot([sx(410.0), sx(nx_r)], [sy(641.0), sy(ny_r)], color=C_DARK, linewidth=pt(2.5), zorder=5)
        ax.add_patch(Circle((sx(nx_r), sy(ny_r)), sx(nr_r), facecolor=ncol, edgecolor=C_DARK, linewidth=pt(2.2), zorder=7))
    ax.add_patch(Circle((sx(410.0), sy(641.0)), sx(8.2), facecolor="#E3ECF4", edgecolor=C_DARK, linewidth=pt(2.5), zorder=7))
    ax.add_patch(Circle((sx(410.0), sy(641.0)), sx(4.0), facecolor=C_SLATE, edgecolor=C_DARK, linewidth=pt(2.0), zorder=8))

    # Row 4: Static Slice (S_fault) — Causal Program Slice Card (NO LOCK!) at raw (390..430, 669..706)
    ax.add_patch(
        FancyBboxPatch(
            (sx(391.0), sy(669.0)),
            sx(38.0),
            sy(37.0),
            boxstyle=f"round,pad=0.0,rounding_size={sx(4.8)}",
            facecolor="#FFFFFF",
            edgecolor=C_BORDER,
            linewidth=pt(2.6),
            zorder=5,
        )
    )
    # Pruned dim lines 1 & 4 vs highlighted causal fault-slice lines 2 & 3
    ax.plot([sx(397.0), sx(422.0)], [sy(676.5), sy(676.5)], color="#CBD5E1", linewidth=pt(3.0), solid_capstyle="round", zorder=6)
    ax.add_patch(Rectangle((sx(395.0), sy(681.2)), sx(30.0), sy(13.2), facecolor="#E0EEED", edgecolor="none", zorder=5))
    ax.plot([sx(395.5), sx(395.5)], [sy(682.0), sy(693.6)], color=C_TEAL, linewidth=pt(3.4), solid_capstyle="round", zorder=7)
    ax.plot([sx(399.5), sx(423.0)], [sy(684.8), sy(684.8)], color=C_TEAL, linewidth=pt(3.2), solid_capstyle="round", zorder=7)
    ax.plot([sx(399.5), sx(418.5)], [sy(691.0), sy(691.0)], color=C_CORAL, linewidth=pt(3.2), solid_capstyle="round", zorder=7)
    ax.plot([sx(397.0), sx(420.0)], [sy(699.2), sy(699.2)], color="#CBD5E1", linewidth=pt(3.0), solid_capstyle="round", zorder=6)

    # ==================================================================
    # #1: Stage 2 Left 'Mock & Contract Carving' Formal Contract Spec Sheet (raw 519..579, 536..592)
    # ==================================================================
    ax.add_patch(
        FancyBboxPatch(
            (sx(519.0), sy(536.5)),
            sx(60.0),
            sy(55.5),
            boxstyle=f"round,pad=0.0,rounding_size={sx(5.5)}",
            facecolor="#FFFFFF",
            edgecolor=C_BORDER,
            linewidth=pt(2.8),
            zorder=5,
        )
    )
    ax.add_patch(
        FancyBboxPatch(
            (sx(520.5), sy(538.0)),
            sx(57.0),
            sy(11.5),
            boxstyle=f"round,pad=0.0,rounding_size={sx(3.8)}",
            facecolor="#E6EEF5",
            edgecolor="none",
            zorder=5,
        )
    )
    ax.plot([sx(520.0), sx(578.0)], [sy(550.0), sy(550.0)], color=C_BORDER, linewidth=pt(2.1), zorder=6)
    ax.text(sx(549.0), sy(544.2), "CONTRACT", fontsize=pt(13.5), fontweight="bold", color=C_BORDER, ha="center", va="center", zorder=7)
    # [Pre] -> [Post] contract flow inside spec sheet
    ax.add_patch(
        FancyBboxPatch(
            (sx(524.5), sy(555.5)),
            sx(20.0),
            sy(13.5),
            boxstyle=f"round,pad=0.0,rounding_size={sx(2.5)}",
            facecolor="#E0EEED",
            edgecolor=C_TEAL,
            linewidth=pt(2.2),
            zorder=6,
        )
    )
    ax.text(sx(534.5), sy(562.5), "Pre", fontsize=pt(14.0), fontweight="bold", color=C_DARK, ha="center", va="center", zorder=7)
    draw_arrow(sx(545.5), sy(562.3), sx(553.5), sy(562.3), lw_px=2.3, hl_px=6.5, hw_px=7.2, color=C_BORDER)
    ax.add_patch(
        FancyBboxPatch(
            (sx(554.0), sy(555.5)),
            sx(20.5),
            sy(13.5),
            boxstyle=f"round,pad=0.0,rounding_size={sx(2.5)}",
            facecolor="#F9EFE0",
            edgecolor=C_OCHRE,
            linewidth=pt(2.2),
            zorder=6,
        )
    )
    ax.text(sx(564.2), sy(562.5), "Post", fontsize=pt(13.5), fontweight="bold", color=C_DARK, ha="center", va="center", zorder=7)
    ax.plot([sx(525.5), sx(572.5)], [sy(577.0), sy(577.0)], color=C_SLATE, linewidth=pt(2.5), solid_capstyle="round", zorder=6)
    ax.plot([sx(525.5), sx(562.5)], [sy(584.0), sy(584.0)], color="#94A3B8", linewidth=pt(2.5), solid_capstyle="round", zorder=6)

    # ==================================================================
    # #2: Stage 2 Bottom-Left 'Carved Suite (T_carve)' 3x3 Table (raw 483..638, 676..733.5)
    # ==================================================================
    tx0, tx1, tx2, tx3 = sx(483.0), sx(519.0), sx(572.0), sx(638.0)
    ty0, ty1, ty2, ty3 = sy(676.0), sy(695.2), sy(714.4), sy(733.5)
    ax.add_patch(Rectangle((tx0, ty0), tx3 - tx0, ty3 - ty0, facecolor="#FFFFFF", edgecolor=C_DARK, linewidth=pt(2.8), zorder=5))
    for vx in (tx1, tx2):
        ax.plot([vx, vx], [ty0, ty3], color=C_DARK, linewidth=pt(2.4), zorder=6)
    for hy in (ty1, ty2):
        ax.plot([tx0, tx3], [hy, hy], color=C_DARK, linewidth=pt(2.4), zorder=6)

    cells = [
        ((tx0 + tx1) * 0.5, (ty0 + ty1) * 0.5, r"F$\rightarrow$P", 19.5, "bold"),
        ((tx1 + tx2) * 0.5, (ty0 + ty1) * 0.5, "Repro", 19.5, "normal"),
        ((tx2 + tx3) * 0.5, (ty0 + ty1) * 0.5, r"FAIL$\rightarrow$PASS", 18.0, "normal"),
        ((tx0 + tx1) * 0.5, (ty1 + ty2) * 0.5, "Diff.", 19.5, "bold"),
        ((tx1 + tx2) * 0.5, (ty1 + ty2) * 0.5, "Boundary", 18.5, "normal"),
        ((tx2 + tx3) * 0.5, (ty1 + ty2) * 0.5, "Edge Probe", 18.5, "normal"),
        ((tx0 + tx1) * 0.5, (ty2 + ty3) * 0.5, r"P$\rightarrow$P", 19.5, "bold"),
        ((tx1 + tx2) * 0.5, (ty2 + ty3) * 0.5, "Suite", 19.5, "normal"),
        ((tx2 + tx3) * 0.5, (ty2 + ty3) * 0.5, "Regression", 18.5, "normal"),
    ]
    for cx_c, cy_c, ctxt, cfs, cfw in cells:
        ax.text(cx_c, cy_c + 0.5, ctxt, fontsize=pt(cfs), fontweight=cfw, color=C_INK, ha="center", va="center", zorder=7)

    # ==================================================================
    # #3 & #4: Stage 2 Right 'Execution & CoT Audit' 4-sided Closed Dashed Box & Clean Title
    # ==================================================================
    draw_phase_locked_dashed_rbox(
        sx(698.5),
        sy(484.5),
        sx(892.5),
        sy(719.0),
        r_px=sx(13.0),
        ec=C_DARK,
        lw_px=4.0,
        target_period_px=30.0,
        visual_dash_px=18.5,
        zorder=6,
    )
    ax.text(
        sx(795.5),
        sy(504.5),
        "Execution & CoT Audit",
        fontsize=pt(27.5),
        fontweight="bold",
        color=C_INK,
        ha="center",
        va="center",
        zorder=8,
    )

    # ==================================================================
    # #5: Stage 3 Top 'Dirichlet Simplex Allocation' (unclipped simplex + clean formula pill)
    # ==================================================================
    # Complete 3-facet barycentric Dirichlet simplex triangle (raw x=1057..1098, y=512..557)
    p_top = (sx(1077.5), sy(512.5))
    p_bl = (sx(1057.5), sy(556.5))
    p_br = (sx(1097.5), sy(556.5))
    p_ctr = (sx(1077.5), sy(541.5))
    ax.add_patch(Polygon([p_top, p_bl, p_ctr], closed=True, facecolor=C_SLATE, edgecolor=C_DARK, linewidth=pt(2.4), zorder=6))
    ax.add_patch(Polygon([p_top, p_ctr, p_br], closed=True, facecolor="#A3C4BC", edgecolor=C_DARK, linewidth=pt(2.4), zorder=6))
    ax.add_patch(Polygon([p_bl, p_br, p_ctr], closed=True, facecolor=C_CORAL, edgecolor=C_DARK, linewidth=pt(2.4), zorder=6))

    # Clean rounded inner formula pill (raw x=1104..1189, y=510..560) with zero overlap!
    ax.add_patch(
        FancyBboxPatch(
            (sx(1104.0), sy(510.5)),
            sx(85.0),
            sy(49.5),
            boxstyle=f"round,pad=0.0,rounding_size={sx(7.5)}",
            facecolor="#FFFFFF",
            edgecolor=C_BORDER,
            linewidth=pt(2.6),
            zorder=6,
        )
    )
    ax.text(
        sx(1146.5),
        sy(535.0),
        r"$p_k = \frac{\alpha_k}{\sum_{j}\alpha_j}$",
        fontsize=pt(30.0),
        color=C_INK,
        ha="center",
        va="center",
        zorder=8,
    )

    # ==================================================================
    # #9: Stage 3 Bottom 'Verified-State Pinning (L_cert)' — Commit-DAG State Pinning (NO SHIELD / NO LOCK!)
    # ==================================================================
    # Mini verified commit DAG: c_0 -> c_1 -> pinned double-ring c* + immutable digest badge [SHA]
    ax.plot([sx(1074.0), sx(1100.0), sx(1131.0)], [sy(662.0), sy(662.0), sy(662.0)], color=C_BORDER, linewidth=pt(3.0), zorder=5)
    ax.plot([sx(1100.0), sx(1115.0)], [sy(662.0), sy(642.0)], color="#94A3B8", linewidth=pt(2.4), linestyle=(0, (3.2, 2.2)), zorder=5)
    ax.add_patch(Circle((sx(1116.5), sy(640.5)), sx(4.6), facecolor="#FFFFFF", edgecolor="#94A3B8", linewidth=pt(2.2), zorder=6))
    ax.add_patch(Circle((sx(1073.0), sy(662.0)), sx(6.0), facecolor="#E3ECF4", edgecolor=C_SLATE, linewidth=pt(2.6), zorder=6))
    ax.add_patch(Circle((sx(1100.0), sy(662.0)), sx(6.0), facecolor="#E3ECF4", edgecolor=C_SLATE, linewidth=pt(2.6), zorder=6))

    # Pinned verified commit node c* (double sage-teal ring) + vertical state pin + [SHA] digest tag
    ax.add_patch(Circle((sx(1132.0), sy(662.0)), sx(11.2), facecolor="#E0EEED", edgecolor=C_TEAL, linewidth=pt(3.0), zorder=7))
    ax.add_patch(Circle((sx(1132.0), sy(662.0)), sx(5.4), facecolor=C_TEAL, edgecolor=C_DARK, linewidth=pt(2.2), zorder=8))
    # Immutable state-pin vertical anchor above c*
    ax.plot([sx(1132.0), sx(1132.0)], [sy(640.5), sy(650.0)], color=C_OCHRE, linewidth=pt(3.0), solid_capstyle="round", zorder=7)
    ax.add_patch(Circle((sx(1132.0), sy(638.5)), sx(3.4), facecolor=C_OCHRE, edgecolor=C_DARK, linewidth=pt(2.0), zorder=8))

    # Crisp hash digest tag pill to the right of c*
    ax.add_patch(
        FancyBboxPatch(
            (sx(1148.5), sy(652.0)),
            sx(31.5),
            sy(18.0),
            boxstyle=f"round,pad=0.0,rounding_size={sx(4.0)}",
            facecolor="#E6EEF5",
            edgecolor=C_BORDER,
            linewidth=pt(2.4),
            zorder=7,
        )
    )
    ax.text(
        sx(1164.2),
        sy(661.2),
        "c*:SHA",
        fontfamily="monospace",
        fontsize=pt(13.5),
        fontweight="bold",
        color=C_DARK,
        ha="center",
        va="center",
        zorder=8,
    )

    out_png = SHARED_FIG_DIR / "eurynome_framework.png"
    docs_png = DOCS_FIG_DIR / "eurynome_framework.png"
    out_pdf = SHARED_FIG_DIR / "eurynome_framework.pdf"

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor="#FFFFFF", edgecolor="none", pil_kwargs={"pnginfo": None})
    buf.seek(0)
    final_im = Image.open(buf).convert("RGB")
    if final_im.size != (W, H):
        final_im = final_im.resize((W, H), Image.Resampling.LANCZOS)
    Image.fromarray(np.asarray(final_im)).save(out_png, format="PNG", optimize=True)
    DOCS_FIG_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(out_png, docs_png)

    fig.savefig(
        out_pdf,
        format="pdf",
        dpi=dpi,
        facecolor="#FFFFFF",
        edgecolor="none",
        metadata={"Creator": None, "Producer": None, "Title": None, "Author": None, "CreationDate": None},
    )
    plt.close(fig)
    scrub_fig_pdf(out_pdf)

    with pymupdf.open(out_pdf) as d:
        print(f"[SAVED POLISHED EURYNOME FRAMEWORK] {out_png} ({final_im.size}) & {out_pdf} (rect={d[0].rect})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
