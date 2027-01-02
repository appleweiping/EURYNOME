#!/usr/bin/env python3
r"""Build publication-ready 600-DPI 5.4K UHD `eurynome_framework.{png,pdf,svg}` (5376 x 3024)
for EURYNOME using pure mathematical vector SVG rendered via headless Chromium at 4x DPR.

Preserves 100% of the approved two-band visual hierarchy, rich flat-shaded dark-outlined icons,
and real benchmark code/traceback dataset inputs while guaranteeing infinite vector crispness
and zero defects on every icon and character under arbitrarily deep reviewer zoom.
"""

from __future__ import annotations

import io
import math
import shutil
from pathlib import Path

import pikepdf
import pymupdf
from PIL import Image
from playwright.sync_api import sync_playwright


REPO = Path(__file__).resolve().parents[1]
SHARED_DIR = REPO / "papers" / "shared" / "figures"
DOCS_DIR = REPO / "docs" / "figures"


def _gear_path(cx: float, cy: float, n_teeth: int = 8, r_outer: float = 15.2, r_root: float = 11.4) -> str:
    """Generate a smooth, symmetric mechanical gear outer contour path."""
    pts: list[tuple[float, float]] = []
    step = 2.0 * math.pi / n_teeth
    for i in range(n_teeth):
        a0 = i * step
        # root -> outer -> outer -> root
        angles = [
            (a0 - 0.30 * step, r_root),
            (a0 - 0.17 * step, r_outer),
            (a0 + 0.17 * step, r_outer),
            (a0 + 0.30 * step, r_root),
        ]
        for ang, rad in angles:
            pts.append((cx + rad * math.cos(ang), cy + rad * math.sin(ang)))
    cmds = [f"M {pts[0][0]:.2f} {pts[0][1]:.2f}"]
    for x, y in pts[1:]:
        cmds.append(f"L {x:.2f} {y:.2f}")
    cmds.append("Z")
    return " ".join(cmds)


def _folder_svg(x: float, y: float, w: float, h: float, kind: str = "amber", sw: float = 1.9) -> str:
    """Rich two-tone layered folder icon with back tab, front pocket bevel, and dark outline."""
    if kind == "amber":
        back_col, front_col, hi_col = "#CF963A", "#E6AF55", "#F5CE85"
    else:
        back_col, front_col, hi_col = "#497D82", "#629B9F", "#87B9BD"

    tab_w = w * 0.43
    tab_h = h * 0.20
    r = min(2.4, w * 0.09)
    y_body = y + tab_h
    h_body = h - tab_h
    y_flap = y + h * 0.30
    skew = w * 0.06

    return f"""
    <g>
      <path d="M {x+r:.2f} {y:.2f}
               L {x+tab_w-1.2:.2f} {y:.2f}
               L {x+tab_w+2.0:.2f} {y_body:.2f}
               L {x+w-r:.2f} {y_body:.2f}
               Q {x+w:.2f} {y_body:.2f} {x+w:.2f} {y_body+r:.2f}
               L {x+w:.2f} {y+h-r:.2f}
               Q {x+w:.2f} {y+h:.2f} {x+w-r:.2f} {y+h:.2f}
               L {x+r:.2f} {y+h:.2f}
               Q {x:.2f} {y+h:.2f} {x:.2f} {y+h-r:.2f}
               L {x:.2f} {y+r:.2f}
               Q {x:.2f} {y:.2f} {x+r:.2f} {y:.2f} Z"
            fill="{back_col}" stroke="#1E2733" stroke-width="{sw}" stroke-linejoin="round"/>
      <path d="M {x+skew:.2f} {y_flap:.2f}
               L {x+w+skew*0.45:.2f} {y_flap:.2f}
               L {x+w:.2f} {y+h-r*0.5:.2f}
               Q {x+w:.2f} {y+h:.2f} {x+w-r:.2f} {y+h:.2f}
               L {x+r:.2f} {y+h:.2f}
               Q {x:.2f} {y+h:.2f} {x:.2f} {y+h-r*0.5:.2f} Z"
            fill="{front_col}" stroke="#1E2733" stroke-width="{sw}" stroke-linejoin="round"/>
      <line x1="{x+skew+1.8:.2f}" y1="{y_flap+1.6:.2f}" x2="{x+w+skew*0.45-2.0:.2f}" y2="{y_flap+1.6:.2f}"
            stroke="{hi_col}" stroke-width="{max(1.0, sw*0.65):.2f}" stroke-linecap="round"/>
    </g>
    """


def _code_doc_svg(x: float, y: float, w: float, h: float) -> str:
    """Crisp folded-corner source file icon with `</>` vector code brackets."""
    fold = w * 0.28
    cx, cy = x + w * 0.5, y + h * 0.58
    return f"""
    <g>
      <path d="M {x+2.5:.2f} {y:.2f}
               L {x+w-fold:.2f} {y:.2f}
               L {x+w:.2f} {y+fold:.2f}
               L {x+w:.2f} {y+h-2.5:.2f}
               Q {x+w:.2f} {y+h:.2f} {x+w-2.5:.2f} {y+h:.2f}
               L {x+2.5:.2f} {y+h:.2f}
               Q {x:.2f} {y+h:.2f} {x:.2f} {y+h-2.5:.2f}
               L {x:.2f} {y+2.5:.2f}
               Q {x:.2f} {y:.2f} {x+2.5:.2f} {y:.2f} Z"
            fill="#F4F7FA" stroke="#1E2733" stroke-width="1.8" stroke-linejoin="round"/>
      <path d="M {x+w-fold:.2f} {y:.2f} L {x+w-fold:.2f} {y+fold:.2f} L {x+w:.2f} {y+fold:.2f} Z"
            fill="#CBD5E1" stroke="#1E2733" stroke-width="1.6" stroke-linejoin="round"/>
      <polyline points="{cx-3.4:.2f},{cy-3.2:.2f} {cx-6.4:.2f},{cy:.2f} {cx-3.4:.2f},{cy+3.2:.2f}"
                fill="none" stroke="#1E2733" stroke-width="1.55" stroke-linecap="round" stroke-linejoin="round"/>
      <polyline points="{cx+3.4:.2f},{cy-3.2:.2f} {cx+6.4:.2f},{cy:.2f} {cx+3.4:.2f},{cy+3.2:.2f}"
                fill="none" stroke="#1E2733" stroke-width="1.55" stroke-linecap="round" stroke-linejoin="round"/>
      <line x1="{cx+1.3:.2f}" y1="{cy-4.2:.2f}" x2="{cx-1.3:.2f}" y2="{cy+4.2:.2f}"
            stroke="#38648B" stroke-width="1.5" stroke-linecap="round"/>
    </g>
    """


def _editor_window_frame(
    x: float,
    y: float,
    w: float,
    h: float,
    hdr_h: float = 12.5,
    rx: float = 5.8,
    dark_hdr: bool = False,
    sw: float = 1.95,
) -> str:
    """Crisp macOS-style code/terminal window frame with 3 traffic-light buttons."""
    hdr_fill = "#3D4B5C" if dark_hdr else "url(#winHdrGrad)"
    body_fill = "#F5F8FB"
    dot_r = min(2.35, hdr_h * 0.20)
    dy = y + hdr_h * 0.50
    dx0 = x + 7.5
    dot_stroke = "#18202A"
    clip_id = f"clip_{int(x*10)}_{int(y*10)}"
    return f"""
    <g>
      <defs>
        <clipPath id="{clip_id}">
          <rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" rx="{rx:.2f}"/>
        </clipPath>
      </defs>
      <rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" rx="{rx:.2f}" fill="{body_fill}"/>
      <rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{hdr_h:.2f}" fill="{hdr_fill}" clip-path="url(#{clip_id})"/>
      <line x1="{x:.2f}" y1="{y+hdr_h:.2f}" x2="{x+w:.2f}" y2="{y+hdr_h:.2f}" stroke="#1E2733" stroke-width="{sw*0.88:.2f}"/>
      <rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" rx="{rx:.2f}" fill="none" stroke="#1E2733" stroke-width="{sw:.2f}"/>
      <circle cx="{dx0:.2f}" cy="{dy:.2f}" r="{dot_r:.2f}" fill="#DF6E56" stroke="{dot_stroke}" stroke-width="1.15"/>
      <circle cx="{dx0+7.2:.2f}" cy="{dy:.2f}" r="{dot_r:.2f}" fill="#E6AF55" stroke="{dot_stroke}" stroke-width="1.15"/>
      <circle cx="{dx0+14.4:.2f}" cy="{dy:.2f}" r="{dot_r:.2f}" fill="#5B9E6D" stroke="{dot_stroke}" stroke-width="1.15"/>
    </g>
    """


def _pushpin_svg(tip_x: float, tip_y: float, angle_deg: float = 42.0, kind: str = "coral", scale: float = 1.0) -> str:
    """Two-tone vector pushpin pointing cleanly to (tip_x, tip_y)."""
    if kind == "coral":
        main_c, hi_c, dark_c = "#DF6E56", "#F09B88", "#BD4F38"
    else:
        main_c, hi_c, dark_c = "#E6AF55", "#F6D18B", "#C68C32"

    return f"""
    <g transform="translate({tip_x:.2f},{tip_y:.2f}) rotate({angle_deg:.1f}) scale({scale:.3f})">
      <line x1="0" y1="0" x2="0" y2="-10.2" stroke="#1E2733" stroke-width="2.15" stroke-linecap="round"/>
      <ellipse cx="0" cy="-11.6" rx="6.8" ry="2.5" fill="{main_c}" stroke="#1E2733" stroke-width="1.7"/>
      <path d="M -4.0 -12.1 L -3.1 -19.5 L 3.1 -19.5 L 4.0 -12.1 Z"
            fill="{dark_c}" stroke="#1E2733" stroke-width="1.7" stroke-linejoin="round"/>
      <line x1="-1.4" y1="-12.8" x2="-1.1" y2="-18.7" stroke="{hi_c}" stroke-width="1.3" stroke-linecap="round"/>
      <ellipse cx="0" cy="-20.1" rx="5.4" ry="2.2" fill="{hi_c}" stroke="#1E2733" stroke-width="1.7"/>
    </g>
    """


def _arrow_line(x0: float, y0: float, x1: float, y1: float, sw: float = 2.4, hl: float = 7.8, hw: float = 7.6, col: str = "#1E2733", dashed: str = "") -> str:
    """Crisp line + filled triangle arrowhead ending exactly at (x1, y1)."""
    dx, dy = x1 - x0, y1 - y0
    dist = math.hypot(dx, dy)
    ux, uy = dx / dist, dy / dist
    nx, ny = -uy, ux
    ex, ey = x1 - ux * (hl * 0.75), y1 - uy * (hl * 0.75)
    bx, by = x1 - ux * hl, y1 - uy * hl
    p1 = (bx + nx * (hw * 0.5), by + ny * (hw * 0.5))
    p2 = (bx - nx * (hw * 0.5), by - ny * (hw * 0.5))
    dash_attr = f' stroke-dasharray="{dashed}"' if dashed else ""
    return f"""
    <g>
      <line x1="{x0:.2f}" y1="{y0:.2f}" x2="{ex:.2f}" y2="{ey:.2f}" stroke="{col}" stroke-width="{sw:.2f}" stroke-linecap="round"{dash_attr}/>
      <polygon points="{x1:.2f},{y1:.2f} {p1[0]:.2f},{p1[1]:.2f} {p2[0]:.2f},{p2[1]:.2f}" fill="{col}"/>
    </g>
    """


def build_svg() -> str:
    gear_d = _gear_path(364.0, 154.0, n_teeth=8, r_outer=15.0, r_root=11.3)

    # Circular 3-arc ReAct loop around (364, 154), radius 35.5
    loop_arcs = []
    cx_l, cy_l, r_l = 364.0, 154.0, 35.5
    for start_deg, end_deg in [(-142, -42), (-18, 78), (102, 198)]:
        a0, a1 = math.radians(start_deg), math.radians(end_deg)
        a_tip = math.radians(end_deg + 8.5)
        a_mid = math.radians(end_deg + 3.5)
        sx, sy = cx_l + r_l * math.cos(a0), cy_l + r_l * math.sin(a0)
        ex, ey = cx_l + r_l * math.cos(a1), cy_l + r_l * math.sin(a1)
        tip_x, tip_y = cx_l + r_l * math.cos(a_tip), cy_l + r_l * math.sin(a_tip)
        tx, ty = -math.sin(a_mid), math.cos(a_mid)
        nx, ny = -ty, tx
        hl, hw = 7.6, 7.2
        bx, by = tip_x - tx * hl, tip_y - ty * hl
        loop_arcs.append(
            f'<path d="M {sx:.2f} {sy:.2f} A {r_l:.2f} {r_l:.2f} 0 0 1 {ex:.2f} {ey:.2f}" '
            f'fill="none" stroke="#1E2733" stroke-width="2.25" stroke-linecap="round"/>'
            f'<polygon points="{tip_x:.2f},{tip_y:.2f} {bx+nx*hw*0.5:.2f},{by+ny*hw*0.5:.2f} {bx-nx*hw*0.5:.2f},{by-ny*hw*0.5:.2f}" fill="#1E2733"/>'
        )
    loop_arcs_svg = "\n".join(loop_arcs)

    # StackAnchor + PPR 8 radial spokes around (268, 646)
    ppr_cx, ppr_cy = 268.0, 646.0
    ppr_spokes = []
    for deg in range(0, 360, 45):
        rad = math.radians(deg)
        x_in, y_in = ppr_cx + 14.5 * math.cos(rad), ppr_cy + 14.5 * math.sin(rad)
        x_out, y_out = ppr_cx + 24.5 * math.cos(rad), ppr_cy + 24.5 * math.sin(rad)
        nx_c, ny_c = ppr_cx + 27.5 * math.cos(rad), ppr_cy + 27.5 * math.sin(rad)
        ppr_spokes.append(
            f'<line x1="{x_in:.2f}" y1="{y_in:.2f}" x2="{x_out:.2f}" y2="{y_out:.2f}" stroke="#1E2733" stroke-width="2.1"/>'
            f'<circle cx="{nx_c:.2f}" cy="{ny_c:.2f}" r="3.7" fill="#E6AF55" stroke="#1E2733" stroke-width="1.85"/>'
        )
    ppr_spokes_svg = "\n".join(ppr_spokes)

    # DFG Def-Use bipartite edges between x_L=347 (r=7.6) and x_R=391 (r=7.6), y=[525, 545, 565]
    dfg_ys = [525.0, 545.0, 565.0]
    dfg_pairs = [(0, 0), (0, 1), (1, 0), (1, 1), (1, 2), (2, 1), (2, 2)]
    dfg_edges_svg = []
    for i_l, i_r in dfg_pairs:
        y0, y1 = dfg_ys[i_l], dfg_ys[i_r]
        dx, dy = 391.0 - 347.0, y1 - y0
        dist = math.hypot(dx, dy)
        ux, uy = dx / dist, dy / dist
        sx, sy = 347.0 + ux * 8.0, y0 + uy * 8.0
        # Slight vertical offset at target so converging arrowheads stay 100% distinct!
        offset_y = (i_l - i_r) * 2.1
        tx, ty = 391.0 - ux * 8.4, y1 - offset_y * 0.55 - uy * 4.2
        dfg_edges_svg.append(_arrow_line(sx, sy, tx, ty, sw=1.7, hl=5.2, hw=4.8, col="#1E2733"))
    dfg_edges_str = "\n".join(dfg_edges_svg)

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="1344" height="756" viewBox="0 0 1344 756" fill="#141920">
  <defs>
    <style>
      text {{
        font-family: 'Roboto', 'Liberation Sans', sans-serif;
        text-rendering: geometricPrecision;
      }}
      .sec-title {{ font-size: 24.5px; font-weight: 700; letter-spacing: -0.2px; fill: #11161D; }}
      .box-title {{ font-size: 18.2px; font-weight: 700; letter-spacing: -0.15px; fill: #141920; }}
      .stage-title {{ font-size: 18.4px; font-weight: 700; letter-spacing: -0.15px; fill: #141920; }}
      .stage-sub {{ font-size: 14.8px; font-weight: 400; fill: #18202A; }}
      .sub-hdr {{ font-size: 15.5px; font-weight: 700; fill: #141920; }}
      .card-hdr {{ font-size: 15.0px; font-weight: 700; fill: #141920; }}
      .call-hdr {{ font-size: 16.5px; font-weight: 700; fill: #141920; }}
      .call-body {{ font-size: 14.4px; font-weight: 400; fill: #1C2430; }}
      .lbl {{ font-size: 14.0px; font-weight: 400; fill: #18202A; }}
      .lbl-med {{ font-size: 14.0px; font-weight: 500; fill: #141920; }}
      .code-txt {{ font-size: 11.2px; font-weight: 500; fill: #1E2530; }}
      .code-kw {{ font-weight: 700; fill: #36638A; }}
      .greek {{ font-family: 'STIXGeneral', 'Liberation Serif', serif; font-style: italic; font-weight: 400; }}
      .sub {{ font-size: 74%; }}
    </style>
    <linearGradient id="winHdrGrad" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#E4ECF4"/>
      <stop offset="100%" stop-color="#D2DCE7"/>
    </linearGradient>
    <linearGradient id="pillSoftGrad" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#EDF2F7"/>
      <stop offset="100%" stop-color="#DCE5EF"/>
    </linearGradient>
  </defs>

  <!-- Pure crisp white canvas -->
  <rect x="0" y="0" width="1344" height="756" fill="#FFFFFF"/>

  <!-- ======================================================================= -->
  <!-- BAND 1: DIAGNOSED PROBLEM                                               -->
  <!-- ======================================================================= -->
  <text x="672" y="37" text-anchor="middle" class="sec-title">Diagnosed Problem: Linear Coding Trajectory Collapse</text>

  <!-- Outer dashed frame (Top Band) -->
  <rect x="16" y="55" width="1312" height="300" rx="18" fill="none"
        stroke="#86909C" stroke-width="2.35" stroke-dasharray="9.5 6"/>

  <!-- 1. Issue & Repo (W_0, q) -->
  <text x="150" y="96" text-anchor="middle" class="box-title">Issue &amp; Repo (W<tspan dy="4" class="sub">0</tspan><tspan dy="-4">, q)</tspan></text>

  <!-- Multi-folder Repo Tree -->
  <polyline points="53,144 53,210 65,210" fill="none" stroke="#1E2733" stroke-width="2.0" stroke-linejoin="round"/>
  <line x1="53" y1="173" x2="65" y2="173" stroke="#1E2733" stroke-width="2.0"/>
  {_folder_svg(40, 124, 28, 21, "amber", 1.95)}
  {_folder_svg(65, 161, 27, 20, "teal", 1.95)}
  {_folder_svg(65, 198, 27, 20, "teal", 1.95)}
  {_code_doc_svg(97, 156, 21, 27)}
  {_code_doc_svg(97, 193, 21, 27)}

  <!-- Real Input Dataset Python Source Card -->
  {_editor_window_frame(131, 130, 128, 67, hdr_h=12.5, rx=6.0, sw=1.95)}
  <line x1="149" y1="144" x2="149" y2="195" stroke="#CBD5E1" stroke-width="1.4"/>
  <text x="140.5" y="156.5" text-anchor="middle" font-size="10.6" font-weight="500" fill="#64748B">1</text>
  <text x="140.5" y="171.5" text-anchor="middle" font-size="10.6" font-weight="500" fill="#64748B">2</text>
  <text x="140.5" y="186.5" text-anchor="middle" font-size="10.6" font-weight="500" fill="#64748B">3</text>
  <text x="154" y="156.5" class="code-txt"><tspan class="code-kw">def</tspan> slugify(s):</text>
  <text x="163" y="171.5" class="code-txt"><tspan class="code-kw">if</tspan> unicode:</text>
  <text x="172" y="186.5" class="code-txt"><tspan class="code-kw">return</tspan> s.lower()</text>

  <!-- Arrow T1 -> T2 -->
  {_arrow_line(268, 163, 299, 163, sw=2.5, hl=8.2, hw=8.0)}

  <!-- 2. Hero Box: Linear ReAct + Grep -->
  <rect x="309" y="71" width="244" height="157" rx="12" fill="#FFFFFF" stroke="#141920" stroke-width="3.0"/>
  <text x="431" y="96" text-anchor="middle" class="box-title">Linear ReAct + Grep</text>

  <!-- Left ReAct Agent Loop + {{Gear}} -->
  {loop_arcs_svg}
  <path d="{gear_d}" fill="#7C98B0" stroke="#1E2733" stroke-width="1.95" stroke-linejoin="round"/>
  <circle cx="364" cy="154" r="7.4" fill="#9BB5CA" stroke="none"/>
  <circle cx="364" cy="154" r="5.6" fill="#FFFFFF" stroke="#1E2733" stroke-width="1.95"/>
  <text x="342.5" y="160.5" text-anchor="middle" font-size="23.5" font-weight="500" fill="#1E2733">{{</text>
  <text x="385.5" y="160.5" text-anchor="middle" font-size="23.5" font-weight="500" fill="#1E2733">}}</text>
  <text x="364" y="211" text-anchor="middle" class="lbl-med">Think / Edit</text>

  <!-- Center Plus -->
  <line x1="413" y1="154" x2="426" y2="154" stroke="#1E2733" stroke-width="2.6" stroke-linecap="round"/>
  <line x1="419.5" y1="147.5" x2="419.5" y2="160.5" stroke="#1E2733" stroke-width="2.6" stroke-linecap="round"/>

  <!-- Right Grep Terminal + Magnifier -->
  {_editor_window_frame(440, 123, 84, 51, hdr_h=12.0, rx=5.5, dark_hdr=True, sw=1.95)}
  <text x="447" y="150" font-size="11.4" font-weight="500" fill="#18202A">$ rg "slugify"</text>
  <text x="447" y="164" font-size="12.0" font-weight="700" fill="#475569">...</text>
  <!-- Crisp Magnifying Glass -->
  <g transform="translate(520,166)">
    <line x1="7.2" y1="7.2" x2="17.5" y2="17.5" stroke="#1E2733" stroke-width="6.4" stroke-linecap="round"/>
    <line x1="8.2" y1="8.2" x2="17.0" y2="17.0" stroke="#DF6E56" stroke-width="3.4" stroke-linecap="round"/>
    <circle cx="0" cy="0" r="11.6" fill="#CBD5E1" stroke="#1E2733" stroke-width="1.95"/>
    <circle cx="0" cy="0" r="8.2" fill="#F8FAFC" stroke="#1E2733" stroke-width="1.5"/>
    <path d="M -4.8 -2.5 A 5.5 5.5 0 0 1 2.2 -5.0" fill="none" stroke="#93C5FD" stroke-width="1.6" stroke-linecap="round"/>
  </g>
  <text x="485" y="198" text-anchor="middle" class="lbl-med">3–5 Unanchored</text>
  <text x="485" y="215" text-anchor="middle" class="lbl-med">Turns</text>

  <!-- Arrow T2 -> T3 -->
  {_arrow_line(563, 163, 594, 163, sw=2.5, hl=8.2, hw=8.0)}

  <!-- 3. Weak Public Tests (T_pub) -->
  <text x="699" y="96" text-anchor="middle" class="box-title">Weak Public Tests (T<tspan dy="4" class="sub">pub</tspan><tspan dy="-4">)</tspan></text>
  {_editor_window_frame(605, 118, 168, 56, hdr_h=11.0, rx=5.5, sw=1.75)}
  {_editor_window_frame(615, 127, 171, 58, hdr_h=11.0, rx=5.5, sw=1.8)}
  {_editor_window_frame(625, 136, 175, 62, hdr_h=11.5, rx=5.5, sw=1.95)}
  <text x="633" y="164" class="code-txt"><tspan class="code-kw">assert</tspan> slugify("A B") == "a-b"</text>
  <text x="633" y="180" class="code-txt"><tspan class="code-kw">assert</tspan> slugify("Hi!") == "hi"</text>
  <!-- T_pub: 3/3 Pass Badge -->
  <rect x="698" y="190" width="106" height="25" rx="5.5" fill="#38648B" stroke="#1E2733" stroke-width="1.85"/>
  <text x="751" y="206.5" text-anchor="middle" font-size="13.2" font-weight="700" fill="#FFFFFF">T<tspan dy="3" class="sub">pub</tspan><tspan dy="-3">: 3/3 Pass</tspan></text>

  <!-- Arrow T3 -> T4 -->
  {_arrow_line(810, 163, 839, 163, sw=2.5, hl=8.2, hw=8.0)}

  <!-- 4. Hero Box: Single-Branch Edits -->
  <rect x="848" y="71" width="230" height="157" rx="12" fill="#FFFFFF" stroke="#141920" stroke-width="3.0"/>
  <text x="963" y="96" text-anchor="middle" class="box-title">Single-Branch Edits</text>

  <!-- State circles S_0 -> S_1 -> S_2 -> S_3 -->
  <circle cx="877" cy="147" r="15.5" fill="#DCE5EE" stroke="#1E2733" stroke-width="2.0"/>
  <text x="877" y="151.5" text-anchor="middle" font-size="14.2" font-weight="500">S<tspan dy="3.5" class="sub">0</tspan></text>
  {_arrow_line(893.5, 147, 916.0, 147, sw=2.1, hl=6.8, hw=6.8)}

  <circle cx="933" cy="147" r="15.5" fill="#DCE5EE" stroke="#1E2733" stroke-width="2.0"/>
  <text x="933" y="151.5" text-anchor="middle" font-size="14.2" font-weight="500">S<tspan dy="3.5" class="sub">1</tspan></text>
  {_arrow_line(949.5, 147, 972.5, 147, sw=2.1, hl=6.8, hw=6.8)}

  <circle cx="990" cy="147" r="15.5" fill="#DCE5EE" stroke="#1E2733" stroke-width="2.0"/>
  <text x="990" y="151.5" text-anchor="middle" font-size="14.2" font-weight="500">S<tspan dy="3.5" class="sub">2</tspan></text>
  {_arrow_line(1006.5, 147, 1029.0, 147, sw=2.1, hl=6.8, hw=6.8)}

  <circle cx="1046" cy="147" r="15.5" fill="#DCE5EE" stroke="#1E2733" stroke-width="2.0"/>
  <text x="1046" y="151.5" text-anchor="middle" font-size="14.2" font-weight="500">S<tspan dy="3.5" class="sub">3</tspan></text>
  <!-- Crisp, unclipped Coral X mark above S_3 -->
  <g transform="translate(1046,127)">
    <line x1="-6.8" y1="-6.8" x2="6.8" y2="6.8" stroke="#FFFFFF" stroke-width="5.8" stroke-linecap="round"/>
    <line x1="6.8" y1="-6.8" x2="-6.8" y2="6.8" stroke="#FFFFFF" stroke-width="5.8" stroke-linecap="round"/>
    <line x1="-6.5" y1="-6.5" x2="6.5" y2="6.5" stroke="#DF6E56" stroke-width="3.8" stroke-linecap="round"/>
    <line x1="6.5" y1="-6.5" x2="-6.5" y2="6.5" stroke="#DF6E56" stroke-width="3.8" stroke-linecap="round"/>
  </g>
  <!-- Curved Overwrite / Undo dashed coral arc -->
  <path d="M 885 163 Q 961 213 1034 166" fill="none" stroke="#D4644E" stroke-width="2.2" stroke-dasharray="6.5 4.5" stroke-linecap="round"/>
  <polygon points="1038.5,163.0 1029.2,164.6 1033.8,171.6" fill="#D4644E"/>
  <text x="963" y="211" text-anchor="middle" class="lbl-med">Overwrite / Undo</text>

  <!-- Arrow T4 -> T5 -->
  {_arrow_line(1088, 163, 1118, 163, sw=2.5, hl=8.2, hw=8.0)}

  <!-- 5. Overfitted Patch -->
  <text x="1217" y="96" text-anchor="middle" class="box-title">Overfitted Patch</text>
  <!-- Horizontal Bar Chart -->
  <text x="1162" y="137" text-anchor="end" font-size="13.8" font-weight="500">T<tspan dy="3.5" class="sub">pub</tspan></text>
  <rect x="1170" y="123" width="126" height="18.5" fill="#38648B" stroke="#1E2733" stroke-width="1.9"/>
  <line x1="1171.5" y1="125" x2="1294.5" y2="125" stroke="#5B88B0" stroke-width="1.4"/>

  <text x="1162" y="165" text-anchor="end" font-size="13.8" font-weight="500">T<tspan dy="3.5" class="sub">gold</tspan></text>
  <rect x="1170" y="150.5" width="49" height="18.5" fill="#DF6E56" stroke="#1E2733" stroke-width="1.9"/>
  <line x1="1171.5" y1="152.5" x2="1217.5" y2="152.5" stroke="#EE937F" stroke-width="1.4"/>

  <text x="1162" y="192" text-anchor="end" font-size="13.8" font-weight="500">Undo</text>
  <rect x="1170" y="178" width="81" height="18.5" fill="#E6AF55" stroke="#1E2733" stroke-width="1.9"/>
  <line x1="1171.5" y1="180" x2="1249.5" y2="180" stroke="#F5CE85" stroke-width="1.4"/>

  <polyline points="1170,114 1170,205 1302,205" fill="none" stroke="#1E2733" stroke-width="2.15" stroke-linecap="round" stroke-linejoin="round"/>
  <text x="1225" y="226" text-anchor="middle" class="lbl-med">Plausible ≠ Gold-Valid</text>

  <!-- ======================================================================= -->
  <!-- TOP-BAND DIAGNOSTIC CALLOUTS (3 DASHED BOXES)                           -->
  <!-- ======================================================================= -->

  <!-- Callout 1: Exploration Drift -->
  {_arrow_line(371, 260, 392, 234, sw=2.1, hl=7.5, hw=7.4, col="#2D3748", dashed="6 4")}
  <rect x="137" y="260" width="293" height="80" rx="12" fill="#FFFFFF"
        stroke="#2D3748" stroke-width="2.2" stroke-dasharray="8.5 5.5"/>
  {_folder_svg(152, 274, 51, 41, "amber", 2.1)}
  <!-- Crisp Compass Icon -->
  <g transform="translate(203,312)">
    <circle cx="0" cy="0" r="18.0" fill="#8DA4B8" stroke="#1E2733" stroke-width="2.1"/>
    <circle cx="0" cy="0" r="13.6" fill="#F8FAFC" stroke="#1E2733" stroke-width="1.65"/>
    <line x1="0" y1="-13.2" x2="0" y2="-10.2" stroke="#1E2733" stroke-width="1.6"/>
    <line x1="0" y1="10.2" x2="0" y2="13.2" stroke="#1E2733" stroke-width="1.6"/>
    <line x1="-13.2" y1="0" x2="-10.2" y2="0" stroke="#1E2733" stroke-width="1.6"/>
    <line x1="10.2" y1="0" x2="13.2" y2="0" stroke="#1E2733" stroke-width="1.6"/>
    <g transform="rotate(38)">
      <polygon points="0,-9.8 3.2,0 -3.2,0" fill="#DF6E56" stroke="#1E2733" stroke-width="1.3" stroke-linejoin="round"/>
      <polygon points="0,9.8 3.2,0 -3.2,0" fill="#DCE5EE" stroke="#1E2733" stroke-width="1.3" stroke-linejoin="round"/>
      <circle cx="0" cy="0" r="1.6" fill="#1E2733"/>
    </g>
  </g>
  <text x="233" y="285" class="call-hdr">Exploration Drift</text>
  <text x="233" y="306" class="call-body">Unanchored grep bloats</text>
  <text x="233" y="325" class="call-body">context &amp; busts KV cache</text>

  <!-- Callout 2: Weak-Oracle Overfitting -->
  {_arrow_line(670, 260, 670, 224, sw=2.1, hl=7.5, hw=7.4, col="#2D3748", dashed="6 4")}
  <rect x="520" y="260" width="301" height="80" rx="12" fill="#FFFFFF"
        stroke="#2D3748" stroke-width="2.2" stroke-dasharray="8.5 5.5"/>
  <!-- Crisp 3D-rimmed Sieve Funnel + Clean Particles + Symmetric Bug -->
  <g>
    <!-- Cone & Spout -->
    <path d="M 540 289 L 558 313 L 558 330 L 566 325 L 566 313 L 584 289 Z"
          fill="#CEDAE6" stroke="#1E2733" stroke-width="2.05" stroke-linejoin="round"/>
    <path d="M 545 292 L 560 312 L 560 327" fill="none" stroke="#EDF2F7" stroke-width="1.6" stroke-linecap="round"/>
    <!-- Elliptical Funnel Mouth -->
    <ellipse cx="562" cy="289" rx="22" ry="5.2" fill="#9FB2C4" stroke="#1E2733" stroke-width="2.05"/>
    <!-- Clean Candidate Spheres entering Sieve (no ambiguous stem line) -->
    <circle cx="553.5" cy="284.5" r="3.9" fill="#DF6E56" stroke="#1E2733" stroke-width="1.7"/>
    <circle cx="563.5" cy="276.0" r="4.1" fill="#E6AF55" stroke="#1E2733" stroke-width="1.7"/>
    <circle cx="572.5" cy="285.5" r="3.8" fill="#629B9F" stroke="#1E2733" stroke-width="1.7"/>
    <!-- Crisp Escaped Coral Beetle Bug -->
    <g transform="translate(587,316)">
      <!-- 6 Symmetric Jointed Legs -->
      <polyline points="-6,-4 -11,-7 -13,-5" fill="none" stroke="#1E2733" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"/>
      <polyline points="-7,1 -12,1 -13,4" fill="none" stroke="#1E2733" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"/>
      <polyline points="-6,6 -11,9 -12,12" fill="none" stroke="#1E2733" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"/>
      <polyline points="6,-4 11,-7 13,-5" fill="none" stroke="#1E2733" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"/>
      <polyline points="7,1 12,1 13,4" fill="none" stroke="#1E2733" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"/>
      <polyline points="6,6 11,9 12,12" fill="none" stroke="#1E2733" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"/>
      <!-- Antennae & Head -->
      <path d="M -2.2 -9.5 Q -4.8 -14.2 -7.2 -14.5" fill="none" stroke="#1E2733" stroke-width="1.6" stroke-linecap="round"/>
      <path d="M 2.2 -9.5 Q 4.8 -14.2 7.2 -14.5" fill="none" stroke="#1E2733" stroke-width="1.6" stroke-linecap="round"/>
      <path d="M -4.2 -6.8 A 4.2 4.2 0 0 1 4.2 -6.8 Z" fill="#C5553E" stroke="#1E2733" stroke-width="1.75"/>
      <!-- Shell -->
      <ellipse cx="0" cy="1.8" rx="7.2" ry="8.8" fill="#DF6E56" stroke="#1E2733" stroke-width="1.85"/>
      <line x1="0" y1="-6.6" x2="0" y2="10.4" stroke="#1E2733" stroke-width="1.6"/>
    </g>
  </g>
  <text x="611" y="285" class="call-hdr">Weak-Oracle Overfitting</text>
  <text x="611" y="306" class="call-body">Narrow guards pass T<tspan dy="3.5" class="sub">pub</tspan></text>
  <text x="611" y="325" class="call-body">yet fail edge invariants</text>

  <!-- Callout 3: Deceptive CoT & Patch Undo -->
  {_arrow_line(970, 260, 949, 234, sw=2.1, hl=7.5, hw=7.4, col="#2D3748", dashed="6 4")}
  <rect x="898" y="260" width="333" height="80" rx="12" fill="#FFFFFF"
        stroke="#2D3748" stroke-width="2.2" stroke-dasharray="8.5 5.5"/>
  <!-- Intertwined Crossing Ribbon Arrows (Slate under, Amber over) -->
  <g>
    <!-- Slate arrow (top-left -> bottom-right) -->
    <path d="M 911 281 L 923 281 C 937 281 941 311 955 311 L 958 311 L 958 305 L 973 315.5 L 958 326 L 958 320 L 955 320 C 936 320 932 290 923 290 L 911 290 Z"
          fill="#6E869C" stroke="#1E2733" stroke-width="2.0" stroke-linejoin="round"/>
    <!-- White separation bridge at crossing -->
    <path d="M 929 314 C 937 306 941 294 949 286" fill="none" stroke="#FFFFFF" stroke-width="14.5" stroke-linecap="round"/>
    <!-- Amber arrow (bottom-left -> top-right, crossing cleanly OVER slate) -->
    <path d="M 911 311 L 923 311 C 932 311 936 281 955 281 L 958 281 L 958 275 L 973 285.5 L 958 296 L 958 290 L 955 290 C 941 290 937 320 923 320 L 911 320 Z"
          fill="#E6AF55" stroke="#1E2733" stroke-width="2.0" stroke-linejoin="round"/>
  </g>
  <text x="985" y="285" class="call-hdr">Deceptive CoT &amp; Patch Undo</text>
  <text x="985" y="306" class="call-body">Unverified edits overwrite valid</text>
  <text x="985" y="325" class="call-body">fixes on one branch</text>

  <!-- ======================================================================= -->
  <!-- BAND 2: PROPOSED FRAMEWORK: EURYNOME                                    -->
  <!-- ======================================================================= -->
  <text x="672" y="388" text-anchor="middle" class="sec-title">Proposed Framework: EURYNOME</text>

  <!-- Outer dashed frame (Bottom Band) -->
  <rect x="16" y="405" width="1312" height="337" rx="18" fill="none"
        stroke="#86909C" stroke-width="2.35" stroke-dasharray="9.5 6"/>

  <!-- ======================================================================= -->
  <!-- STAGE 1: SYMBOLIC-CAUSAL GROUNDING (SCG)                                -->
  <!-- ======================================================================= -->
  <rect x="28" y="420" width="409" height="308" rx="15" fill="#FFFFFF" stroke="#8D96A0" stroke-width="3.1"/>
  <text x="232.5" y="447" text-anchor="middle" class="stage-title">Stage 1: Symbolic-Causal Grounding (SCG)</text>
  <text x="232.5" y="468" text-anchor="middle" class="stage-sub">Zero-LLM Static Prefix P<tspan dy="3.5" class="sub">0</tspan><tspan dy="-3.5"> (74.2% KV-Cache Hit)</tspan></text>

  <!-- Stage 1 Left Sub-Box: Inputs -->
  <rect x="41" y="485" width="142" height="227" rx="11" fill="#FFFFFF"
        stroke="#2D3748" stroke-width="2.1" stroke-dasharray="8 5.5"/>
  <text x="112" y="507" text-anchor="middle" class="sub-hdr">Inputs</text>

  <!-- Icon S1a: UnicodeError / line 42 Traceback Window -->
  {_editor_window_frame(52, 519, 120, 74, hdr_h=11.5, rx=5.5, sw=1.9)}
  <text x="112" y="544" text-anchor="middle" font-size="11.2" font-weight="500" fill="#9E3329">UnicodeError / line 42</text>
  <rect x="53.5" y="564" width="117" height="12.5" fill="#FADCD6"/>
  <line x1="68" y1="549" x2="68" y2="591" stroke="#CBD5E1" stroke-width="1.3"/>
  <text x="60.5" y="559" text-anchor="middle" font-size="9.8" font-weight="500" fill="#64748B">1</text>
  <text x="60.5" y="573.5" text-anchor="middle" font-size="9.8" font-weight="500" fill="#9E3329">2</text>
  <text x="60.5" y="587" text-anchor="middle" font-size="9.8" font-weight="500" fill="#64748B">3</text>
  <line x1="75" y1="555" x2="128" y2="555" stroke="#94A3B8" stroke-width="2.4" stroke-linecap="round"/>
  <line x1="82" y1="560" x2="116" y2="560" stroke="#B0BEC5" stroke-width="2.2" stroke-linecap="round"/>
  <line x1="83" y1="570.5" x2="112" y2="570.5" stroke="#D9604A" stroke-width="2.8" stroke-linecap="round"/>
  <line x1="117" y1="570.5" x2="139" y2="570.5" stroke="#D9604A" stroke-width="2.8" stroke-linecap="round"/>
  <line x1="83" y1="583.5" x2="105" y2="583.5" stroke="#94A3B8" stroke-width="2.4" stroke-linecap="round"/>
  <line x1="75" y1="588.5" x2="120" y2="588.5" stroke="#CBD5E1" stroke-width="2.2" stroke-linecap="round"/>

  <!-- Plus sign -->
  <line x1="106" y1="608" x2="118" y2="608" stroke="#1E2733" stroke-width="2.5" stroke-linecap="round"/>
  <line x1="112" y1="602" x2="112" y2="614" stroke="#1E2733" stroke-width="2.5" stroke-linecap="round"/>

  <!-- Icon S1b: Base Repo (W_0) 5-Folder Hierarchy Tree -->
  <line x1="111" y1="638" x2="111" y2="645" stroke="#1E2733" stroke-width="1.9"/>
  <polyline points="85,650 85,645 129,645 129,650" fill="none" stroke="#1E2733" stroke-width="1.9" stroke-linejoin="round"/>
  <line x1="129" y1="662" x2="129" y2="668" stroke="#1E2733" stroke-width="1.9"/>
  <polyline points="110,673 110,668 145,668 145,673" fill="none" stroke="#1E2733" stroke-width="1.9" stroke-linejoin="round"/>
  {_folder_svg(100, 622, 22, 16.5, "amber", 1.85)}
  {_folder_svg(74, 646, 22, 16.5, "teal", 1.85)}
  {_folder_svg(118, 646, 22, 16.5, "amber", 1.85)}
  {_folder_svg(99, 669, 22, 16.5, "teal", 1.85)}
  {_folder_svg(134, 669, 22, 16.5, "teal", 1.85)}
  <text x="112" y="701" text-anchor="middle" class="lbl-med">Base Repo (W<tspan dy="3.5" class="sub">0</tspan><tspan dy="-3.5">)</tspan></text>

  <!-- Arrow Inputs -> Program Graph & Slice -->
  {_arrow_line(184, 598, 213, 598, sw=2.3, hl=7.5, hw=7.4)}

  <!-- Stage 1 Right Sub-Box: Program Graph & Slice -->
  <rect x="216" y="485" width="208" height="227" rx="11" fill="#FFFFFF"
        stroke="#2D3748" stroke-width="2.1" stroke-dasharray="8 5.5"/>
  <text x="320" y="507" text-anchor="middle" class="sub-hdr">Program Graph &amp; Slice</text>

  <!-- Icon S1c: AST / CFG Blocks -->
  <rect x="253" y="516" width="30" height="10.5" rx="5.2" fill="#DCE5EE" stroke="#1E2733" stroke-width="1.85"/>
  {_arrow_line(268, 527.0, 268, 535.0, sw=1.75, hl=4.8, hw=4.8)}
  <polygon points="268,535.5 281,543.5 268,551.5 255,543.5" fill="#EDF2F7" stroke="#1E2733" stroke-width="1.85" stroke-linejoin="round"/>
  <polyline points="255,543.5 245,543.5 245,548.0" fill="none" stroke="#1E2733" stroke-width="1.75" stroke-linejoin="round"/>
  <polygon points="245,552.0 242.2,547.2 247.8,547.2" fill="#1E2733"/>
  <polyline points="281,543.5 291,543.5 291,548.0" fill="none" stroke="#1E2733" stroke-width="1.75" stroke-linejoin="round"/>
  <polygon points="291,552.0 288.2,547.2 293.8,547.2" fill="#1E2733"/>
  <rect x="234" y="552.5" width="22" height="11.5" rx="2.5" fill="#DCE5EE" stroke="#1E2733" stroke-width="1.85"/>
  <rect x="280" y="552.5" width="22" height="11.5" rx="2.5" fill="#DCE5EE" stroke="#1E2733" stroke-width="1.85"/>
  <polyline points="245,564 245,571.5 252.5,571.5" fill="none" stroke="#1E2733" stroke-width="1.75" stroke-linejoin="round"/>
  <polygon points="256.2,571.5 251.4,568.8 251.4,574.2" fill="#1E2733"/>
  <polyline points="291,564 291,571.5 283.5,571.5" fill="none" stroke="#1E2733" stroke-width="1.75" stroke-linejoin="round"/>
  <polygon points="279.8,571.5 284.6,568.8 284.6,574.2" fill="#1E2733"/>
  <rect x="256.5" y="566" width="23" height="11" rx="2.5" fill="#DCE5EE" stroke="#1E2733" stroke-width="1.85"/>
  <text x="268" y="592" text-anchor="middle" class="lbl-med">AST / CFG</text>
  <text x="268" y="608" text-anchor="middle" class="lbl-med">Blocks</text>

  <!-- Icon S1d: DFG Def-Use -->
  {dfg_edges_str}
  <circle cx="347" cy="525" r="7.6" fill="#629B9F" stroke="#1E2733" stroke-width="1.9"/>
  <circle cx="347" cy="545" r="7.6" fill="#629B9F" stroke="#1E2733" stroke-width="1.9"/>
  <circle cx="347" cy="565" r="7.6" fill="#629B9F" stroke="#1E2733" stroke-width="1.9"/>
  <circle cx="391" cy="525" r="7.6" fill="#94A3B8" stroke="#1E2733" stroke-width="1.9"/>
  <circle cx="391" cy="545" r="7.6" fill="#38648B" stroke="#1E2733" stroke-width="1.9"/>
  <circle cx="391" cy="565" r="7.6" fill="#94A3B8" stroke="#1E2733" stroke-width="1.9"/>
  <text x="369" y="592" text-anchor="middle" class="lbl-med">DFG</text>
  <text x="369" y="608" text-anchor="middle" class="lbl-med">Def-Use</text>

  <!-- Icon S1e: StackAnchor + PPR -->
  {ppr_spokes_svg}
  <circle cx="268" cy="646" r="14.8" fill="#E6AF55" stroke="#1E2733" stroke-width="2.05"/>
  <circle cx="268" cy="646" r="12.2" fill="none" stroke="#F6D18B" stroke-width="1.2"/>
  <!-- Crisp Vector Anchor Symbol inside Hub -->
  <circle cx="268" cy="637.5" r="2.1" fill="none" stroke="#1E2733" stroke-width="1.75"/>
  <line x1="268" y1="639.6" x2="268" y2="653.5" stroke="#1E2733" stroke-width="1.95" stroke-linecap="round"/>
  <line x1="263.5" y1="643.2" x2="272.5" y2="643.2" stroke="#1E2733" stroke-width="1.8" stroke-linecap="round"/>
  <path d="M 261.2 648.2 A 6.8 6.2 0 0 0 274.8 648.2" fill="none" stroke="#1E2733" stroke-width="1.95" stroke-linecap="round"/>
  <polyline points="259.8,649.8 261.2,647.2 263.4,648.8" fill="none" stroke="#1E2733" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round"/>
  <polyline points="272.6,648.8 274.8,647.2 276.2,649.8" fill="none" stroke="#1E2733" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round"/>
  <text x="268" y="688" text-anchor="middle" class="lbl-med">StackAnchor</text>
  <text x="268" y="704" text-anchor="middle" class="lbl-med">+ PPR</text>

  <!-- Icon S1f: Static Slice (S_fault) + Red Pushpin -->
  <g>
    <path d="M 350.5 620 L 375 620 L 386 631 L 386 667.5 Q 386 670 383.5 670 L 350.5 670 Q 348 670 348 667.5 L 348 622.5 Q 348 620 350.5 620 Z"
          fill="#F5F8FB" stroke="#1E2733" stroke-width="1.95" stroke-linejoin="round"/>
    <path d="M 375 620 L 375 631 L 386 631 Z" fill="#CBD5E1" stroke="#1E2733" stroke-width="1.75" stroke-linejoin="round"/>
    <!-- Context & Highlighted Fault-Slice Lines -->
    <line x1="354" y1="630" x2="369" y2="630" stroke="#B0BEC5" stroke-width="2.1" stroke-linecap="round"/>
    <line x1="357" y1="636" x2="377" y2="636" stroke="#94A3B8" stroke-width="2.1" stroke-linecap="round"/>
    <rect x="352.5" y="640.5" width="29" height="11.5" rx="1.5" fill="#D8EEEC"/>
    <line x1="356" y1="644" x2="378" y2="644" stroke="#4D8B90" stroke-width="2.5" stroke-linecap="round"/>
    <line x1="356" y1="649" x2="375" y2="649" stroke="#4D8B90" stroke-width="2.5" stroke-linecap="round"/>
    <rect x="352.5" y="653" width="29" height="5.5" rx="1.2" fill="#FADCD6"/>
    <line x1="356" y1="655.8" x2="377" y2="655.8" stroke="#DF6E56" stroke-width="2.5" stroke-linecap="round"/>
    <line x1="354" y1="663" x2="373" y2="663" stroke="#B0BEC5" stroke-width="2.1" stroke-linecap="round"/>
    {_pushpin_svg(379.5, 636.5, angle_deg=42.0, kind="coral", scale=1.0)}
  </g>
  <text x="369" y="688" text-anchor="middle" class="lbl-med">Static Slice</text>
  <text x="369" y="704" text-anchor="middle" class="lbl-med">(S<tspan dy="3.5" class="sub">fault</tspan><tspan dy="-3.5">)</tspan></text>

  <!-- Arrow Stage 1 -> Stage 2 -->
  {_arrow_line(438, 581, 463, 581, sw=2.7, hl=8.5, hw=8.4)}

  <!-- ======================================================================= -->
  <!-- STAGE 2: CARVED DIFFERENTIAL TEST ORACLE (CDTO)                         -->
  <!-- ======================================================================= -->
  <rect x="466" y="420" width="414" height="308" rx="15" fill="#FFFFFF" stroke="#8D96A0" stroke-width="3.1"/>
  <text x="673" y="447" text-anchor="middle" class="stage-title">Stage 2: Carved Differential Test Oracle (CDTO)</text>
  <text x="673" y="468" text-anchor="middle" class="stage-sub">Differential Carving &amp; CoT-AST Verification</text>

  <!-- Stage 2 Left Sub-Box: Differential Carving -->
  <rect x="482" y="485" width="185" height="227" rx="11" fill="#FFFFFF"
        stroke="#2D3748" stroke-width="2.1" stroke-dasharray="8 5.5"/>
  <text x="574.5" y="507" text-anchor="middle" class="sub-hdr">Differential Carving</text>
  <text x="574.5" y="534" text-anchor="middle" class="lbl-med">Contract &amp; Witness</text>
  <line x1="569" y1="547" x2="580" y2="547" stroke="#1E2733" stroke-width="2.3" stroke-linecap="round"/>
  <line x1="574.5" y1="541.5" x2="574.5" y2="552.5" stroke="#1E2733" stroke-width="2.3" stroke-linecap="round"/>
  <text x="574.5" y="567" text-anchor="middle" class="lbl-med">Exec(W<tspan dy="3.5" class="sub">0</tspan><tspan dy="-3.5">, t*)</tspan></text>
  {_arrow_line(574.5, 574, 574.5, 597, sw=2.1, hl=7.2, hw=7.0)}

  <!-- Icon S2a: Carved Suite (T_carve) Table -->
  <g>
    <defs>
      <clipPath id="clipCarveTbl">
        <rect x="492" y="601" width="165" height="99" rx="7"/>
      </clipPath>
    </defs>
    <rect x="492" y="601" width="165" height="99" rx="7" fill="#FFFFFF"/>
    <rect x="492" y="601" width="165" height="25" fill="url(#winHdrGrad)" clip-path="url(#clipCarveTbl)"/>
    <line x1="492" y1="626" x2="657" y2="626" stroke="#64748B" stroke-width="1.6"/>
    <line x1="492" y1="651" x2="657" y2="651" stroke="#94A3B8" stroke-width="1.4"/>
    <line x1="492" y1="675.5" x2="657" y2="675.5" stroke="#94A3B8" stroke-width="1.4"/>
    <rect x="492" y="601" width="165" height="99" rx="7" fill="none" stroke="#475569" stroke-width="1.85"/>

    <text x="574.5" y="618.5" text-anchor="middle" font-size="14.2" font-weight="700">Carved Suite (T<tspan dy="3.2" class="sub">carve</tspan><tspan dx="1.0" dy="-3.2">)</tspan></text>

    <rect x="498" y="630" width="46" height="17" rx="5" fill="#DF6E56"/>
    <text x="506.5" y="642.5" font-size="11.4" font-weight="700" fill="#FFFFFF">F</text>
    {_arrow_line(515.5, 638.6, 526.0, 638.6, sw=1.7, hl=4.2, hw=4.4, col="#FFFFFF")}
    <text x="528.0" y="642.5" font-size="11.4" font-weight="700" fill="#FFFFFF">P</text>
    <text x="551" y="643" font-size="12.8" font-weight="500" fill="#18202A">Failure Witness</text>

    <rect x="498" y="654.5" width="46" height="17" rx="5" fill="#629B9F"/>
    <text x="521" y="667" text-anchor="middle" font-size="11.2" font-weight="700" fill="#FFFFFF">Bound</text>
    <text x="551" y="667.5" font-size="12.8" font-weight="500" fill="#18202A">Boundary Probe</text>

    <rect x="498" y="679" width="46" height="17" rx="5" fill="#38648B"/>
    <text x="506.0" y="691.5" font-size="11.4" font-weight="700" fill="#FFFFFF">P</text>
    {_arrow_line(515.5, 687.6, 526.0, 687.6, sw=1.7, hl=4.2, hw=4.4, col="#FFFFFF")}
    <text x="528.0" y="691.5" font-size="11.4" font-weight="700" fill="#FFFFFF">P</text>
    <text x="551" y="692" font-size="12.8" font-weight="500" fill="#18202A">Regression Suite</text>
  </g>

  <!-- Patch W_k Connector Pill & Fork Arrows -->
  <line x1="667" y1="601" x2="679" y2="601" stroke="#1E2733" stroke-width="2.2"/>
  <rect x="679" y="578" width="44" height="46" rx="7" fill="url(#pillSoftGrad)" stroke="#475569" stroke-width="1.8"/>
  <text x="701" y="596" text-anchor="middle" font-size="13.2" font-weight="500">Patch</text>
  <text x="701" y="614" text-anchor="middle" font-size="13.4" font-weight="500">W<tspan dy="3.2" class="sub">k</tspan></text>
  <path d="M 723 601 L 730 601 Q 736 601 736 595 L 736 547 Q 736 541 742 541 L 744 541"
        fill="none" stroke="#1E2733" stroke-width="2.2" stroke-linecap="round"/>
  <polygon points="748.5,541 741.5,537.2 741.5,544.8" fill="#1E2733"/>
  <path d="M 723 601 L 730 601 Q 736 601 736 607 L 736 655 Q 736 661 742 661 L 744 661"
        fill="none" stroke="#1E2733" stroke-width="2.2" stroke-linecap="round"/>
  <polygon points="748.5,661 741.5,657.2 741.5,664.8" fill="#1E2733"/>

  <!-- Stage 2 Right Top Hero Box: Calibrated Pass -->
  <rect x="750" y="485" width="118" height="111" rx="10.5" fill="#FFFFFF" stroke="#141920" stroke-width="2.8"/>
  <text x="809" y="506" text-anchor="middle" class="card-hdr">Calibrated Pass</text>
  <!-- Icon S2b: 4-Bar Chart -->
  <rect x="776" y="546" width="12" height="22" fill="#38648B" stroke="#1E2733" stroke-width="1.8"/>
  <rect x="794" y="530" width="12" height="38" fill="#629B9F" stroke="#1E2733" stroke-width="1.8"/>
  <rect x="812" y="542" width="12" height="26" fill="#E6AF55" stroke="#1E2733" stroke-width="1.8"/>
  <rect x="830" y="519" width="12" height="49" fill="#DF6E56" stroke="#1E2733" stroke-width="1.8"/>
  <polyline points="769,517 769,568 850,568" fill="none" stroke="#1E2733" stroke-width="2.05" stroke-linecap="round" stroke-linejoin="round"/>
  <text x="809" y="587" text-anchor="middle" font-size="14.5" font-weight="500">(a<tspan dy="3.5" class="sub">k</tspan><tspan dy="-3.5">, q</tspan><tspan dy="3.5" class="sub">k</tspan><tspan dy="-3.5">)</tspan></text>

  <!-- Stage 2 Right Bottom Hero Box: CoT-AST Audit -->
  <rect x="750" y="606" width="118" height="108" rx="10.5" fill="#FFFFFF" stroke="#141920" stroke-width="2.8"/>
  <text x="809" y="626" text-anchor="middle" class="card-hdr">CoT-AST Audit</text>
  <!-- Icon S2c: Diverging CoT vs AST Curves -->
  <path d="M 769 676 Q 804 673 827 642" fill="none" stroke="#2B5B84" stroke-width="2.45" stroke-linecap="round"/>
  <path d="M 769 676 Q 801 672 827 679" fill="none" stroke="#D9654F" stroke-width="2.45" stroke-linecap="round"/>
  <polyline points="768,636 768,687 836,687" fill="none" stroke="#1E2733" stroke-width="2.05" stroke-linecap="round" stroke-linejoin="round"/>
  <text x="832" y="645" font-size="11.6" font-weight="500" fill="#18202A">CoT</text>
  <text x="832" y="681" font-size="11.6" font-weight="500" fill="#18202A">AST</text>
  <text x="809" y="704.5" text-anchor="middle" font-size="12.3" font-weight="500">Divergence D<tspan dy="3.0" class="sub">div</tspan><tspan dy="-3.0">(</tspan><tspan class="greek" font-size="14.2">τ</tspan><tspan dy="3.0" class="sub">k</tspan><tspan dy="-3.0">)</tspan></text>

  <!-- Arrow Stage 2 -> Stage 3 -->
  {_arrow_line(881, 581, 905, 581, sw=2.7, hl=8.5, hw=8.4)}

  <!-- ======================================================================= -->
  <!-- STAGE 3: DIRICHLET COUNTERFACTUAL SEARCH (DUCS)                         -->
  <!-- ======================================================================= -->
  <rect x="908" y="420" width="408" height="308" rx="15" fill="#FFFFFF" stroke="#8D96A0" stroke-width="3.1"/>
  <text x="1112" y="447" text-anchor="middle" class="stage-title">Stage 3: Dirichlet Counterfactual Search (DUCS)</text>
  <text x="1112" y="468" text-anchor="middle" class="stage-sub">Isolated Side-Git Search &amp; Certified Stop</text>

  <!-- Icon S3a: Side-Git DAG (G_snap) -->
  <text x="965" y="537" text-anchor="middle" class="card-hdr">Side-Git DAG</text>
  <text x="965" y="556" text-anchor="middle" class="card-hdr">(G<tspan dy="3.5" class="sub">snap</tspan><tspan dy="-3.5">)</tspan></text>

  {_arrow_line(957, 595, 941, 621, sw=2.1, hl=6.8, hw=6.8)}
  {_arrow_line(965, 597, 965, 620, sw=2.1, hl=6.8, hw=6.8)}
  {_arrow_line(973, 595, 989, 621, sw=2.1, hl=6.8, hw=6.8)}

  <circle cx="965" cy="583" r="14.0" fill="#DCE5EE" stroke="#1E2733" stroke-width="2.0"/>
  <text x="965" y="587.5" text-anchor="middle" font-size="13.5" font-weight="500">W<tspan dy="3.5" class="sub">0</tspan></text>

  <circle cx="935" cy="635" r="13.5" fill="#DCE5EE" stroke="#1E2733" stroke-width="2.0"/>
  <text x="935" y="639.5" text-anchor="middle" font-size="13.5" font-weight="500">B<tspan dy="3.5" class="sub">1</tspan></text>

  <circle cx="965" cy="635" r="13.5" fill="#629B9F" stroke="#1E2733" stroke-width="2.0"/>
  <text x="965" y="639.5" text-anchor="middle" font-size="13.5" font-weight="700" fill="#FFFFFF">B<tspan dy="3.5" class="sub">2</tspan></text>

  <circle cx="995" cy="635" r="13.5" fill="#DCE5EE" stroke="#1E2733" stroke-width="2.0"/>
  <text x="995" y="639.5" text-anchor="middle" font-size="13.5" font-weight="500">B<tspan dy="3.5" class="sub">3</tspan></text>

  <!-- Fork Bracket from Side-Git DAG to Dirichlet & Verified-State -->
  <path d="M 1015 601 L 1022 601 Q 1028 601 1028 595 L 1028 547 Q 1028 541 1034 541 L 1038 541"
        fill="none" stroke="#1E2733" stroke-width="2.2" stroke-linecap="round"/>
  <polygon points="1042.5,541 1035.5,537.2 1035.5,544.8" fill="#1E2733"/>
  <path d="M 1015 601 L 1022 601 Q 1028 601 1028 607 L 1028 655 Q 1028 661 1034 661 L 1038 661"
        fill="none" stroke="#1E2733" stroke-width="2.2" stroke-linecap="round"/>
  <polygon points="1042.5,661 1035.5,657.2 1035.5,664.8" fill="#1E2733"/>

  <!-- Stage 3 Middle Top Hero Box: Dirichlet Allocation -->
  <rect x="1044" y="485" width="110" height="113" rx="10.5" fill="#FFFFFF" stroke="#141920" stroke-width="2.8"/>
  <text x="1099" y="504" text-anchor="middle" class="card-hdr">Dirichlet</text>
  <text x="1099" y="522" text-anchor="middle" class="card-hdr">Allocation</text>
  <!-- Icon S3b: 3-Facet Barycentric Simplex Triangle -->
  <polygon points="1099,531 1074,572 1099,558" fill="#38648B" stroke="#1E2733" stroke-width="1.95" stroke-linejoin="round"/>
  <polygon points="1099,531 1099,558 1124,572" fill="#E6AF55" stroke="#1E2733" stroke-width="1.95" stroke-linejoin="round"/>
  <polygon points="1074,572 1124,572 1099,558" fill="#DF6E56" stroke="#1E2733" stroke-width="1.95" stroke-linejoin="round"/>
  <text x="1099" y="590" text-anchor="middle" font-size="13.8" font-weight="500">p<tspan dy="3.2" class="sub">k</tspan><tspan dy="-3.2"> = </tspan><tspan class="greek" font-size="16.2">α</tspan><tspan dy="3.2" class="sub">k</tspan><tspan dy="-3.2"> / Σ</tspan><tspan dy="3.2" class="sub">j</tspan><tspan dy="-3.2"> </tspan><tspan class="greek" font-size="16.2">α</tspan><tspan dy="3.2" class="sub">j</tspan></text>

  <!-- Stage 3 Middle Bottom Hero Box: Verified-State Pinning -->
  <rect x="1044" y="608" width="110" height="106" rx="10.5" fill="#FFFFFF" stroke="#141920" stroke-width="2.8"/>
  <text x="1099" y="626" text-anchor="middle" class="card-hdr">Verified-State</text>
  <text x="1099" y="643" text-anchor="middle" class="card-hdr">Pinning</text>
  <!-- Icon S3c: Commit Chain + Double-Ring Teal Target + Gold Pushpin -->
  <line x1="1055" y1="662" x2="1119" y2="662" stroke="#1E2733" stroke-width="2.3" stroke-linecap="round"/>
  <circle cx="1069" cy="662" r="6.2" fill="#DCE5EE" stroke="#1E2733" stroke-width="2.0"/>
  <circle cx="1095" cy="662" r="6.2" fill="#EEF3F7" stroke="#1E2733" stroke-width="2.0"/>
  <circle cx="1121" cy="662" r="8.8" fill="#D5ECEB" stroke="#1E2733" stroke-width="2.0"/>
  <circle cx="1121" cy="662" r="4.8" fill="#4D8E93" stroke="#1E2733" stroke-width="1.6"/>
  {_pushpin_svg(1122.5, 660.0, angle_deg=44.0, kind="amber", scale=0.90)}
  <!-- Green Verified Digest Pill -->
  <rect x="1048.5" y="676" width="101" height="17.5" rx="4.8" fill="#3A8349"/>
  <text x="1099" y="688" text-anchor="middle" font-size="9.6" font-weight="500" fill="#FFFFFF">c*: SHA-256 | T<tspan dy="2.5" class="sub">lag</tspan><tspan dy="-2.5"> = 0</tspan></text>
  <text x="1099" y="707" text-anchor="middle" font-size="13.6" font-weight="500">Pinned L<tspan dy="3.2" class="sub">cert</tspan></text>

  <!-- Merge Arrows into Certified Root-Cause Patch -->
  <path d="M 1154 541 L 1162 541 Q 1168 541 1168 547 L 1168 591 Q 1168 596 1173 596 L 1177 596"
        fill="none" stroke="#1E2733" stroke-width="2.15" stroke-linecap="round"/>
  <polygon points="1181.5,596 1174.8,592.4 1174.8,599.6" fill="#1E2733"/>
  <path d="M 1154 661 L 1162 661 Q 1168 661 1168 655 L 1168 614 Q 1168 609 1173 609 L 1177 609"
        fill="none" stroke="#1E2733" stroke-width="2.15" stroke-linecap="round"/>
  <polygon points="1181.5,609 1174.8,605.4 1174.8,612.6" fill="#1E2733"/>

  <!-- Icon S3d: Certified Root-Cause Patch -->
  <text x="1244" y="542" text-anchor="middle" class="card-hdr">Certified</text>
  <text x="1244" y="560" text-anchor="middle" class="card-hdr">Root-Cause Patch</text>
  {_editor_window_frame(1184, 571, 119, 64, hdr_h=11.5, rx=5.5, sw=1.95)}
  <text x="1191" y="597.5" font-size="11.1" font-weight="500" fill="#B53D32">- return s.lower()</text>
  <text x="1191" y="613" font-size="11.1" font-weight="500" fill="#2B7A3E">+ return normalize(s)</text>
  <text x="1192" y="626.5" font-size="11.8" font-weight="700" fill="#475569">...</text>
  <!-- Forest Green Checkmark Seal -->
  <g transform="translate(1296,628)">
    <circle cx="0" cy="0" r="11.4" fill="#3A8349" stroke="#1E2733" stroke-width="1.9"/>
    <polyline points="-5.0,0.4 -1.4,4.2 5.4,-3.8" fill="none" stroke="#FFFFFF" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/>
  </g>
  <text x="1244" y="657" text-anchor="middle" class="lbl-med">90.67% Resolved |</text>
  <text x="1244" y="674" text-anchor="middle" class="lbl-med">1.33% PUR</text>

</svg>
"""
    return svg


def _scrub_pdf(raw_pdf_bytes: bytes, out_pdf: Path) -> None:
    """Normalize vector PDF page to exact 645.12 x 362.88 pt, scrub metadata, and write deterministic ID."""
    src_doc = pymupdf.open(stream=raw_pdf_bytes, filetype="pdf")
    doc = pymupdf.open()
    target_rect = pymupdf.Rect(0.0, 0.0, 645.12, 362.88)
    pg = doc.new_page(width=645.12, height=362.88)
    pg.show_pdf_page(target_rect, src_doc, 0)
    src_doc.close()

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
    mid_tmp = out_pdf.with_suffix(".mid.pdf")
    doc.save(str(mid_tmp), garbage=4, deflate=True, clean=False)
    doc.close()

    with pikepdf.open(mid_tmp) as pdf:
        if "/Metadata" in pdf.Root:
            del pdf.Root["/Metadata"]
        if "/Info" in pdf.trailer:
            del pdf.trailer["/Info"]
        pdf.save(str(out_pdf), deterministic_id=True)
    mid_tmp.unlink(missing_ok=True)


def main() -> int:
    svg_code = build_svg()
    SHARED_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    out_svg = SHARED_DIR / "eurynome_framework.svg"
    out_png = SHARED_DIR / "eurynome_framework.png"
    out_pdf = SHARED_DIR / "eurynome_framework.pdf"
    docs_png = DOCS_DIR / "eurynome_framework.png"
    out_svg.write_text(svg_code, encoding="utf-8")

    html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8"/>
<style>
  @page {{ size: 8.96in 5.04in; margin: 0; }}
  html, body {{ margin: 0; padding: 0; width: 1344px; height: 756px; overflow: hidden; background: #FFFFFF; }}
  svg {{ display: block; width: 1344px; height: 756px; }}
</style>
</head>
<body>
{svg_code}
</body>
</html>
"""

    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path="/usr/bin/google-chrome", args=["--no-sandbox"])
        page = browser.new_page(viewport={"width": 1344, "height": 756}, device_scale_factor=4)
        page.set_content(html, wait_until="networkidle")
        png_bytes = page.screenshot(type="png", full_page=False)
        # Export true vector PDF matching exact 645.12 x 362.88 pt MediaBox (8.96in x 5.04in @ 72pt/in)
        vec_pdf_bytes = page.pdf(
            width="8.96in",
            height="5.04in",
            scale=0.64,
            print_background=True,
            margin={"top": "0in", "right": "0in", "bottom": "0in", "left": "0in"},
            page_ranges="1",
        )
        browser.close()

    im = Image.open(io.BytesIO(png_bytes)).convert("RGB")
    assert im.size == (5376, 3024), f"Expected (5376, 3024), got {im.size}"
    dpi = 600
    im.save(out_png, format="PNG", optimize=True, dpi=(dpi, dpi))
    shutil.copy2(out_png, docs_png)
    _scrub_pdf(vec_pdf_bytes, out_pdf)

    with pymupdf.open(out_pdf) as check_doc:
        rect = check_doc[0].rect
        print(f"Vector PDF rect: {rect.width:.2f} x {rect.height:.2f} pt (pages={len(check_doc)})")

    print(f"Saved pure-vector 600-DPI 5.4K UHD EURYNOME framework: {out_png} ({im.size} @ {dpi} DPI)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
