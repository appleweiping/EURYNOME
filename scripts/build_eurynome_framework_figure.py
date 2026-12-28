#!/usr/bin/env python3
r"""Build publication-ready 300-DPI `eurynome_framework.{png,pdf}` for EURYNOME
from the native AI-generated diagram (`papers/shared/figures/eurynome_native_image_base.jpg`),
applying only the 5 zoomed-audit micro-repairs while preserving all clean panels untouched.
"""

from __future__ import annotations

import math
import shutil
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont


REPO = Path(__file__).resolve().parents[1]
SHARED_DIR = REPO / "papers" / "shared" / "figures"
DOCS_DIR = REPO / "docs" / "figures"
BASE_IMG = SHARED_DIR / "eurynome_native_image_base.jpg"


def _draw_aa_arrow(
    canvas: Image.Image,
    p0: tuple[float, float],
    p1: tuple[float, float],
    color: tuple[int, int, int] = (28, 36, 48),
    width_px: float = 2.1,
    head_len: float = 6.2,
    head_hw: float = 3.8,
) -> None:
    aa = 4
    pad = 10
    x0 = max(0, int(min(p0[0], p1[0])) - pad)
    y0 = max(0, int(min(p0[1], p1[1])) - pad)
    x1 = min(canvas.width, int(max(p0[0], p1[0])) + pad)
    y1 = min(canvas.height, int(max(p0[1], p1[1])) + pad)
    pw, ph = x1 - x0, y1 - y0

    mask_hi = Image.new("L", (pw * aa, ph * aa), 0)
    mdraw = ImageDraw.Draw(mask_hi)
    sx, sy = (p0[0] - x0) * aa, (p0[1] - y0) * aa
    tx, ty = (p1[0] - x0) * aa, (p1[1] - y0) * aa
    dx, dy = tx - sx, ty - sy
    dist = math.hypot(dx, dy)
    ux, uy = dx / dist, dy / dist
    nx, ny = -uy, ux
    hl, hw = head_len * aa, head_hw * aa
    end_s = max(0.0, dist - hl * 0.72)
    mdraw.line([(sx, sy), (sx + ux * end_s, sy + uy * end_s)], fill=255, width=int(width_px * aa))
    bx, by = tx - ux * hl, ty - uy * hl
    mdraw.polygon([(tx, ty), (bx + nx * hw, by + ny * hw), (bx - nx * hw, by - ny * hw)], fill=255)

    mask = mask_hi.resize((pw, ph), Image.Resampling.LANCZOS)
    sub = canvas.crop((x0, y0, x1, y1))
    sub = Image.composite(Image.new("RGB", (pw, ph), color), sub, mask)
    canvas.paste(sub, (x0, y0))


def _draw_closed_dashed_box(
    canvas: Image.Image,
    box: tuple[int, int, int, int],
    radius: float = 11.0,
    color: tuple[int, int, int] = (54, 65, 80),
    stroke_w: float = 1.85,
    dash_len: float = 7.5,
    gap_len: float = 5.0,
) -> None:
    x0, y0, x1, y1 = box
    aa = 4
    pad = 5
    pw, ph = (x1 - x0) + 2 * pad, (y1 - y0) + 2 * pad
    rx0, ry0 = pad * aa, pad * aa
    rx1, ry1 = (pw - pad) * aa, (ph - pad) * aa
    rr = radius * aa

    # Sample closed rounded-rectangle perimeter densely so dashes wrap every corner seamlessly
    pts: list[tuple[float, float]] = []
    # Top straight
    for t in np.linspace(rx0 + rr, rx1 - rr, 200, endpoint=False):
        pts.append((float(t), float(ry0)))
    # Top-right corner
    for a in np.linspace(-math.pi / 2, 0.0, 60, endpoint=False):
        pts.append((rx1 - rr + rr * math.cos(a), ry0 + rr + rr * math.sin(a)))
    # Right straight
    for t in np.linspace(ry0 + rr, ry1 - rr, 200, endpoint=False):
        pts.append((float(rx1), float(t)))
    # Bottom-right corner
    for a in np.linspace(0.0, math.pi / 2, 60, endpoint=False):
        pts.append((rx1 - rr + rr * math.cos(a), ry1 - rr + rr * math.sin(a)))
    # Bottom straight
    for t in np.linspace(rx1 - rr, rx0 + rr, 200, endpoint=False):
        pts.append((float(t), float(ry1)))
    # Bottom-left corner
    for a in np.linspace(math.pi / 2, math.pi, 60, endpoint=False):
        pts.append((rx0 + rr + rr * math.cos(a), ry1 - rr + rr * math.sin(a)))
    # Left straight
    for t in np.linspace(ry1 - rr, ry0 + rr, 200, endpoint=False):
        pts.append((float(rx0), float(t)))
    # Top-left corner
    for a in np.linspace(math.pi, 1.5 * math.pi, 60, endpoint=False):
        pts.append((rx0 + rr + rr * math.cos(a), ry0 + rr + rr * math.sin(a)))

    # Arc lengths
    n = len(pts)
    seglen = [math.hypot(pts[(i + 1) % n][0] - pts[i][0], pts[(i + 1) % n][1] - pts[i][1]) for i in range(n)]
    perim = sum(seglen)
    period_target = (dash_len + gap_len) * aa
    n_dashes = max(8, round(perim / period_target))
    period = perim / n_dashes
    d_on = period * (dash_len / (dash_len + gap_len))

    mask_hi = Image.new("L", (pw * aa, ph * aa), 0)
    mdraw = ImageDraw.Draw(mask_hi)
    s_acc = 0.0
    sw = max(1, int(round(stroke_w * aa)))
    for i in range(n):
        if (s_acc % period) < d_on:
            mdraw.line([pts[i], pts[(i + 1) % n]], fill=255, width=sw)
        s_acc += seglen[i]

    mask = mask_hi.resize((pw, ph), Image.Resampling.LANCZOS)
    sub = canvas.crop((x0 - pad, y0 - pad, x1 + pad, y1 + pad))
    sub = Image.composite(Image.new("RGB", (pw, ph), color), sub, mask)
    canvas.paste(sub, (x0 - pad, y0 - pad))


def _draw_rich_tokens(
    canvas: Image.Image,
    box: tuple[int, int, int, int],
    tokens: list[tuple[str, str, int]],
    bg_rgb: tuple[int, int, int] = (255, 255, 255),
    fg_rgb: tuple[int, int, int] = (22, 28, 38),
) -> None:
    """tokens: list of (text, style, size_px) where style in {'reg','bold','ital','sub','sup','sub_ital'}."""
    x0, y0, x1, y1 = box
    pw, ph = x1 - x0, y1 - y0
    aa = 4
    hi = Image.new("RGB", (pw * aa, ph * aa), bg_rgb)
    draw = ImageDraw.Draw(hi)
    f_map = {
        "reg": r"C:\Windows\Fonts\arial.ttf",
        "bold": r"C:\Windows\Fonts\arialbd.ttf",
        "ital": r"C:\Windows\Fonts\ariali.ttf",
        "sub": r"C:\Windows\Fonts\arial.ttf",
        "sup": r"C:\Windows\Fonts\arial.ttf",
        "sub_ital": r"C:\Windows\Fonts\ariali.ttf",
    }
    fonts = [ImageFont.truetype(f_map[st], sz * aa) for _, st, sz in tokens]
    widths = [draw.textlength(txt, font=fn) for (txt, _, _), fn in zip(tokens, fonts)]
    cx = 0.5 * (pw * aa - sum(widths))
    cy = 0.50 * ph * aa
    base_px = max(sz for _, _, sz in tokens)

    for (txt, st, _), fn, w in zip(tokens, fonts, widths):
        dy = 0.0
        if st in ("sub", "sub_ital"):
            dy = 0.24 * base_px * aa
        elif st == "sup":
            dy = -0.26 * base_px * aa
        draw.text((cx, cy + dy), txt, fill=fg_rgb, font=fn, anchor="lm")
        cx += w

    canvas.paste(hi.resize((pw, ph), Image.Resampling.LANCZOS), (x0, y0))


def main() -> int:
    if not BASE_IMG.exists():
        raise FileNotFoundError(f"Missing native base image: {BASE_IMG}")

    raw_im = Image.open(BASE_IMG).convert("RGB")
    raw = np.asarray(raw_im)
    arr = raw.copy()
    mx = arr.max(axis=2).astype(np.int32)
    mn = arr.min(axis=2).astype(np.int32)
    arr[(mn >= 249) & ((mx - mn) <= 4)] = 255

    # 5. Top Band `Issue & Repo (W_0, q)` diff card line 3: re-render full line `"allow_unicode=False):"` cleanly (`x=122..233, y=171..185`)
    diff_bg = tuple(int(v) for v in np.median(raw[171:185, 106:120], axis=(0, 1)))

    # 3. Stage 2 `Failure & Boundary Carving` dashed border + `Branch Patch (W_k)` clean separation & incoming arrow:
    inner_cards = raw[505:684, 494:667].copy()
    fork_top = raw[516:565, 708:739].copy()
    fork_bot = raw[630:656, 708:739].copy()

    #    - Clear entire `Failure & Boundary Carving` + `Branch Patch` zone (`y=470..704, x=479..739`) including old bottom dashed border!
    arr[470:704, 479:739] = 255
    arr[505:684, 489:662] = inner_cards
    ft_mask = fork_top[:, :27].min(axis=2) < 245
    arr[516:565, 712:739][ft_mask] = fork_top[:, :27][ft_mask]
    fb_mask = fork_bot[:, :27].min(axis=2) < 245
    arr[630:656, 712:739][fb_mask] = fork_bot[:, :27][fb_mask]
    # Connect vertical shaft smoothly from `y=626..630` at `x_shifted = 712 + (714 - 708) = 718`
    shaft_row = arr[631:632, 712:726].copy()
    for yy in range(626, 631):
        arr[yy : yy + 1, 712:726] = shaft_row

    canvas = Image.fromarray(arr)

    #    - Draw 100% closed, uniform-cadence rounded dashed border for `Failure & Boundary Carving` at `[482, 473, 667, 697]`
    _draw_closed_dashed_box(canvas, (482, 473, 667, 697), radius=10.0, color=(56, 66, 80), stroke_w=1.8, dash_len=7.0, gap_len=4.8)
    #    - Re-render bold header `"Failure & Boundary Carving"` centered inside `[487, 480, 662, 501]`
    _draw_rich_tokens(canvas, (487, 480, 662, 501), [("Failure & Boundary Carving", "bold", 12)])

    #    - Draw crisp `Branch Patch (W_k)` rounded pill cleanly OUTSIDE the dashed border at `[683, 566, 736, 626]`
    aa = 4
    bx0, by0, bx1, by1 = 683, 566, 736, 626
    bpw, bph = bx1 - bx0, by1 - by0
    bp_hi = Image.new("RGB", (bpw * aa, bph * aa), (255, 255, 255))
    bp_draw = ImageDraw.Draw(bp_hi)
    bp_draw.rounded_rectangle(
        [2, 2, bpw * aa - 3, bph * aa - 3],
        radius=8 * aa,
        fill=(238, 243, 249),
        outline=(138, 148, 162),
        width=int(1.5 * aa),
    )
    f_bp = ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", 11 * aa)
    f_bpi = ImageFont.truetype(r"C:\Windows\Fonts\ariali.ttf", 11 * aa)
    f_bps = ImageFont.truetype(r"C:\Windows\Fonts\ariali.ttf", 8 * aa)
    bp_draw.text((0.5 * bpw * aa, 14 * aa), "Branch", fill=(22, 28, 38), font=f_bp, anchor="mm")
    bp_draw.text((0.5 * bpw * aa, 29 * aa), "Patch", fill=(22, 28, 38), font=f_bp, anchor="mm")
    # `(W_k)` centered on 3rd line
    w_lp = bp_draw.textlength("(", font=f_bp)
    w_W = bp_draw.textlength("W", font=f_bpi)
    w_k = bp_draw.textlength("k", font=f_bps)
    w_rp = bp_draw.textlength(")", font=f_bp)
    cx_bp = 0.5 * (bpw * aa - (w_lp + w_W + w_k + w_rp))
    cy_bp = 45 * aa
    bp_draw.text((cx_bp, cy_bp), "(", fill=(22, 28, 38), font=f_bp, anchor="lm")
    bp_draw.text((cx_bp + w_lp, cy_bp), "W", fill=(22, 28, 38), font=f_bpi, anchor="lm")
    bp_draw.text((cx_bp + w_lp + w_W, cy_bp + 2.5 * aa), "k", fill=(22, 28, 38), font=f_bps, anchor="lm")
    bp_draw.text((cx_bp + w_lp + w_W + w_k, cy_bp), ")", fill=(22, 28, 38), font=f_bp, anchor="lm")
    canvas.paste(bp_hi.resize((bpw, bph), Image.Resampling.LANCZOS), (bx0, by0))

    #    - Connect `Failure & Boundary Carving` dashed box `(668, 596)` -> `Branch Patch (W_k)` `(682, 596)` with crisp horizontal arrow
    _draw_aa_arrow(canvas, (668.0, 596.0), (682.0, 596.0), color=(30, 38, 50), width_px=2.0, head_len=5.8, head_hw=3.6)

    # 2. Stage 2 `Calibrated Pass` bottom formula `(a_k, q_k)` (`x=770..828, y=557..575`)
    _draw_rich_tokens(
        canvas,
        (770, 557, 828, 575),
        [("(", "reg", 12), ("a", "ital", 12), ("k", "sub_ital", 9), (", ", "reg", 12), ("q", "ital", 12), ("k", "sub_ital", 9), (")", "reg", 12)],
    )

    # 5b. Render crisp green monospace line 3 `"allow_unicode=False):"` on exact diff card background
    d_aa = 4
    dx0, dy0, dx1, dy1 = 122, 171, 233, 185
    dpw, dph = dx1 - dx0, dy1 - dy0
    d_hi = Image.new("RGB", (dpw * d_aa, dph * d_aa), diff_bg)
    d_draw = ImageDraw.Draw(d_hi)
    f_mono = ImageFont.truetype(r"C:\Windows\Fonts\consola.ttf", int(9.5 * d_aa))
    d_draw.text((2 * d_aa, 0.52 * dph * d_aa), "allow_unicode=False):", fill=(54, 102, 76), font=f_mono, anchor="lm")
    canvas.paste(d_hi.resize((dpw, dph), Image.Resampling.LANCZOS), (dx0, dy0))

    # 1. Stage 3 `Side-Git DAG (G_snap)` root node circle `W_a` -> `W_0` using full interior circular mask (`r=11.5` around `(965, 571)`)
    dag_bg = tuple(int(v) for v in np.median(raw[560:563, 962:968], axis=(0, 1)))
    tmp_w0 = canvas.copy()
    _draw_rich_tokens(tmp_w0, (953, 559, 978, 584), [("W", "reg", 11), ("0", "sub", 8)], bg_rgb=dag_bg)
    cmask_hi = Image.new("L", (25 * 4, 25 * 4), 0)
    ImageDraw.Draw(cmask_hi).ellipse([1 * 4, 1 * 4, 24 * 4, 24 * 4], fill=255)
    cmask = cmask_hi.resize((25, 25), Image.Resampling.LANCZOS)
    canvas.paste(tmp_w0.crop((953, 559, 978, 584)), (953, 559), cmask)

    # 4a. Stage 3 `Dirichlet Allocation` denominator `\Sigma a_j` -> `\Sigma \alpha_j` (`x=1128..1159, y=549..573`, keeping right card border x>=1162 intact!)
    _draw_rich_tokens(canvas, (1128, 549, 1159, 573), [("\u03a3", "reg", 13), ("\u03b1", "ital", 12), ("j", "sub_ital", 9)])

    # 4b. Stage 3 `Verified-State Pinning` green pill `c*: SHA` (`x=1101..1151, y=651..667` strictly inside green pill 1098..1154!)
    pin_bg = tuple(int(v) for v in np.median(raw[653:665, 1138:1148], axis=(0, 1)))
    _draw_rich_tokens(canvas, (1101, 651, 1151, 667), [("c*", "reg", 12), (": SHA", "reg", 11)], bg_rgb=pin_bg)

    # Clean 2x publication upscale (2688 x 1512 @ 300 DPI)
    out_w, out_h = canvas.width * 2, canvas.height * 2
    hi_im = canvas.resize((out_w, out_h), Image.Resampling.LANCZOS)
    hi_im = hi_im.filter(ImageFilter.UnsharpMask(radius=0.9, percent=75, threshold=3))

    hi_arr = np.asarray(hi_im).copy()
    mx = hi_arr.max(axis=2).astype(np.int32)
    mn = hi_arr.min(axis=2).astype(np.int32)
    hi_arr[(mn >= 250) & ((mx - mn) <= 4)] = 255
    final_im = Image.fromarray(hi_arr)

    dpi = 300
    SHARED_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    out_png = SHARED_DIR / "eurynome_framework.png"
    out_pdf = SHARED_DIR / "eurynome_framework.pdf"
    final_im.save(out_png, format="PNG", optimize=True, dpi=(dpi, dpi))
    final_im.save(out_pdf, format="PDF", resolution=float(dpi))
    shutil.copy2(out_png, DOCS_DIR / "eurynome_framework.png")

    print(f"Saved & synced polished native EURYNOME framework: {out_png} ({final_im.size} @ {dpi} DPI)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
