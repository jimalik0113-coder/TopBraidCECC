"""
Native LaTeX TikZ / tikz-3dplot Flagship Publication Figures (Nature Physics / Quantum).

Zero dashed divider walls; airy editorial whitespace; 100% font-matched lmodern Computer
Modern vector PDFs + 300 DPI PNG previews:
  - Fig. 1 (fig01_architecture.tex -> .pdf, 7.05 x 3.85 in):
      (a) Side-by-side 3D shaded double-sided Yang-Baxter braids (sigma_1 sigma_2 sigma_1
          vs. sigma_2 sigma_1 sigma_2) with pastel time bands & local error halos, lifting
          into the curved SU(d) base manifold + vertical tangent fiber su(d)^m where W_A
          and W_B split by Delta Omega_1 != 0 while CECC closes strictly onto (U, 0).
      (b) Channel-selective Fibonacci B_j^{10} = -I kick circuit flowing into a spacious
          tikz-3dplot 3D su(2) tangent sphere with equatorial drop-shadow triangle.
      (c) 6-anyon Z_5 ribbon-twist Ext-ARC circuit with sculpted helical twist blocks,
          Z_5 unit-circle regular pentagon, and REAL computed 5x5 log10|rho| matrices
          (V_C (+) |NC>, magma_r colorbar, unified Peak 181x).
  - Fig. 3 (fig03_ising_v4_obstruction.tex -> .pdf, 7.05 x 2.85 in):
      (a) True 3D Z_2^3 unit hypercube Petrie 6-cycle with directional walk chevrons,
          shaded faces, glossy 3D vertices, and antipodal forbidden corners.
      (b) Exact 24-Clifford reachability matrix with INDIVIDUAL V_4 column headers
          (I, X, Z, Y matching exact JSON order) and full >=6.8 pt legibility.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
from pathlib import Path
import numpy as np
import matplotlib
import pymupdf

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "paper" / "figures"
TIKZ_DIR = FIG_DIR / "tikz_src"
FIG_DIR.mkdir(parents=True, exist_ok=True)
TIKZ_DIR.mkdir(parents=True, exist_ok=True)

TEX_BIN = ROOT / ".tools" / "TinyTeX" / "bin" / "windows"


def _pdflatex_exe() -> str:
    local = TEX_BIN / "pdflatex.EXE"
    if local.exists():
        return str(local)
    found = shutil.which("pdflatex")
    if not found:
        raise FileNotFoundError("pdflatex not found in .tools/TinyTeX or PATH.")
    return found


def compile_tikz_standalone(tex_code: str, stem: str) -> Path:
    """Compile standalone TikZ .tex into FIG_DIR/{stem}.pdf + 300 DPI PNG preview."""
    tex_path = TIKZ_DIR / f"{stem}.tex"
    tex_path.write_text(tex_code, encoding="utf-8")

    env = os.environ.copy()
    if TEX_BIN.exists():
        env["PATH"] = f"{TEX_BIN};{env.get('PATH', '')}"

    exe = _pdflatex_exe()
    proc = subprocess.run(
        [exe, "-interaction=nonstopmode", "-halt-on-error", f"{stem}.tex"],
        cwd=str(TIKZ_DIR),
        env=env,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        print(proc.stdout[-2500:])
        print(proc.stderr[-1500:])
        raise RuntimeError(f"pdflatex failed compiling {stem}.tex")

    src_pdf = TIKZ_DIR / f"{stem}.pdf"
    dst_pdf = FIG_DIR / f"{stem}.pdf"
    shutil.copy2(src_pdf, dst_pdf)

    doc = pymupdf.open(str(dst_pdf))
    rect = doc[0].rect
    n_imgs = len(doc[0].get_images())
    doc[0].get_pixmap(dpi=300).save(str(FIG_DIR / f"preview_{stem}.png"))
    doc.close()
    print(
        f"  Compiled TikZ {stem}.tex -> {dst_pdf.name} "
        f"({rect.width/72:.2f} x {rect.height/72:.2f} in, raster_imgs={n_imgs})"
    )
    return dst_pdf


# =============================================================================
# Helper: Smooth 3D Double-Sided Shaded Ribbon Geometry Generator
# =============================================================================
def _sample_strand_points(segments: list[tuple[float, float, float, float]], n_per_seg: int = 24) -> np.ndarray:
    pts = []
    for idx, (x0, y0, x1, y1) in enumerate(segments):
        ts = np.linspace(0.0, 1.0, n_per_seg, endpoint=(idx == len(segments) - 1))
        for t in ts:
            s = 0.5 * (1.0 - math.cos(math.pi * t))
            x = x0 + (x1 - x0) * s
            y = y0 + (y1 - y0) * t
            pts.append((x, y))
    return np.array(pts)


def _ribbon_polygon(pts: np.ndarray, half_w: float, foreshorten: bool = True) -> tuple[str, str, str]:
    n = len(pts)
    left_pts, right_pts = [], []
    for i in range(n):
        if i == 0:
            tan = pts[1] - pts[0]
        elif i == n - 1:
            tan = pts[-1] - pts[-2]
        else:
            tan = pts[i + 1] - pts[i - 1]
        norm_len = math.hypot(tan[0], tan[1]) + 1e-12
        tx, ty = tan[0] / norm_len, tan[1] / norm_len
        nx, ny = -ty, tx
        w_eff = half_w * (0.78 + 0.22 * (ty * ty)) if foreshorten else half_w
        left_pts.append((pts[i, 0] + w_eff * nx, pts[i, 1] + w_eff * ny))
        right_pts.append((pts[i, 0] - w_eff * nx, pts[i, 1] - w_eff * ny))

    def fmt(seq):
        return " -- ".join(f"({x:.3f},{y:.3f})" for x, y in seq)

    poly = fmt(left_pts) + " -- " + fmt(reversed(right_pts)) + " -- cycle"
    return poly, fmt(left_pts), fmt(right_pts)


def _emit_3d_ribbon(pts: np.ndarray, col_dark: str, col_mid: str, col_hi: str, half_w: float = 0.068) -> str:
    poly_main, edge_l, edge_r = _ribbon_polygon(pts, half_w)
    poly_hi, _, _ = _ribbon_polygon(pts, half_w * 0.42)
    return "\n".join(
        [
            f"  \\shade[left color={col_dark}, right color={col_mid}] {poly_main};",
            f"  \\fill[{col_hi}, opacity=0.45] {poly_hi};",
            f"  \\draw[{col_dark}, line width=0.38pt, line join=round] {edge_l};",
            f"  \\draw[{col_dark}, line width=0.38pt, line join=round] {edge_r};",
        ]
    )


def _emit_ribbon_over_bridge(
    pts: np.ndarray, cx: float, cy: float, rad: float,
    col_dark: str, col_mid: str, col_hi: str, half_w: float = 0.068,
) -> str:
    poly_halo, _, _ = _ribbon_polygon(pts, half_w + 0.056)
    ribbon_code = _emit_3d_ribbon(pts, col_dark, col_mid, col_hi, half_w)
    return "\n".join(
        [
            "  \\begin{scope}",
            f"    \\clip ({cx:.3f},{cy:.3f}) circle ({rad:.3f});",
            f"    \\fill[white] {poly_halo};",
            ribbon_code,
            "  \\end{scope}",
        ]
    )


def _cmap_rgb_tikz(val: float, vmin: float = -18.0, vmax: float = 0.0, cmap_name: str = "magma_r") -> str:
    t = max(0.0, min(1.0, (val - vmin) / (vmax - vmin)))
    t_vis = 0.02 + 0.86 * (t ** 1.35)
    r, g, b, _ = matplotlib.colormaps[cmap_name](t_vis)
    return f"{{rgb,255:red,{int(round(r*255))};green,{int(round(g*255))};blue,{int(round(b*255))}}}"


# =============================================================================
# Figure 1: Nature Physics / Quantum Flagship Architecture (7.05 in x 3.80 in)
# =============================================================================
def build_fig01_tikz() -> Path:
    dense = json.loads((DATA_DIR / "dense_viz_cache.json").read_text(encoding="utf-8"))
    peak_gain = float(np.max(dense["phase_diagram_32x32"]["gain_hybrid"]))

    perm = [1, 2, 3, 4, 0]
    rho_p2 = np.array(dense["rho_abs_6a"]["pauli_rc"])[np.ix_(perm, perm)]
    rho_ex = np.array(dense["rho_abs_6a"]["ext_arc"])[np.ix_(perm, perm)]
    log_p2 = np.log10(np.maximum(rho_p2, 1e-18))
    log_ex = np.log10(np.maximum(rho_ex, 1e-18))

    # --- Panel (a) Top: Side-by-side Yang-Baxter braids W_A = s1 s2 s1 vs W_B = s2 s1 s2! ---
    y0, y1, y2, y3 = 5.20, 6.18, 7.16, 8.14

    # Left braid W_A = sigma_1 sigma_2 sigma_1 at x = (0.58, 1.24, 1.90)
    xa1, xa2, xa3 = 0.58, 1.24, 1.90
    a_s1 = _sample_strand_points([(xa1, y0, xa2, y1), (xa2, y1, xa3, y2), (xa3, y2, xa3, y3)])
    a_s2 = _sample_strand_points([(xa2, y0, xa1, y1), (xa1, y1, xa1, y2), (xa1, y2, xa2, y3)])
    a_s3 = _sample_strand_points([(xa3, y0, xa3, y1), (xa3, y1, xa2, y2), (xa2, y2, xa1, y3)])

    # Right braid W_B = sigma_2 sigma_1 sigma_2 at x = (3.44, 4.10, 4.76)
    xb1, xb2, xb3 = 3.44, 4.10, 4.76
    b_s1 = _sample_strand_points([(xb1, y0, xb1, y1), (xb1, y1, xb2, y2), (xb2, y2, xb3, y3)])
    b_s2 = _sample_strand_points([(xb2, y0, xb3, y1), (xb3, y1, xb3, y2), (xb3, y2, xb2, y3)])
    b_s3 = _sample_strand_points([(xb3, y0, xb2, y1), (xb2, y1, xb1, y2), (xb1, y2, xb1, y3)])

    ribbons_a = "\n".join(
        [
            # Left braid W_A = s1 s2 s1
            _emit_3d_ribbon(a_s3, "slateDark", "slateMid", "slateHi"),
            _emit_3d_ribbon(a_s2, "emeraldDark", "emeraldMid", "emeraldHi"),
            _emit_3d_ribbon(a_s1, "cobaltDark", "cobaltMid", "cobaltHi"),
            _emit_ribbon_over_bridge(a_s1, 0.5*(xa1+xa2), 0.5*(y0+y1), 0.28, "cobaltDark", "cobaltMid", "cobaltHi"),
            _emit_ribbon_over_bridge(a_s1, 0.5*(xa2+xa3), 0.5*(y1+y2), 0.28, "cobaltDark", "cobaltMid", "cobaltHi"),
            _emit_ribbon_over_bridge(a_s2, 0.5*(xa1+xa2), 0.5*(y2+y3), 0.28, "emeraldDark", "emeraldMid", "emeraldHi"),
            # Right braid W_B = s2 s1 s2
            _emit_3d_ribbon(b_s3, "slateDark", "slateMid", "slateHi"),
            _emit_3d_ribbon(b_s1, "cobaltDark", "cobaltMid", "cobaltHi"),
            _emit_3d_ribbon(b_s2, "emeraldDark", "emeraldMid", "emeraldHi"),
            _emit_ribbon_over_bridge(b_s2, 0.5*(xb2+xb3), 0.5*(y0+y1), 0.28, "emeraldDark", "emeraldMid", "emeraldHi"),
            _emit_ribbon_over_bridge(b_s1, 0.5*(xb1+xb2), 0.5*(y1+y2), 0.28, "cobaltDark", "cobaltMid", "cobaltHi"),
            _emit_ribbon_over_bridge(b_s1, 0.5*(xb2+xb3), 0.5*(y2+y3), 0.28, "cobaltDark", "cobaltMid", "cobaltHi"),
        ]
    )

    def build_matrix_tikz(log_mat: np.ndarray, cell: float = 0.37) -> str:
        out = []
        for r in range(5):
            for c in range(5):
                col_spec = _cmap_rgb_tikz(float(log_mat[r, c]), -18.0, 0.0, "magma_r")
                xx = c * cell
                yy = (4 - r) * cell
                out.append(f"  \\fill[fill={col_spec}] ({xx:.3f},{yy:.3f}) rectangle ++({cell:.3f},{cell:.3f});")
        tot = 5 * cell
        for k in range(1, 5):
            pos = k * cell
            lw = "1.0pt" if k == 4 else "0.35pt"
            out.append(f"  \\draw[white, line width={lw}] ({pos:.3f},0) -- ({pos:.3f},{tot:.3f});")
            pos_y = (5 - k) * cell
            out.append(f"  \\draw[white, line width={lw}] (0,{pos_y:.3f}) -- ({tot:.3f},{pos_y:.3f});")
        out.append(f"  \\draw[charcoal!85, line width=0.55pt] ({4*cell:.3f},0) -- ({4*cell:.3f},{tot:.3f});")
        out.append(f"  \\draw[charcoal!85, line width=0.55pt] (0,{cell:.3f}) -- ({tot:.3f},{cell:.3f});")
        out.append(f"  \\draw[charcoal, line width=0.72pt] (0,0) rectangle ({tot:.3f},{tot:.3f});")
        return "\n".join(out)

    mat_p2_tikz = build_matrix_tikz(log_p2, cell=0.37)
    mat_ex_tikz = build_matrix_tikz(log_ex, cell=0.37)

    cbar_slices = []
    n_cb, cb_w, cb_h = 56, 3.80, 0.18
    dx_cb = cb_w / n_cb
    for i in range(n_cb):
        v = -18.0 + 18.0 * (i + 0.5) / n_cb
        col_spec = _cmap_rgb_tikz(v, -18.0, 0.0, "magma_r")
        cbar_slices.append(
            f"  \\fill[fill={col_spec}] ({i*dx_cb:.4f},0) rectangle ++({dx_cb + 0.004:.4f},{cb_h:.3f});"
        )
    cbar_tikz = "\n".join(cbar_slices)

    tex = rf"""\documentclass[tikz,border=3pt]{{standalone}}
\usepackage{{amsmath,amssymb,bm,lmodern}}
\usepackage{{tikz}}
\usepackage{{tikz-3dplot}}
\usetikzlibrary{{arrows.meta,calc,positioning,decorations.pathreplacing,shadings}}

% Unified Nature Physics / PRX Quantum / Quantum Scientific Palette
\definecolor{{cobalt}}{{HTML}}{{1B4F8C}}
\definecolor{{cobaltDark}}{{HTML}}{{123866}}
\definecolor{{cobaltMid}}{{HTML}}{{326DB0}}
\definecolor{{cobaltHi}}{{HTML}}{{9CC1E8}}
\definecolor{{cobaltSoft}}{{HTML}}{{EDF3FA}}

\definecolor{{crimson}}{{HTML}}{{B8292F}}
\definecolor{{crimsonSoft}}{{HTML}}{{FBECEC}}

\definecolor{{emerald}}{{HTML}}{{197A64}}
\definecolor{{emeraldDark}}{{HTML}}{{105747}}
\definecolor{{emeraldMid}}{{HTML}}{{2B9A81}}
\definecolor{{emeraldHi}}{{HTML}}{{8ED6C5}}
\definecolor{{emeraldSoft}}{{HTML}}{{E9F6F2}}

\definecolor{{ochre}}{{HTML}}{{C97A16}}
\definecolor{{ochreSoft}}{{HTML}}{{FDF5E8}}
\definecolor{{plum}}{{HTML}}{{6A3D9A}}
\definecolor{{charcoal}}{{HTML}}{{1E293B}}
\definecolor{{slateDark}}{{HTML}}{{334155}}
\definecolor{{slateMid}}{{HTML}}{{64748B}}
\definecolor{{slateHi}}{{HTML}}{{CBD5E1}}
\definecolor{{lgray}}{{HTML}}{{CBD5E1}}
\definecolor{{sliceTop}}{{HTML}}{{EEF2F7}}
\definecolor{{sliceBot}}{{HTML}}{{F8FAFC}}

\tikzset{{
  >=Stealth,
  arr/.style={{->, line width=0.72pt, color=charcoal}},
  lbl/.style={{font=\footnotesize, color=charcoal}},
  slbl/.style={{font=\scriptsize, color=charcoal}},
}}

\begin{{document}}
\tdplotsetmaincoords{{68}}{{116}}
\begin{{tikzpicture}}[x=1cm, y=1cm]

% Three-panel layout across 17.90 cm (7.05 in) full Quantum double-column width

% =========================================================================
% PANEL (a): Side-by-Side Yang-Baxter Braids Lifting into G = SU(d) |x su(d)^m
% x in [0, 5.45]
% =========================================================================
\node[anchor=west, font=\small\bfseries] at (-0.05, 9.25) {{(a)}};
\node[anchor=west, font=\footnotesize, color=charcoal] at (0.58, 9.25) {{Yang--Baxter lift to $G$}};

% Subtle pastel time-step operation bands behind both braids (inspired by Xu Nat. Phys. 2024)
\fill[cobaltSoft, opacity=0.45] (0.28, {y0:.2f}) rectangle (2.20, {y1:.2f});
\fill[emeraldSoft, opacity=0.45] (0.28, {y1:.2f}) rectangle (2.20, {y2:.2f});
\fill[cobaltSoft, opacity=0.45] (0.28, {y2:.2f}) rectangle (2.20, {y3:.2f});
\fill[emeraldSoft, opacity=0.45] (3.14, {y0:.2f}) rectangle (5.06, {y1:.2f});
\fill[cobaltSoft, opacity=0.45] (3.14, {y1:.2f}) rectangle (5.06, {y2:.2f});
\fill[emeraldSoft, opacity=0.45] (3.14, {y2:.2f}) rectangle (5.06, {y3:.2f});

% Perspective time-slice planes for W_A (left) and W_B (right)
\foreach \xoff in {{0.0, 2.86}} {{
  \shade[top color=sliceTop, bottom color=sliceBot, draw=lgray, line width=0.52pt]
    (\xoff+0.36, {y0+0.20:.2f}) -- (\xoff+2.36, {y0+0.20:.2f}) -- (\xoff+2.06, {y0-0.22:.2f}) -- (\xoff+0.06, {y0-0.22:.2f}) -- cycle;
  \shade[top color=sliceTop, bottom color=sliceBot, draw=lgray, line width=0.52pt]
    (\xoff+0.36, {y3+0.20:.2f}) -- (\xoff+2.36, {y3+0.20:.2f}) -- (\xoff+2.06, {y3-0.22:.2f}) -- (\xoff+0.06, {y3-0.22:.2f}) -- cycle;
}}

% Soft radial coherent-error perturbation glows at each crossing
\shade[inner color=crimson!32, outer color=crimson!0] ({0.5*(xa1+xa2):.3f}, {0.5*(y0+y1):.3f}) circle (0.28);
\shade[inner color=crimson!32, outer color=crimson!0] ({0.5*(xa2+xa3):.3f}, {0.5*(y1+y2):.3f}) circle (0.28);
\shade[inner color=crimson!32, outer color=crimson!0] ({0.5*(xa1+xa2):.3f}, {0.5*(y2+y3):.3f}) circle (0.28);
\shade[inner color=crimson!32, outer color=crimson!0] ({0.5*(xb2+xb3):.3f}, {0.5*(y0+y1):.3f}) circle (0.28);
\shade[inner color=crimson!32, outer color=crimson!0] ({0.5*(xb1+xb2):.3f}, {0.5*(y1+y2):.3f}) circle (0.28);
\shade[inner color=crimson!32, outer color=crimson!0] ({0.5*(xb2+xb3):.3f}, {0.5*(y2+y3):.3f}) circle (0.28);

% Sculpted 3D shaded ribbons for BOTH W_A and W_B
{ribbons_a}

% Glossy 3D spherical anyon beads on all 4 planes
\foreach \xx/\col in {{{xa1:.2f}/cobalt, {xa2:.2f}/emerald, {xa3:.2f}/slateMid, {xb1:.2f}/cobalt, {xb2:.2f}/emerald, {xb3:.2f}/slateMid}} {{
  \shade[ball color=\col] (\xx, {y0:.2f}) circle (0.105);
}}
\foreach \xx/\col in {{{xa1:.2f}/slateMid, {xa2:.2f}/emerald, {xa3:.2f}/cobalt, {xb1:.2f}/slateMid, {xb2:.2f}/emerald, {xb3:.2f}/cobalt}} {{
  \shade[ball color=\col] (\xx, {y3:.2f}) circle (0.105);
}}

% Braid titles & central symmetry-breaking bridge
\node[slbl, color=charcoal] at (1.24, 8.62) {{$W_A = \sigma_1\sigma_2\sigma_1$}};
\node[slbl, color=charcoal] at (4.10, 8.62) {{$W_B = \sigma_2\sigma_1\sigma_2$}};
\node[font=\fontsize{{7.4}}{{8.6}}\selectfont, color=cobalt, align=center] at (2.67, 7.14) {{$=$\\[-1pt]$\mathrm{{SU}}(d)$}};
\node[font=\fontsize{{7.4}}{{8.6}}\selectfont, color=crimson, align=center] at (2.67, 6.08) {{$\neq$\\[-1pt]$\Omega_1$}};
\node[font=\fontsize{{7.2}}{{8.2}}\selectfont, color=crimson] at (2.67, 5.18) {{$\mathrm{{e}}^{{-\mathrm{{i}}\epsilon H_j}}$}};
\draw[arr] (5.26, 5.32) -- (5.26, 8.02) node[midway, right=1pt, slbl] {{$t$}};

% --- Bottom of (a): Shaded 3D Curved SU(d) Manifold + Tangent Fiber Splitting ---
\shade[left color=cobalt!16, right color=cobalt!5, draw=cobalt!65, line width=0.65pt]
  (0.14, 0.72) .. controls (1.58, 1.06) and (3.25, 0.44) .. (4.92, 0.86)
  -- (5.30, 1.66) .. controls (3.63, 1.24) and (1.96, 1.86) .. (0.52, 1.52) -- cycle;
\draw[cobalt!28, line width=0.4pt]
  (0.33, 1.12) .. controls (1.77, 1.46) and (3.44, 0.84) .. (5.11, 1.26);
\draw[cobalt!28, line width=0.4pt] (2.25, 0.80) -- (2.63, 1.60);
\draw[cobalt!28, line width=0.4pt] (3.60, 0.72) -- (3.98, 1.52);
\node[slbl, color=cobalt] at (4.72, 1.14) {{$\mathrm{{SU}}(d)$}};

% Vertical tangent fibers at (I,0) and (U,0)
\draw[slateMid, densely dotted, line width=0.65pt] (1.06, 1.20) -- (1.06, 3.85);
\draw[slateMid, densely dotted, line width=0.72pt] (3.54, 1.14) -- (3.54, 4.18);
\node[slbl, color=slateDark, anchor=west] at (3.62, 4.04) {{$\mathfrak{{su}}(d)^{{\oplus m}}$}};

% Subtle projected ground shadow of CECC curve on SU(d)
\draw[cobalt!30, line width=1.15pt]
  (1.06, 1.20) .. controls (1.82, 1.32) and (2.80, 1.08) .. (3.54, 1.14);
\draw[cobalt!45, densely dotted, line width=0.55pt] (2.24, 2.24) -- (2.24, 1.24);

% TWO distinct lifted Yang-Baxter paths W_A (crimson) and W_B (ochre) splitting in Omega_1!
\draw[crimson, dashed, line width=1.22pt, ->]
  (1.06, 1.20) .. controls (1.94, 2.25) and (2.74, 3.22) .. (3.49, 3.55);
\shade[ball color=crimson] (3.54, 3.56) circle (0.072);
\node[font=\fontsize{{7.3}}{{8.3}}\selectfont, color=crimson, anchor=west] at (3.64, 3.58) {{$\Omega_1(W_A)$}};

\draw[ochre, densely dashed, line width=1.15pt, ->]
  (1.06, 1.20) .. controls (1.96, 1.92) and (2.78, 2.48) .. (3.49, 2.66);
\shade[ball color=ochre] (3.54, 2.67) circle (0.072);
\node[font=\fontsize{{7.3}}{{8.3}}\selectfont, color=ochre, anchor=west] at (3.64, 2.65) {{$\Omega_1(W_B)$}};

% Emerald splitting bracket cleanly placed on RIGHT of vertical fiber between W_A and W_B!
\draw[<->, emerald, line width=0.92pt] (3.68, 2.74) -- (3.68, 3.48);
\node[font=\fontsize{{7.3}}{{8.3}}\selectfont, color=emerald, right=2pt] at (3.68, 3.11) {{$\Delta\Omega_1$}};

% Cobalt solid CECC closed-fiber arch returning strictly onto (U,0)
\draw[cobalt, line width=1.48pt, ->]
  (1.06, 1.20) .. controls (1.48, 2.86) and (2.98, 2.38) .. (3.52, 1.20);
\shade[ball color=charcoal] (1.06, 1.20) circle (0.072);
\shade[ball color=cobalt] (3.54, 1.14) circle (0.082);

\node[slbl, below] at (1.06, 1.02) {{$(I,\mathbf{{0}})$}};
\node[slbl, color=cobalt, below] at (3.62, 0.98) {{$(U,\mathbf{{0}})$}};
\node[slbl, color=cobalt, anchor=south] at (1.96, 2.36) {{\bfseries CECC}};
\node[font=\fontsize{{7.3}}{{8.3}}\selectfont, color=emerald] at (2.44, 1.76) {{$O(\epsilon^2)$}};

% =========================================================================
% PANEL (b): Deterministic Upper Layer — Kick Circuit & Spacious 3D su(2) Sphere
% x in [6.05, 11.65]
% =========================================================================
\node[anchor=west, font=\small\bfseries] at (6.02, 9.25) {{(b)}};
\node[anchor=west, font=\footnotesize, color=charcoal] at (6.66, 9.25) {{Channel-selective CECC}};

% --- Top of (b): Clean Fibonacci Kick Circuit ---
\foreach \yw/\lbl in {{8.14/$\tau_1$, 7.62/$\tau_2$, 7.10/$\tau_3$}} {{
  \draw[charcoal, line width=0.62pt] (6.46, \yw) -- (11.54, \yw);
  \node[slbl, left] at (6.42, \yw) {{\lbl}};
}}
\filldraw[fill=sliceBot, draw=charcoal, line width=0.72pt] (6.64, 6.84) rectangle (7.42, 8.40);
\node[lbl] at (7.03, 7.62) {{$W_0$}};

\filldraw[fill=cobaltSoft, draw=cobalt, line width=0.82pt] (7.70, 6.84) rectangle (9.42, 8.40);
\node[slbl, color=cobalt] at (8.56, 7.86) {{$C_1^\dagger B_1^{{10}} C_1$}};
\node[font=\fontsize{{7.4}}{{8.6}}\selectfont, color=cobalt] at (8.56, 7.28) {{$\Omega_1^{{(1)}} \!\mapsto\! 0$}};

\filldraw[fill=emeraldSoft, draw=emerald, line width=0.82pt] (9.70, 6.84) rectangle (11.42, 8.40);
\node[slbl, color=emerald] at (10.56, 7.86) {{$C_2^\dagger B_2^{{10}} C_2$}};
\node[font=\fontsize{{7.4}}{{8.6}}\selectfont, color=emerald] at (10.56, 7.28) {{$\Omega_1^{{(2)}} \!\mapsto\! 0$}};

\node[slbl, color=charcoal] at (8.98, 6.38) {{$\rho_{{\mathrm{{phys}}}}(B_j)^{{10}}\!=\!+I$\;\;($B_{{j,\mathrm{{SU}}(2)}}^{{10}}\!=\!-I$)}};

% --- Bottom of (b): Spacious 3D su(2) Coordinate Sphere & Vector Closure ---
\begin{{scope}}[shift={{(8.88, 3.05)}}]
  \shade[ball color=cobaltSoft, opacity=0.38] (0,0) circle (2.02);
  \draw[lgray, line width=0.58pt] (0,0) circle (2.02);

  \begin{{scope}}[tdplot_main_coords, scale=1.96]
    \tdplotdrawarc[lgray, densely dashed, line width=0.55pt]{{(0,0,0)}}{{1.02}}{{26}}{{206}}{{}}{{}}
    \tdplotdrawarc[slateMid!70, line width=0.62pt]{{(0,0,0)}}{{1.02}}{{206}}{{386}}{{}}{{}}

    \draw[->, slateMid!85, line width=0.65pt] (0,0,0) -- (1.28,0,0) node[below left, slbl, color=slateMid, yshift=1pt] {{$v_x$}};
    \draw[->, slateMid!85, line width=0.65pt] (0,0,0) -- (0,1.25,0) node[right, slbl, color=slateMid] {{$v_y$}};
    \draw[->, slateMid!85, line width=0.65pt] (0,0,0) -- (0,0,1.26) node[above, slbl, color=slateMid] {{$v_z$}};

    \coordinate (O)   at (0, 0, 0);
    \coordinate (P1)  at (-0.18, 0.72, 0.78);
    \coordinate (P2)  at (0.62, -0.22, 0.88);
    \coordinate (P1g) at (-0.18, 0.72, 0);
    \coordinate (P2g) at (0.62, -0.22, 0);

    \fill[charcoal, opacity=0.07] (O) -- (P1g) -- (P2g) -- cycle;
    \draw[slateMid!65, densely dotted, line width=0.55pt] (P1) -- (P1g) -- (O);
    \draw[slateMid!65, densely dotted, line width=0.55pt] (P2) -- (P2g) -- (O);
    \draw[slateMid!55, densely dotted, line width=0.50pt] (P1g) -- (P2g);

    \fill[cobalt, opacity=0.14] (O) -- (P1) -- (P2) -- cycle;
    \draw[->, crimson, line width=1.55pt] (O) -- (P1);
    \draw[->, cobalt, line width=1.55pt] (P1) -- (P2);
    \draw[->, emerald, line width=1.55pt] (P2) -- (O);
  \end{{scope}}

  \node[slbl, color=crimson, right=4pt] at ($(O)!0.48!(P1)$) {{$\mathbf{{v}}(W_0)$}};
  \node[slbl, color=cobalt, above=3pt, xshift=16pt, fill=white, fill opacity=0.72, text opacity=1, inner sep=0.8pt] at ($(P1)!0.42!(P2)$) {{$\mathrm{{Ad}}_{{C_1^\dagger}}\mathbf{{k}}_1$}};
  \node[slbl, color=emerald, left=4pt, fill=white, fill opacity=0.76, text opacity=1, inner sep=0.8pt] at ($(P2)!0.52!(O)$) {{$\mathrm{{Ad}}_{{C_2^\dagger}}\mathbf{{k}}_2$}};
  \shade[ball color=charcoal] (O) circle (0.072);
  \node[slbl, anchor=north west, fill=white, fill opacity=0.72, text opacity=1, inner sep=0.6pt] at ($(O) + (0.08, -0.18)$) {{$\mathbf{{0}}\;(\Omega_1=0)$}};
  \node[slbl, color=cobalt] at (0.0, -2.52) {{Two-stage / KBS: slope $2.00$\;(Ising $B_4$: $V_4 / \mathbb{{Z}}_2$)}};
\end{{scope}}
% Clean closed-loop two-layer synergy bridge in open white air above circuits
\draw[->, cobalt, line width=0.90pt, densely dashed] (11.02, 8.46) .. controls (11.45, 8.76) and (12.05, 8.76) .. (12.56, 8.46);
\node[font=\fontsize{{6.9}}{{7.8}}\selectfont, color=cobalt, align=center] at (11.50, 8.88) {{CECC easy $O(\epsilon^2)$}};

% =========================================================================
% PANEL (c): Lower Layer — Ribbon-Twist Ext-ARC & Real 5x5 log10|rho|
% x in [12.15, 17.90]
% =========================================================================
\node[anchor=west, font=\small\bfseries] at (12.10, 9.25) {{(c)}};
\node[anchor=west, font=\footnotesize, color=charcoal] at (12.74, 9.25) {{Writhe / Ribbon Ext-ARC}};

% --- Top of (c): 6-Anyon Circuit with Sculpted Helical Ribbon-Twist Gate Blocks ---
\foreach \yw in {{8.18, 7.90, 7.62, 7.10, 6.82, 6.54}} {{
  \draw[charcoal, line width=0.55pt] (12.46, \yw) -- (15.96, \yw);
}}
\draw[decorate, decoration={{brace, amplitude=2.3pt, mirror}}, charcoal, line width=0.55pt]
  (12.40, 8.22) -- (12.40, 7.58) node[midway, left=2pt, slbl] {{$q_1$}};
\draw[decorate, decoration={{brace, amplitude=2.3pt, mirror}}, charcoal, line width=0.55pt]
  (12.40, 7.14) -- (12.40, 6.50) node[midway, left=2pt, slbl] {{$q_2$}};

% Left Ribbon-Twist Block T_{{q_1}}^k
\filldraw[fill=emeraldSoft, draw=emerald, line width=0.80pt] (12.64, 7.46) rectangle (13.20, 8.32);
\draw[emerald!75, line width=0.82pt] (12.71, 8.16) .. controls (12.84, 8.16) and (13.00, 7.62) .. (13.13, 7.62);
\draw[white, line width=1.9pt] (12.71, 7.62) .. controls (12.84, 7.62) and (13.00, 8.16) .. (13.13, 8.16);
\draw[emerald, line width=0.92pt] (12.71, 7.62) .. controls (12.84, 7.62) and (13.00, 8.16) .. (13.13, 8.16);
\draw[emeraldDark, line width=0.72pt] (12.71, 7.89) .. controls (12.84, 8.07) and (13.00, 7.71) .. (13.13, 7.89);
\node[slbl, color=emerald, above=1.5pt] at (12.92, 8.32) {{$T_{{q_1}}^k$}};

\filldraw[fill=cobaltSoft, draw=cobalt, line width=0.78pt] (12.64, 6.40) rectangle (13.20, 7.24);
\node[slbl, color=cobalt] at (12.92, 6.82) {{$P$}};

% Center Noisy Entangling Block U~
\filldraw[fill=crimsonSoft, draw=crimson, line width=0.82pt] (13.40, 6.40) rectangle (15.02, 8.32);
\node[lbl, color=crimson] at (14.21, 7.64) {{$\tilde{{U}}$}};
\node[font=\fontsize{{7.1}}{{8.2}}\selectfont, color=crimson] at (14.21, 6.98) {{$\Pi_L\rho\Pi_C\!\neq\!0$}};

% Right Inverse Ribbon-Twist Block T_{{q_1}}^{{-k}} & P^\dagger
\filldraw[fill=emeraldSoft, draw=emerald, line width=0.80pt] (15.22, 7.46) rectangle (15.78, 8.32);
\draw[emerald!75, line width=0.82pt] (15.29, 7.62) .. controls (15.42, 7.62) and (15.58, 8.16) .. (15.71, 8.16);
\draw[white, line width=1.9pt] (15.29, 8.16) .. controls (15.42, 8.16) and (15.58, 7.62) .. (15.71, 7.62);
\draw[emerald, line width=0.92pt] (15.29, 8.16) .. controls (15.42, 8.16) and (15.58, 7.62) .. (15.71, 7.62);
\draw[emeraldDark, line width=0.72pt] (15.29, 7.89) .. controls (15.42, 7.71) and (15.58, 8.07) .. (15.71, 7.89);
\node[slbl, color=emerald, above=1.5pt] at (15.50, 8.32) {{$T_{{q_1}}^{{-k}}$}};

\filldraw[fill=cobaltSoft, draw=cobalt, line width=0.78pt] (15.22, 6.40) rectangle (15.78, 7.24);
\node[slbl, color=cobalt] at (15.50, 6.82) {{$P^\dagger$}};

% Z_5 Root-of-Unity Complex Plane Unit Circle + Regular Pentagon Star
\begin{{scope}}[shift={{(17.20, 7.46)}}]
  \fill[emeraldSoft, opacity=0.55] (0,0) circle (0.56);
  \draw[lgray, densely dashed, line width=0.55pt] (0,0) circle (0.56);
  \draw[emerald!40, line width=0.45pt]
    (90:0.52) -- (162:0.52) -- (234:0.52) -- (306:0.52) -- (18:0.52) -- cycle;
  \foreach \k in {{0,1,2,3,4}} {{
    \pgfmathsetmacro{{\ang}}{{90 + \k*72}}
    \draw[->, emerald, line width=0.92pt] (0,0) -- (\ang:0.52);
  }}
  \fill[charcoal] (0,0) circle (0.042);
  \node[slbl, color=emerald, above] at (0, 0.60) {{$\mathbb{{Z}}_5$}};
  \node[font=\fontsize{{7.0}}{{8.0}}\selectfont, color=charcoal, below] at (-0.06, -0.64) {{$\sum_{{k=0}}^{{4}}\mathrm{{e}}^{{\mathrm{{i}}4\pi k/5}}\!=\!0$}};
\end{{scope}}

\node[font=\fontsize{{7.2}}{{8.2}}\selectfont, color=charcoal, anchor=west] at (12.18, 5.90) {{$\mathcal{{P}}_2 \!\times\! \mathbb{{Z}}_5$: mod-20 ($\Delta L\!\le\!2$), $\phi_{{\mathrm{{rel}}}}\!=\!s\,\mathrm{{e}}^{{-7\mathrm{{i}}\pi W/10}}$}};

% --- Bottom of (c): REAL Computed 5x5 log10|rho| Heatmaps + Horizontal Colorbar ---
\node[slbl, color=charcoal] at (15.05, 5.15) {{5D density matrix $\log_{{10}}|\rho|$ on $V_C \oplus \mathrm{{span}}\{{|\mathrm{{NC}}\rangle\}}$}};

% Left 5x5 Matrix: Pauli P2-RC (1.85 x 1.85 cm)
\begin{{scope}}[shift={{(12.26, 2.75)}}]
{mat_p2_tikz}
  \node[font=\fontsize{{7.2}}{{8.4}}\selectfont, color=charcoal, left=1.5pt] at (0, 1.11) {{$V_C$}};
  \node[font=\fontsize{{7.2}}{{8.4}}\selectfont, color=charcoal, left=1.5pt] at (0, 0.185) {{$|\mathrm{{NC}}\rangle$}};
  \node[slbl, color=crimson, below=3pt] at (0.925, 0.0) {{$\mathcal{{P}}_2$-RC}};
  \node[font=\fontsize{{7.2}}{{8.4}}\selectfont, color=crimson, below=14pt] at (0.925, 0.0) {{$4.8\!\times\!10^{{-3}}$}};
\end{{scope}}

\draw[->, emerald, line width=1.30pt] (14.28, 3.68) -- (15.16, 3.68)
  node[midway, above=2pt, slbl, color=emerald] {{$\times\,\mathbb{{Z}}_5$}};

% Right 5x5 Matrix: Ribbon-Twist Ext-ARC (1.85 x 1.85 cm)
\begin{{scope}}[shift={{(15.32, 2.75)}}]
{mat_ex_tikz}
  \node[font=\fontsize{{7.2}}{{8.4}}\selectfont, color=charcoal, right=1.5pt] at (1.85, 1.11) {{$V_C$}};
  \node[font=\fontsize{{7.2}}{{8.4}}\selectfont, color=charcoal, right=1.5pt] at (1.85, 0.185) {{$|\mathrm{{NC}}\rangle$}};
  \node[slbl, color=emerald, below=3pt] at (0.925, 0.0) {{Ext-ARC (Pauli+L)}};
  \node[font=\fontsize{{7.2}}{{8.4}}\selectfont, color=emerald, below=14pt] at (0.925, 0.0) {{$7.1\!\times\!10^{{-18}}$}};
\end{{scope}}

% Compact horizontal magma_r colorbar
\begin{{scope}}[shift={{(13.22, 1.32)}}]
{cbar_tikz}
  \draw[charcoal, line width=0.55pt] (0,0) rectangle ({cb_w:.3f},{cb_h:.3f});
  \foreach \xfrac/\lbl in {{0.0/$-18$, 0.333/$-12$, 0.667/$-6$, 1.0/$0$}} {{
    \pgfmathsetmacro{{\tx}}{{\xfrac * {cb_w:.3f}}}
    \draw[charcoal, line width=0.45pt] (\tx, 0) -- (\tx, -0.06);
    \node[font=\fontsize{{7.1}}{{8.2}}\selectfont, color=charcoal, below=1pt] at (\tx, -0.04) {{\lbl}};
  }}
  \node[font=\fontsize{{7.2}}{{8.4}}\selectfont, color=charcoal, left=3pt] at (0, 0.09) {{$\log_{{10}}|\rho|$}};
\end{{scope}}

\node[slbl, color=cobalt] at (15.05, 0.53) {{$\mathbb{{Z}}_5$ kills $CC,CL\!\to\!LC$ (peak ${peak_gain:.0f}\times$ SDP)}};

\end{{tikzpicture}}
\end{{document}}
"""
    return compile_tikz_standalone(tex, "fig01_architecture")


# =============================================================================
# Figure 3: Native LaTeX TikZ 3D Z_2^3 Hypercube + Exact I,X,Z,Y Clifford Matrix
# ZERO dashed divider line; exact individual V_4 column headers; >=6.8 pt text!
# =============================================================================
def build_fig03_tikz() -> Path:
    t2 = json.loads((DATA_DIR / "tier2_ising.json").read_text(encoding="utf-8"))
    cliff = t2["clifford_24_reachability"]
    # Complete 7-regime obstruction hierarchy pyramid: A_4 > V_4 > Z_2={I,Y} / {I,Z}
    # Each row maps gate name -> exact minimal length (int), or special obstruction tag ("phi", "mf")
    v4_all_8 = {"I": 8, "X": 8, "Z": 8, "Y": 8}
    v4_eq_6 = {"I": 6, "X": 6, "Z": 6, "Y": 6}
    a4_12 = {g["name"]: 12 for g in cliff if g["in_A4"]}
    b4_todd_eq = {"I": 2, "X": 6, "Z": 6, "Y": 8}
    b3_todd_ind = {"I": 8, "X": "phi", "Z": "phi", "Y": 12}
    b4_todd_ind = {"I": 4, "X": "phi", "Z": "phi", "Y": 12}
    kitaev_m2 = {"I": 4, "X": "mf", "Z": 8, "Y": "mf"}

    row_specs = [
        (r"Global 3-axis", r"$A_4$ ($12/24$)", a4_12, "emerald"),
        (r"Equal $T$-even", r"$V_4$ ($\epsilon_1\!=\!\epsilon_2$)", v4_eq_6, "charcoal"),
        (r"Indep.\ $T$-even", r"$B_3 / B_4$ ($384$ st.)", v4_all_8, "cobalt"),
        (r"Full $B_4$ $T$-odd", r"equal ($\sigma_1\sigma_3^{-1}$)", b4_todd_eq, "charcoal"),
        (r"$B_3$ Indep.\ $T$-odd", r"Mod-4 $\Phi$ ($\mathbb{Z}_2$)", b3_todd_ind, "plum"),
        (r"Full $B_4$ $T$-odd", r"indep.\ ($[\sigma_1,\sigma_3]$)", b4_todd_ind, "plum"),
        (r"Kitaev Model II", r"Prop.~5 ($\mathbb{Z}_2$)", kitaev_m2, "crimson"),
    ]

    col_widths = [0.56] * 4 + [0.39] * 8 + [0.335] * 12
    col_x = [0.0]
    for w in col_widths:
        col_x.append(col_x[-1] + w)
    d1x, d2x, tot_w = col_x[4], col_x[12], col_x[24]

    # Individual V_4 column headers straight from verified JSON ordering (I, X, Z, Y)!
    v4_header_lines = []
    for j in range(4):
        gname = cliff[j]["name"]
        cx = col_x[j] + col_widths[j] / 2.0
        v4_header_lines.append(
            rf"  \node[font=\scriptsize\bfseries, color=cobalt] at ({cx:.3f}, 4.72) {{${gname}$}};"
        )
    v4_headers = "\n".join(v4_header_lines)

    matrix_lines = []
    n_rows = len(row_specs)
    rh = 0.64
    for r, (l1, l2, spec, lbl_col) in enumerate(row_specs):
        y_bot = (n_rows - 1 - r) * rh
        matrix_lines.append(
            rf"  \node[anchor=east, font=\fontsize{{6.7}}{{7.5}}\selectfont, color={lbl_col}] at (-0.12, {y_bot + 0.43:.3f}) {{{l1}}};"
        )
        matrix_lines.append(
            rf"  \node[anchor=east, font=\fontsize{{6.1}}{{7.0}}\selectfont, color=slateMid] at (-0.12, {y_bot + 0.16:.3f}) {{{l2}}};"
        )
        for j, g in enumerate(cliff):
            nm = g["name"]
            x_left, cw = col_x[j], col_widths[j]
            val = spec.get(nm, None)
            if isinstance(val, int):
                fill_c = "emerald" if r == 0 else "cobalt"
                matrix_lines.append(
                    rf"  \filldraw[fill={fill_c}, draw=white, line width=0.50pt] ({x_left:.3f}, {y_bot + 0.05:.3f}) rectangle ++({cw:.3f}, {rh - 0.10:.3f});"
                )
                matrix_lines.append(
                    rf"  \node[font=\scriptsize\bfseries, color=white] at ({x_left + cw/2:.3f}, {y_bot + rh/2:.3f}) {{{val}}};"
                )
            elif val == "phi":
                matrix_lines.append(
                    rf"  \filldraw[fill=plumSoft, draw=plum!70, line width=0.55pt] ({x_left + 0.015:.3f}, {y_bot + 0.06:.3f}) rectangle ++({cw - 0.03:.3f}, {rh - 0.12:.3f});"
                )
                matrix_lines.append(
                    rf"  \node[font=\fontsize{{6.3}}{{7.2}}\selectfont\bfseries, text=plum, inner sep=0pt] at ({x_left + cw/2:.3f}, {y_bot + rh/2:.3f}) {{$\Phi_4$}};"
                )
            elif val == "mf":
                matrix_lines.append(
                    rf"  \filldraw[fill=crimsonSoft, draw=crimson!70, line width=0.55pt] ({x_left + 0.015:.3f}, {y_bot + 0.06:.3f}) rectangle ++({cw - 0.03:.3f}, {rh - 0.12:.3f});"
                )
                matrix_lines.append(
                    rf"  \node[font=\fontsize{{6.2}}{{7.0}}\selectfont\bfseries, text=crimson, inner sep=0pt] at ({x_left + cw/2:.3f}, {y_bot + rh/2:.3f}) {{$\mathrm{{MF}}$}};"
                )
            else:
                matrix_lines.append(
                    rf"  \filldraw[fill=sliceFill, draw=white, line width=0.50pt] ({x_left:.3f}, {y_bot + 0.05:.3f}) rectangle ++({cw:.3f}, {rh - 0.10:.3f});"
                )
                matrix_lines.append(
                    rf"  \node[font=\scriptsize, color=crimson!55] at ({x_left + cw/2:.3f}, {y_bot + rh/2:.3f}) {{$\times$}};"
                )

    matrix_body = "\n".join(matrix_lines)

    tex = rf"""\documentclass[tikz,border=3pt]{{standalone}}
\usepackage{{amsmath,amssymb,bm,lmodern}}
\usepackage{{tikz}}
\usepackage{{tikz-3dplot}}
\usetikzlibrary{{arrows.meta,calc,shadings,decorations.markings}}

\definecolor{{cobalt}}{{HTML}}{{1B4F8C}}
\definecolor{{cobaltSoft}}{{HTML}}{{EDF3FA}}
\definecolor{{crimson}}{{HTML}}{{B8292F}}
\definecolor{{crimsonSoft}}{{HTML}}{{FBECEC}}
\definecolor{{emerald}}{{HTML}}{{197A64}}
\definecolor{{ochre}}{{HTML}}{{C97A16}}
\definecolor{{ochreSoft}}{{HTML}}{{FCF3E6}}
\definecolor{{plum}}{{HTML}}{{6A3D9A}}
\definecolor{{plumSoft}}{{HTML}}{{F3ECF9}}
\definecolor{{charcoal}}{{HTML}}{{1E293B}}
\definecolor{{slateMid}}{{HTML}}{{64748B}}
\definecolor{{lgray}}{{HTML}}{{CBD5E1}}
\definecolor{{sliceFill}}{{HTML}}{{F1F5F9}}

\begin{{document}}
\tdplotsetmaincoords{{70}}{{124}}
\begin{{tikzpicture}}[
  x=1cm, y=1cm,
  midarr/.style={{decoration={{markings, mark=at position 0.54 with {{\arrow[scale=0.85]{{Stealth}}}}}}, postaction={{decorate}}}},
]

% =========================================================================
% PANEL (a): True 3D Z_2^3 Unit Hypercube Petrie 6-Cycle (Theorem 1)
% =========================================================================
\node[anchor=west, font=\small\bfseries] at (-0.15, 6.26) {{(a)}};
\node[anchor=west, font=\footnotesize, color=charcoal] at (0.48, 6.26) {{$S_3 \hookrightarrow \mathbb{{Z}}_2^3$ hypercube lock}};

\draw[cobalt, line width=1.5pt] (-0.06, 5.82) -- (0.42, 5.82) node[right, font=\scriptsize, color=charcoal] {{$B_1^{{\pm 1}}\!,B_3^{{\pm 1}}$}};
\draw[crimson, dashed, line width=1.5pt] (1.82, 5.82) -- (2.30, 5.82) node[right, font=\scriptsize, color=charcoal] {{$B_2^{{\pm 1}}$}};
\node[font=\scriptsize, color=slateMid, anchor=west] at (3.16, 5.82) {{$\times$ forbidden}};

\begin{{scope}}[shift={{(2.76, 2.15)}}, tdplot_main_coords, scale=2.28]
  \coordinate (v000) at (0,0,0);
  \coordinate (v100) at (1,0,0);
  \coordinate (v010) at (0,1,0);
  \coordinate (v001) at (0,0,1);
  \coordinate (v110) at (1,1,0);
  \coordinate (v101) at (1,0,1);
  \coordinate (v011) at (0,1,1);
  \coordinate (v111) at (1,1,1);

  \draw[->, >=Stealth, slateMid!80, line width=0.68pt] (0,0,0) -- (1.38,0,0) node[below, font=\scriptsize, color=slateMid, yshift=-1pt] {{$m_x$}};
  \draw[->, >=Stealth, slateMid!80, line width=0.68pt] (0,0,0) -- (0,1.36,0) node[right, font=\scriptsize, color=slateMid, xshift=1pt] {{$m_y$}};
  \draw[->, >=Stealth, slateMid!80, line width=0.68pt] (0,0,0) -- (0,0,1.28) node[above, font=\scriptsize, color=slateMid] {{$m_z$}};

  \fill[cobaltSoft, opacity=0.42] (v000) -- (v100) -- (v110) -- (v010) -- cycle;
  \fill[cobaltSoft, opacity=0.22] (v000) -- (v001) -- (v011) -- (v010) -- cycle;
  \fill[cobaltSoft, opacity=0.16] (v001) -- (v101) -- (v111) -- (v011) -- cycle;

  \draw[lgray, densely dashed, line width=0.62pt] (v000) -- (v010);
  \draw[lgray, line width=0.62pt] (v010) -- (v110);
  \draw[lgray, line width=0.62pt] (v010) -- (v011);
  \draw[lgray, line width=0.62pt] (v101) -- (v100);
  \draw[lgray, line width=0.62pt] (v101) -- (v001);
  \draw[lgray, line width=0.62pt] (v101) -- (v111);

  % Exact S_3 Petrie 6-Cycle with crisp bidirectional walk ticks!
  \draw[cobalt, line width=1.75pt, midarr] (v000) -- (v001);
  \draw[crimson, dashed, line width=1.70pt, midarr] (v001) -- (v011);
  \draw[cobalt, line width=1.75pt, midarr] (v011) -- (v111);
  \draw[crimson, dashed, line width=1.70pt, midarr] (v111) -- (v110);
  \draw[cobalt, line width=1.75pt, midarr] (v110) -- (v100);
  \draw[crimson, dashed, line width=1.70pt, midarr] (v100) -- (v000);
\end{{scope}}

\foreach \pt/\pos/\lbl in {{v010/below/{{$(0,1,0)$}}, v101/left/{{$(1,0,1)$}}}} {{
  \node[circle, fill=white, draw=crimson!85, line width=0.85pt, minimum size=9pt, inner sep=0pt, font=\scriptsize\bfseries, text=crimson!85] at (\pt) {{$\times$}};
  \node[font=\fontsize{{6.6}}{{7.5}}\selectfont, text=slateMid, \pos=4.5pt] at (\pt) {{\lbl}};
}}

\foreach \pt/\pos/\perm/\coord in {{
  v001/left/{{$\mathrm{{yxz}}$}}/{{$(0,0,1)$}},
  v011/above right/{{$\mathrm{{zxy}}$}}/{{$(0,1,1)$}},
  v111/above/{{$\mathrm{{zyx}}$}}/{{$(1,1,1)$}},
  v110/below right/{{$\mathrm{{yzx}}$}}/{{$(1,1,0)$}},
  v100/above left/{{$\mathrm{{xzy}}$}}/{{$(1,0,0)$}}
}} {{
  \shade[ball color=charcoal!85] (\pt) circle (2.8pt);
  \draw[white, line width=0.55pt] (\pt) circle (2.8pt);
  \node[font=\scriptsize, color=charcoal, \pos=3.8pt, align=center, fill=white, fill opacity=0.82, text opacity=1, inner sep=0.8pt] at (\pt) {{\perm\\[-1.5pt]\fontsize{{6.5}}{{7.5}}\selectfont\color{{slateMid}}\coord}};
}}

\fill[cobalt, opacity=0.14] (v000) circle (6.5pt);
\draw[cobalt, opacity=0.45, line width=0.85pt] (v000) circle (5.6pt);
\shade[ball color=cobalt] (v000) circle (3.6pt);
\node[font=\scriptsize\bfseries, color=cobalt, below=7pt, xshift=4pt, fill=white, fill opacity=0.84, text opacity=1, inner sep=0.8pt, align=center] at (v000) {{$\mathrm{{xyz}}\;(V_4)$\\[-1.5pt]\fontsize{{6.5}}{{7.5}}\selectfont$(0,0,0)$}};

\node[font=\scriptsize, color=cobalt] at (2.76, 0.14) {{Full $B_4$ ($384$ st.): $A_4 \supset V_4 \supset \mathbb{{Z}}_2$}};

% =========================================================================
% PANEL (b): Complete 7-Regime Obstruction Hierarchy & Minimal Lengths
% =========================================================================
\node[anchor=west, font=\small\bfseries] at (6.16, 6.26) {{(b)}};
\node[anchor=west, font=\footnotesize, color=charcoal] at (6.80, 6.26) {{Complete obstruction pyramid ($24$ Cliffords)}};

\begin{{scope}}[shift={{(8.62, 0.30)}}]
  \fill[emerald] (0.0, 5.38) rectangle ++(0.16, 0.24);
  \fill[cobalt] (0.17, 5.38) rectangle ++(0.16, 0.24);
  \node[anchor=west, font=\fontsize{{6.5}}{{7.5}}\selectfont, color=charcoal] at (0.39, 5.50) {{Reachable ($L_{{\min}}$)}};
  \fill[plumSoft] (2.68, 5.38) rectangle ++(0.30, 0.24);
  \draw[plum, line width=0.5pt] (2.68, 5.38) rectangle ++(0.30, 0.24);
  \node[anchor=west, font=\fontsize{{6.5}}{{7.5}}\selectfont, color=charcoal] at (3.04, 5.50) {{$\Phi_4$: Mod-4 ($\forall L$)}};
  \fill[crimsonSoft] (5.32, 5.38) rectangle ++(0.30, 0.24);
  \draw[crimson, line width=0.5pt] (5.32, 5.38) rectangle ++(0.30, 0.24);
  \node[anchor=west, font=\fontsize{{6.5}}{{7.5}}\selectfont, color=charcoal] at (5.68, 5.50) {{$\mathrm{{MF}}$: Prop.~5}};
  \fill[sliceFill] (7.42, 5.38) rectangle ++(0.30, 0.24);
  \draw[lgray, line width=0.5pt] (7.42, 5.38) rectangle ++(0.30, 0.24);
  \node[anchor=west, font=\fontsize{{6.5}}{{7.5}}\selectfont, color=charcoal] at (7.78, 5.50) {{Mod-2 ($\forall L$)}};

  % Subgroup headers & exact individual V_4 column headers (I, X, Z, Y)!
  \node[font=\scriptsize\bfseries, color=cobalt] at ({d1x/2:.3f}, 5.02) {{$V_4\;(4)$}};
{v4_headers}
  \draw[cobalt, line width=1.15pt] (0.03, 4.54) -- ({d1x - 0.05:.3f}, 4.54);

  \node[font=\scriptsize\bfseries, color=emerald] at ({(d1x + d2x)/2:.3f}, 5.02) {{$A_4 \setminus V_4\;(8)$}};
  \node[font=\fontsize{{6.5}}{{7.5}}\selectfont, color=slateMid] at ({(d1x + d2x)/2:.3f}, 4.72) {{$HS, SH, \pm 2\pi/3$}};
  \draw[emerald, line width=1.15pt] ({d1x + 0.05:.3f}, 4.54) -- ({d2x - 0.05:.3f}, 4.54);

  \node[font=\scriptsize\bfseries, color=crimson] at ({(d2x + tot_w)/2:.3f}, 5.02) {{Odd $S_4 \setminus A_4\;(12)$}};
  \node[font=\fontsize{{6.5}}{{7.5}}\selectfont, color=slateMid] at ({(d2x + tot_w)/2:.3f}, 4.72) {{$S, H, B_2, \dots$ (unreachable)}};
  \draw[crimson, line width=1.15pt] ({d2x + 0.05:.3f}, 4.54) -- ({tot_w - 0.03:.3f}, 4.54);

{matrix_body}

  \draw[charcoal, line width=0.85pt] ({d1x:.3f}, 0.04) -- ({d1x:.3f}, 4.56);
  \draw[charcoal, line width=0.85pt] ({d2x:.3f}, 0.04) -- ({d2x:.3f}, 4.56);
\end{{scope}}

\end{{tikzpicture}}
\end{{document}}
"""
    return compile_tikz_standalone(tex, "fig03_ising_v4_obstruction")


def generate_tikz_figures() -> None:
    print("[TikZ Figures] Compiling Nature Physics / Quantum native LaTeX TikZ figures...")
    build_fig01_tikz()
    build_fig03_tikz()


if __name__ == "__main__":
    generate_tikz_figures()
