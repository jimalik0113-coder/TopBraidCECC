"""
Publication figure generation pipeline for TopBraidCECC (Figs. 2--10, quantumarticle v6.1).

Uses native pdflatex (Computer Modern) typography via TikZ/tikz-3dplot (Figs. 1 & 3)
and Matplotlib's PGF backend (Figs. 2, 4--10), with custom orthographic 3D projection,
frameless legends, exact analytical asymptotes, Watrous SDP checkpoints, and smooth
32x32 SDP and 4D parity ULE phase maps.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import numpy as np
from scipy.interpolate import RectBivariateSpline
from scipy.stats import gaussian_kde
import matplotlib
matplotlib.use("pgf")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LogNorm, LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, Polygon, FancyBboxPatch
from matplotlib.ticker import LogLocator, NullFormatter, AutoMinorLocator, FixedFormatter
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import pymupdf

from topbraidcecc import representations as rep
import make_tikz_figures

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

TEX_BIN = ROOT / ".tools" / "TinyTeX" / "bin" / "windows"
if TEX_BIN.exists():
    os.environ["PATH"] = f"{TEX_BIN};{os.environ.get('PATH', '')}"

COL_WIDTH = 3.40   # Quantum single-column width (inch)
FULL_WIDTH = 7.05  # Quantum double-column width (inch)

# Unified Nature Physics / PRX Quantum / Quantum Restrained Scientific Palette
PHYS_PALETTE = {
    "cobalt":   "#1B4F8C",  # Primary method (CECC / Hybrid / Ext-ARC)
    "crimson":  "#B8292F",  # Bare baseline / forbidden
    "emerald":  "#197A64",  # Second method / suppression gain
    "ochre":    "#C97A16",  # Analytic bound / threshold / SDP check
    "plum":     "#6A3D9A",  # Extended model (D(S3) / Z-gate / 6-anyon)
    "charcoal": "#1E293B",  # Primary ink / frame
    "gray":     "#64748B",  # Secondary neutral
    "tint":     "#F1F5F9",  # Subtle surface shading
}

# Exact perceptually monotonic magma_r transfer matching Fig. 1(c) TikZ colorbar!
_t_samples = np.linspace(0.0, 1.0, 256)
_magma_vis_colors = matplotlib.colormaps["magma_r"](0.02 + 0.86 * (_t_samples ** 1.35))
RHO_CMAP = LinearSegmentedColormap.from_list("magma_r_rho", _magma_vis_colors)


def apply_precision_style() -> None:
    plt.rcParams.update(
        {
            "pgf.texsystem": "pdflatex",
            "text.usetex": True,
            "font.family": "serif",
            "pgf.rcfonts": False,
            "pgf.preamble": r"\usepackage{amsmath,amssymb,bm,lmodern}",
            "font.size": 8.5,
            "axes.titlesize": 8.8,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7.0,
            # Four closed precision-instrument spines + four-way inward ticks + full minor ticks
            "axes.spines.top": True,
            "axes.spines.right": True,
            "axes.spines.bottom": True,
            "axes.spines.left": True,
            "axes.linewidth": 0.75,
            "axes.edgecolor": "#1E293B",
            "xtick.top": True,
            "ytick.right": True,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.major.size": 3.8,
            "ytick.major.size": 3.8,
            "xtick.minor.size": 2.0,
            "ytick.minor.size": 2.0,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "xtick.minor.width": 0.5,
            "ytick.minor.width": 0.5,
            "xtick.minor.visible": True,
            "ytick.minor.visible": True,
            "axes.grid": False,
            "lines.linewidth": 1.45,
            "lines.markersize": 4.2,
            # Frameless Nature/Willow editorial legends!
            "legend.frameon": False,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.06,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def polish_log_axis(ax: plt.Axes, axis: str = "both") -> None:
    if axis in ("x", "both"):
        ax.xaxis.set_major_locator(LogLocator(base=10.0, numticks=10))
        ax.xaxis.set_minor_locator(LogLocator(base=10.0, subs=tuple(range(2, 10)), numticks=12))
        ax.xaxis.set_minor_formatter(NullFormatter())
    if axis in ("y", "both"):
        ax.yaxis.set_major_locator(LogLocator(base=10.0, numticks=10))
        ax.yaxis.set_minor_locator(LogLocator(base=10.0, subs=tuple(range(2, 10)), numticks=12))
        ax.yaxis.set_minor_formatter(NullFormatter())


def draw_slope_triangle(
    ax: plt.Axes,
    x0: float,
    y0: float,
    dx_decades: float,
    slope: float,
    label_dx: str = "1",
    label_dy: str = "2",
    below: bool = True,
    color: str = "#1E293B",
) -> None:
    x1 = x0 * (10.0 ** dx_decades)
    y1 = y0 * (10.0 ** (slope * dx_decades))
    if below:
        ax.plot([x0, x1, x1, x0], [y0, y0, y1, y0], color=color, lw=0.82, zorder=5)
        ax.text(math.sqrt(x0 * x1), y0 * 0.72, label_dx, ha="center", va="top", fontsize=6.8, color=color)
        ax.text(x1 * 1.12, math.sqrt(y0 * y1), label_dy, ha="left", va="center", fontsize=6.8, color=color)
    else:
        ax.plot([x0, x0, x1, x0], [y0, y1, y1, y0], color=color, lw=0.82, zorder=5)
        ax.text(math.sqrt(x0 * x1), y1 * 1.16, label_dx, ha="center", va="bottom", fontsize=6.8, color=color)
        ax.text(x0 * 0.86, math.sqrt(y0 * y1), label_dy, ha="right", va="center", fontsize=6.8, color=color)


def panel_lbl(ax: plt.Axes, letter: str, tag: str = "", pad: float = 5.0) -> None:
    txt = rf"\textbf{{{letter}}}" if not tag else rf"\textbf{{{letter}}}\;\;{tag}"
    ax.set_title(txt, loc="left", pad=pad, fontsize=8.8, color=PHYS_PALETTE["charcoal"])


def load_json(name: str) -> dict:
    return json.loads((DATA_DIR / name).read_text(encoding="utf-8"))


def save_fig(fig: plt.Figure, stem: str) -> None:
    pdf_path = FIG_DIR / f"{stem}.pdf"
    png_path = FIG_DIR / f"preview_{stem}.png"
    fig.savefig(pdf_path, format="pdf", backend="pgf", bbox_inches="tight", pad_inches=0.09)
    plt.close(fig)
    doc = pymupdf.open(str(pdf_path))
    rect = doc[0].rect
    doc[0].get_pixmap(dpi=300).save(str(png_path))
    doc.close()
    print(f"  Saved {pdf_path.name} ({rect.width/72:.2f} x {rect.height/72:.2f} in) + {png_path.name}")


# =============================================================================
# Clean Custom Orthographic 3D Engine (Replaces mplot3d completely — ZERO cages!)
# =============================================================================
class Iso3D:
    def __init__(self, ax: plt.Axes, elev_deg: float = 24.0, azim_deg: float = -48.0, z_scale: float = 1.0):
        self.ax = ax
        self.ax.set_aspect("equal")
        self.ax.axis("off")
        el = math.radians(elev_deg)
        az = math.radians(azim_deg)
        self.eu = np.array([-math.sin(az), math.cos(az), 0.0])
        self.ev = np.array([-math.cos(az) * math.sin(el), -math.sin(az) * math.sin(el), math.cos(el)])
        self.ed = np.array([math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el)])
        self.z_scale = z_scale

    def proj(self, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        p = np.atleast_2d(np.asarray(pts, dtype=float)).copy()
        p[:, 2] *= self.z_scale
        return p @ self.eu, p @ self.ev, p @ self.ed

    def proj_pt(self, x: float, y: float, z: float) -> tuple[float, float, float]:
        u, v, d = self.proj(np.array([[x, y, z]]))
        return float(u[0]), float(v[0]), float(d[0])

    def draw_floor(
        self,
        xlim: tuple[float, float],
        ylim: tuple[float, float],
        z_floor: float,
        xticks: list[float],
        yticks: list[float],
        skip_ytick_labels: tuple[float, ...] = (),
    ) -> None:
        corners = np.array([
            [xlim[0], ylim[0], z_floor], [xlim[1], ylim[0], z_floor],
            [xlim[1], ylim[1], z_floor], [xlim[0], ylim[1], z_floor],
        ])
        u, v, _ = self.proj(corners)
        self.ax.add_patch(Polygon(np.column_stack([u, v]), closed=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.65, zorder=1))
        for x in xticks:
            u0, v0, _ = self.proj_pt(x, ylim[0], z_floor)
            u1, v1, _ = self.proj_pt(x, ylim[1], z_floor)
            self.ax.plot([u0, u1], [v0, v1], color="#E2E8F0", lw=0.55, zorder=1.2)
            ut, vt, _ = self.proj_pt(x, ylim[0] - 0.16 * (ylim[1] - ylim[0]), z_floor)
            self.ax.text(ut, vt, f"{x:g}", fontsize=6.6, color=PHYS_PALETTE["gray"], ha="center", va="center", zorder=1.5)
        for y in yticks:
            u0, v0, _ = self.proj_pt(xlim[0], y, z_floor)
            u1, v1, _ = self.proj_pt(xlim[1], y, z_floor)
            self.ax.plot([u0, u1], [v0, v1], color="#E2E8F0", lw=0.55, zorder=1.2)
            if y in skip_ytick_labels:
                continue
            ut, vt, _ = self.proj_pt(xlim[1] + 0.14 * (xlim[1] - xlim[0]), y, z_floor)
            self.ax.text(ut, vt, f"{y:g}", fontsize=6.6, color=PHYS_PALETTE["gray"], ha="center", va="center", zorder=1.5)

    def draw_axis_arrow(
        self, p0: tuple[float, float, float], p1: tuple[float, float, float],
        label: str, lbl_offset: tuple[float, float] = (0.0, 0.0),
        color: str = "#475569", lw: float = 0.78, zorder: float = 2.0,
    ) -> None:
        u0, v0, _ = self.proj_pt(*p0)
        u1, v1, _ = self.proj_pt(*p1)
        self.ax.add_patch(FancyArrowPatch(
            (u0, v0), (u1, v1), arrowstyle="-|>,head_length=4.0,head_width=2.1",
            color=color, lw=lw, mutation_scale=1.0, zorder=zorder,
        ))
        self.ax.text(u1 + lbl_offset[0], v1 + lbl_offset[1], label,
                     fontsize=7.6, color=PHYS_PALETTE["charcoal"], ha="center", va="center", zorder=zorder + 5)

    def draw_drop_lines(self, pts: np.ndarray, z_floor: float, color: str = "#94A3B8", alpha: float = 0.65) -> None:
        for p in pts:
            if abs(p[2] - z_floor) > 1e-3:
                u0, v0, _ = self.proj_pt(p[0], p[1], z_floor)
                u1, v1, _ = self.proj_pt(p[0], p[1], p[2])
                self.ax.plot([u0, u1], [v0, v1], ":", color=color, lw=0.68, alpha=alpha, zorder=2.2)

    def draw_floor_shadow(self, pts: np.ndarray, z_floor: float, color: str, ls: str = "-", alpha: float = 0.24) -> None:
        sh = pts.copy()
        sh[:, 2] = z_floor
        u, v, _ = self.proj(sh)
        self.ax.plot(u, v, linestyle=ls, color=color, lw=0.90, alpha=alpha, zorder=1.8)

    def draw_polygon_fill(self, pts: np.ndarray, color: str, alpha: float = 0.11, zorder: float = 2.6) -> None:
        u, v, _ = self.proj(pts)
        self.ax.add_patch(Polygon(np.column_stack([u, v]), closed=True, facecolor=color, edgecolor="none", alpha=alpha, zorder=zorder))

    def draw_path(
        self, pts: np.ndarray, color: str, lw: float = 1.65, ls: str = "-",
        marker: str | None = "o", ms: float = 4.2, arrows: bool = False,
        zorder: float = 4.0, label: str | None = None,
    ) -> None:
        u, v, _ = self.proj(pts)
        self.ax.plot(
            u, v, linestyle=ls, color=color, lw=lw, zorder=zorder, label=label,
            marker=marker if marker else None, markersize=ms,
            markeredgecolor="white", markeredgewidth=0.65,
        )
        if arrows:
            for i in range(len(pts) - 1):
                du, dv = u[i + 1] - u[i], v[i + 1] - v[i]
                if math.hypot(du, dv) > 0.14:
                    um, vm = 0.5 * (u[i] + u[i + 1]), 0.5 * (v[i] + v[i + 1])
                    self.ax.add_patch(FancyArrowPatch(
                        (um - 0.12 * du, vm - 0.12 * dv), (um + 0.12 * du, vm + 0.12 * dv),
                        arrowstyle="-|>,head_length=3.8,head_width=2.1",
                        color=color, lw=0.0, mutation_scale=1.0, zorder=zorder + 0.3,
                    ))


def _exact_omega2_fro(gens: dict, errs: dict, word: list[int]) -> float:
    """Compute exact 2nd-order Magnus commutator norm ||(1/2) sum_{a>b} [H'_a, H'_b]||_F."""
    w = np.eye(next(iter(gens.values())).shape[0], dtype=np.complex128)
    hp = []
    for g in word:
        hp.append(w.conj().T @ errs[abs(g)] @ w)
        w = gens[g] @ w
    om2 = np.zeros_like(w)
    for a in range(len(hp)):
        for b in range(a):
            om2 += 0.5 * (hp[a] @ hp[b] - hp[b] @ hp[a])
    return float(np.linalg.norm(om2, "fro"))


# =============================================================================
# Figure 2 (7.05 x 4.25 in): 4-Panel Editorial 2x2 Grid — ZERO Crammed Insets!
#   (a) Cage-free Iso3D Yang-Baxter trajectory split
#   (b) Exact normalized O(eps^2) Magnus plateaus vs analytical ||Omega_2||_F
#   (c) Dedicated bar chart of ALL 7 Tier-1 Yang-Baxter splitting norms ||Delta Omega_1||_F
#   (d) Dedicated full-size 5x5 |Delta Omega_1| matrix with exact numeric cell entries!
# =============================================================================
def make_fig02() -> None:
    dense = load_json("dense_viz_cache.json")
    t1 = load_json("tier1_algebra.json")

    fig = plt.figure(figsize=(FULL_WIDTH, 4.35))
    gs = gridspec.GridSpec(
        2, 2, figure=fig, left=0.14, right=0.96, bottom=0.09, top=0.94,
        height_ratios=[1.12, 0.96], width_ratios=[1.00, 1.08], hspace=0.36, wspace=0.28,
    )

    # --- Panel (a): Spacious Cage-Free Iso3D Yang-Baxter Split ---
    ax1 = fig.add_subplot(gs[0, 0])
    iso = Iso3D(ax1, elev_deg=23.0, azim_deg=-52.0, z_scale=1.05)

    ig, ie = rep.ising_generators()
    fg, fe = rep.fibonacci_1q_generators()
    g6, e6 = rep.fibonacci_6anyon_generators()

    def traj3d(word):
        pts = [np.zeros(3)]
        w = np.eye(2, dtype=np.complex128)
        om = np.zeros((2, 2), dtype=np.complex128)
        for g in word:
            om = om + w.conj().T @ ie[abs(g)] @ w
            w = ig[g] @ w
            pts.append(rep.pauli_vector(om))
        return np.array(pts)

    ta, tb = traj3d([1, 2, 1]), traj3d([2, 1, 2])
    z_floor = -0.22

    iso.draw_floor((-0.20, 1.25), (-1.25, 1.25), z_floor, xticks=[0.0, 0.5, 1.0], yticks=[-1.0, 0.0, 1.0],
                   skip_ytick_labels=(0.0,))
    iso.draw_axis_arrow((0, 0, z_floor), (1.42, 0, z_floor), r"$v_x$", lbl_offset=(0.14, -0.04))
    iso.draw_axis_arrow((0, -1.25, z_floor), (0, 1.48, z_floor), r"$v_y$", lbl_offset=(0.14, 0.05))
    iso.draw_axis_arrow((0, 0, z_floor), (0, 0, 1.40), r"$v_z$", lbl_offset=(-0.15, 0.02))

    iso.draw_floor_shadow(ta, z_floor, PHYS_PALETTE["cobalt"], ls="-", alpha=0.25)
    iso.draw_floor_shadow(tb, z_floor, PHYS_PALETTE["crimson"], ls="--", alpha=0.25)
    iso.draw_drop_lines(ta[1:], z_floor, color=PHYS_PALETTE["cobalt"], alpha=0.45)
    iso.draw_drop_lines(tb[1:], z_floor, color=PHYS_PALETTE["crimson"], alpha=0.45)

    iso.draw_path(ta, PHYS_PALETTE["cobalt"], lw=1.75, ls="-", marker="o", ms=4.5, arrows=True, zorder=5,
                  label=r"$B_1 B_2 B_1$ ($X\!-\!Y\!+\!Z$)")
    iso.draw_path(tb, PHYS_PALETTE["crimson"], lw=1.65, ls="--", marker="s", ms=4.3, arrows=True, zorder=4.8,
                  label=r"$B_2 B_1 B_2$ ($X\!+\!Y\!+\!Z$)")

    for idx_k, (pt, ofs, col) in enumerate((
        (ta[1], (-0.26, 0.04), PHYS_PALETTE["cobalt"]),
        (ta[2], (-0.26, 0.08), PHYS_PALETTE["cobalt"]),
        (ta[3], (-0.22, -0.22), PHYS_PALETTE["cobalt"]),
        (tb[1], (-0.10, -0.24), PHYS_PALETTE["crimson"]),
        (tb[2], (0.28, -0.05), PHYS_PALETTE["crimson"]),
        (tb[3], (0.29, 0.04), PHYS_PALETTE["crimson"]),
    )):
        uk, vk, _ = iso.proj_pt(*pt)
        ax1.text(uk + ofs[0], vk + ofs[1], rf"$k\!=\!{(idx_k % 3) + 1}$", fontsize=6.6, color=col,
                 ha="center", va="center", zorder=7,
                 bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.78))

    u0, v0, _ = iso.proj_pt(0, 0, 0)
    ax1.scatter([u0], [v0], s=32, color=PHYS_PALETTE["charcoal"], edgecolors="white", linewidths=0.8, zorder=7)
    ax1.text(u0 - 0.16, v0 - 0.06, r"$\mathbf{0}$", fontsize=7.5, color=PHYS_PALETTE["charcoal"], ha="right", va="center", zorder=7)

    ua, va, _ = iso.proj_pt(*ta[-1])
    ub, vb, _ = iso.proj_pt(*tb[-1])
    ax1.add_patch(FancyArrowPatch(
        (ua, va), (ub, vb), arrowstyle="<->,head_length=4.2,head_width=2.4",
        color=PHYS_PALETTE["emerald"], lw=1.85, shrinkA=5.0, shrinkB=5.0, zorder=6.5,
    ))
    um, vm = 0.5 * (ua + ub), 0.5 * (va + vb)
    ax1.text(um + 0.14, vm + 0.36, r"$\Delta\Omega_1 = -2Y$" + "\n" + r"$\|\Delta\Omega_1\|_F = 2\sqrt{2}$",
             fontsize=6.8, color=PHYS_PALETTE["emerald"], ha="center", va="bottom", zorder=8)

    ax1.set_xlim(-1.55, 2.02)
    ax1.set_ylim(-1.12, 2.08)
    ax1.legend(loc="upper left", fontsize=6.7, handlelength=1.5, bbox_to_anchor=(-0.03, 1.03))
    panel_lbl(ax1, "(a)", r"3D $\mathfrak{su}(2)$ Yang--Baxter split", pad=5)

    # --- Panel (b): Uncluttered Normalized Magnus O(eps^2) Plateau vs. Exact Analytical ||Omega_2||_F ---
    ax2 = fig.add_subplot(gs[0, 1])
    mt = dense["magnus_truncation"]
    eps = np.array(mt["eps"])
    om2_ising = _exact_omega2_fro(ig, ie, [1, 2, 1])
    om2_fib1q = _exact_omega2_fro(fg, fe, [1, 2, 1])
    om2_fib6a = _exact_omega2_fro(g6, e6, [2, 3, 2])

    c2_ising = np.array(mt["ising"]) / (eps ** 2)
    c2_fib1q = np.array(mt["fib1q"]) / (eps ** 2)
    c2_fib6a = np.array(mt["fib6a"]) / (eps ** 2)

    # Exact analytical commutator asymptotes ||Omega_2||_F (delicate background dashed lines!)
    for val_th, col in ((om2_fib6a, PHYS_PALETTE["plum"]), (om2_ising, PHYS_PALETTE["cobalt"]), (om2_fib1q, PHYS_PALETTE["emerald"])):
        ax2.axhline(val_th, color=col, ls=":", lw=0.85, alpha=0.55, zorder=1)

    ax2.semilogx(eps, c2_fib6a, "-.", color=PHYS_PALETTE["plum"], lw=1.65)
    ax2.semilogx(eps, c2_ising, "-", color=PHYS_PALETTE["cobalt"], lw=1.70)
    ax2.semilogx(eps, c2_fib1q, "--", color=PHYS_PALETTE["emerald"], lw=1.60)
    ax2.semilogx(eps[::12], c2_fib6a[::12], "^", color=PHYS_PALETTE["plum"], ms=4.2, mec="white", mew=0.55, zorder=4)
    ax2.semilogx(eps[::12], c2_ising[::12], "o", color=PHYS_PALETTE["cobalt"], ms=4.1, mec="white", mew=0.55, zorder=4)
    ax2.semilogx(eps[::12], c2_fib1q[::12], "s", color=PHYS_PALETTE["emerald"], ms=3.9, mec="white", mew=0.55, zorder=4)

    ax2.text(1.15e-4, om2_fib6a + 0.08, rf"Fib 6A ($\sigma_2\sigma_3\sigma_2$): $\|\Omega_2\|_F = {om2_fib6a:.3f}$",
             fontsize=6.9, color=PHYS_PALETTE["plum"], va="bottom")
    ax2.text(1.15e-4, om2_ising + 0.08, rf"Ising ($B_1 B_2 B_1$): $\|\Omega_2\|_F = \sqrt{{6}} = {om2_ising:.3f}$",
             fontsize=6.9, color=PHYS_PALETTE["cobalt"], va="bottom")
    ax2.text(1.15e-4, om2_fib1q - 0.09, rf"Fib 1Q ($\sigma_1\sigma_2\sigma_1$): $\|\Omega_2\|_F = {om2_fib1q:.3f}$",
             fontsize=6.9, color=PHYS_PALETTE["emerald"], va="top")

    ax2.plot([], [], ":", color=PHYS_PALETTE["gray"], lw=0.9, label=r"Analytic $\|\Omega_2\|_F$ asymptote")
    ax2.legend(loc="lower left", fontsize=6.7, handlelength=1.6)
    ax2.set_xlim(8.5e-5, 5.8e-2)
    ax2.set_ylim(1.65, 3.38)
    ax2.set_xlabel(r"Perturbation strength $\epsilon$ ($T$-even)")
    ax2.set_ylabel(r"$\|\tilde{W}(\epsilon) - W\mathrm{e}^{-\mathrm{i}\epsilon\Omega_1}\|_F / \epsilon^2$")
    polish_log_axis(ax2, "x")
    ax2.yaxis.set_minor_locator(AutoMinorLocator(2))
    panel_lbl(ax2, "(b)", r"Exact $O(\epsilon^2)$ Magnus convergence", pad=5)

    # --- Panel (c): Dedicated Bar Chart of ALL 7 Verified Tier-1 Splitting Norms ---
    ax3 = fig.add_subplot(gs[1, 0])
    yb = t1["yang_baxter_breaking"]
    bars = [
        (r"Fib 6A cross", yb["fib6a_232_vs_323_T_even"]["cross_block_PiL_dOmega_PiC_fro"], PHYS_PALETTE["crimson"]),
        (r"Fib 1Q ($T$-even/odd)", yb["fib1q_T_even"]["magnus_diff_fro"], PHYS_PALETTE["emerald"]),
        (r"Ising ($T$-even)", yb["ising_T_even"]["magnus_diff_fro"], PHYS_PALETTE["cobalt"]),
        (r"Ising (unif.-$Z$)", yb["ising_uniform_Z"]["magnus_diff_fro"], "#4A78A8"),
        (r"Fib 6A full", yb["fib6a_232_vs_323_T_even"]["magnus_diff_fro"], PHYS_PALETTE["plum"]),
        (r"Fib 1Q (unif.-$Z$)", yb["fib1q_uniform_Z"]["magnus_diff_fro"], "#3F9A84"),
    ]
    ys_b = np.arange(len(bars))
    ax3.barh(ys_b, [b[1] for b in bars], height=0.62, color=[b[2] for b in bars], alpha=0.88, edgecolor="white", lw=0.5)
    for yi, (_, val, _) in enumerate(bars):
        ax3.text(val + 0.08, yi, f"${val:.2f}$", va="center", ha="left", fontsize=6.9, color=PHYS_PALETTE["charcoal"])
    ax3.set_yticks(ys_b)
    ax3.set_yticklabels([b[0] for b in bars], fontsize=7.0)
    ax3.tick_params(axis="y", which="both", length=0, pad=3.5)
    ax3.set_xlim(0, 4.55)
    ax3.set_xticks([0, 1, 2, 3, 4])
    ax3.xaxis.set_minor_locator(AutoMinorLocator(2))
    ax3.set_xlabel(r"First-order Yang--Baxter splitting $\|\Delta\Omega_1\|_F$")
    panel_lbl(ax3, "(c)", r"Splitting across anyon models", pad=5)

    # --- Panel (d): Dedicated Full-Size 5x5 |Delta Omega_1| Heatmap with EXACT Cell Values! ---
    gs_d = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, 1], width_ratios=[1.0, 0.06], wspace=0.06)
    ax4 = fig.add_subplot(gs_d[0, 0])
    ax4_cb = fig.add_subplot(gs_d[0, 1])

    perm = [1, 2, 3, 4, 0]
    dom = np.array(dense["abs_dOmega1_6a"])[np.ix_(perm, perm)]
    vmax_d = float(dom.max())
    im = ax4.imshow(dom, cmap="YlGnBu", vmin=0.0, vmax=vmax_d, interpolation="nearest", aspect="equal")

    # Crisp white cell grid + crimson V_C / |NC> partition lines
    for k in range(5):
        if k > 0:
            lw = 1.25 if k == 4 else 0.45
            col = PHYS_PALETTE["crimson"] if k == 4 else "white"
            ax4.axvline(k - 0.5, color=col, lw=lw)
            ax4.axhline(k - 0.5, color=col, lw=lw)

    # Print exact numerical entries inside every non-zero cell (Iqbal Nature style!)
    for r in range(5):
        for c in range(5):
            v = float(dom[r, c])
            if v > 0.02:
                txt_col = "white" if v > 0.80 * vmax_d else PHYS_PALETTE["charcoal"]
                ax4.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=6.7, color=txt_col)

    basis_lbls = [r"$|00\rangle$", r"$|01\rangle$", r"$|10\rangle$", r"$|11\rangle$", r"$|\mathrm{NC}\rangle$"]
    ax4.set_xticks(range(5))
    ax4.set_xticklabels(basis_lbls, fontsize=6.9)
    ax4.set_yticks(range(5))
    ax4.set_yticklabels(basis_lbls, fontsize=6.9)
    ax4.tick_params(which="both", length=0, pad=2.5)
    ax4.set_xlabel(r"Fusion basis ($V_C \oplus \mathrm{span}\{|\mathrm{NC}\rangle\}$)")
    ax4.set_title(r"\textbf{(d)}\;\;6-anyon $|\Delta\Omega_1|$ ($\|\Pi_L\Delta\Omega_1\Pi_C\|_F\!=\!1.453$)",
                  loc="left", pad=5.5, fontsize=7.9, color=PHYS_PALETTE["charcoal"])

    # Align colorbar height strictly to square imshow bounding box
    fig.canvas.draw()
    pos4 = ax4.get_position()
    ax4_cb.set_position([pos4.x1 + 0.014, pos4.y0, 0.015, pos4.height])
    cb = fig.colorbar(im, cax=ax4_cb)
    cb.set_ticks([0.0, 0.5, 1.0, 1.45])
    cb.set_ticklabels(["0.0", "0.5", "1.0", "1.45"])
    cb.set_label(r"$|\Delta\Omega_1|_{ij}$", fontsize=7.5)
    cb.ax.tick_params(labelsize=6.7, direction="in")

    save_fig(fig, "fig02_yang_baxter_splitting")


# =============================================================================
# Figure 4 (7.05 x 3.35 in): Cage-Free 3D Error Polygons + Exact SDP Diamond Scaling
# =============================================================================
def make_fig04() -> None:
    t2 = load_json("tier2_ising.json")
    dense = load_json("dense_viz_cache.json")
    sc = t2["ising_X_scaling"]
    ixd = dense["ising_x_dense"]

    fig = plt.figure(figsize=(FULL_WIDTH, 3.45))
    gs = gridspec.GridSpec(1, 2, figure=fig, left=0.01, right=0.98, bottom=0.17, top=0.91, width_ratios=[1.05, 1.15], wspace=0.25)

    # --- Panel (a): Spacious Cage-Free Iso3D Closed Error Polygons ---
    ax1 = fig.add_subplot(gs[0, 0])
    iso = Iso3D(ax1, elev_deg=24.0, azim_deg=-46.0, z_scale=1.14)
    ig, ie = rep.ising_generators()

    def tot_traj3d(word, r_asym=1.37):
        pts = [np.zeros(3)]
        w = np.eye(2, dtype=np.complex128)
        om = np.zeros((2, 2), dtype=np.complex128)
        for g in word:
            c = abs(g)
            wt = 1.0 if c == 1 else r_asym
            om = om + wt * (w.conj().T @ ie[c] @ w)
            w = ig[g] @ w
            pts.append(rep.pauli_vector(om))
        return np.array(pts)

    t_bare = tot_traj3d([2, 2])
    t_x = tot_traj3d([2, 1, 1, 2, 2, 1, 1, -2])
    t_y = tot_traj3d([1, 2, 1, 1, 2, 2, 1, 1, -2, -1])
    t_z = tot_traj3d([1, 2, 2, 1, 1, 2, 2, -1])
    z_floor = -1.15

    iso.draw_floor((-1.6, 2.95), (-2.85, 2.25), z_floor, xticks=[-1, 0, 1, 2], yticks=[-2, 0, 2], skip_ytick_labels=(0,))
    iso.draw_axis_arrow((-1.6, 0, z_floor), (3.35, 0, z_floor), r"$v_x$", lbl_offset=(0.24, -0.08))
    iso.draw_axis_arrow((0, -2.85, z_floor), (0, 2.95, z_floor), r"$v_y$", lbl_offset=(0.14, 0.24))
    iso.draw_axis_arrow((0, 0, z_floor), (0, 0, 1.58), r"$v_z$", lbl_offset=(0.28, -0.02))

    iso.draw_polygon_fill(t_z[:-1], PHYS_PALETTE["plum"], alpha=0.10, zorder=2.5)
    iso.draw_polygon_fill(t_x[:-1], PHYS_PALETTE["cobalt"], alpha=0.13, zorder=3.0)
    iso.draw_polygon_fill(t_y[:-1], PHYS_PALETTE["emerald"], alpha=0.13, zorder=3.4)
    iso.draw_drop_lines(t_y[[1, 3, 5, 7]], z_floor, color=PHYS_PALETTE["emerald"], alpha=0.35)
    iso.draw_drop_lines(t_bare[[-1]], z_floor, color=PHYS_PALETTE["crimson"], alpha=0.50)

    iso.draw_path(t_bare, PHYS_PALETTE["crimson"], lw=1.85, ls="--", marker="^", ms=4.7, arrows=True, zorder=4.5,
                  label=r"Bare $X$ ($L\!=\!2$, open)")
    iso.draw_path(t_x, PHYS_PALETTE["cobalt"], lw=1.70, ls="-", marker="o", ms=3.9, zorder=5.2,
                  label=r"CECC $X$ ($L\!=\!8$, closed)")
    iso.draw_path(t_y, PHYS_PALETTE["emerald"], lw=1.60, ls="-", marker="s", ms=3.7, zorder=5.8,
                  label=r"CECC $Y$ ($L\!=\!10$, closed)")
    iso.draw_path(t_z, PHYS_PALETTE["plum"], lw=1.35, ls="-.", marker=None, zorder=3.6,
                  label=r"CECC $Z$ ($L\!=\!8$, closed)")

    u0, v0, _ = iso.proj_pt(0, 0, 0)
    ax1.scatter([u0], [v0], s=44, color=PHYS_PALETTE["charcoal"], edgecolors="white", linewidths=0.85, zorder=7)
    ax1.text(u0 - 0.24, v0 - 0.16, r"$\mathbf{0}$", fontsize=7.6, color=PHYS_PALETTE["charcoal"], ha="right", va="top", zorder=8,
             bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.82))

    ub, vb, _ = iso.proj_pt(*t_bare[-1])
    ax1.text(ub + 0.08, vb - 0.36, r"Bare $(2.74,0,0)$", fontsize=6.9, color=PHYS_PALETTE["crimson"], ha="center", va="top", zorder=8)

    ax1.set_xlim(-3.25, 3.85)
    ax1.set_ylim(-2.85, 3.60)
    ax1.legend(loc="upper center", ncol=2, fontsize=6.6, handlelength=1.45, columnspacing=0.9, bbox_to_anchor=(0.48, 1.02))
    panel_lbl(ax1, "(a)", r"3D $\mathfrak{su}(2)$ closed error polygons", pad=4)

    # --- Panel (b): ALL Watrous SDP Checkpoints + 96-pt Scaling + Asymmetry Inset ---
    ax2 = fig.add_subplot(gs[0, 1])
    eps_d = np.array(ixd["eps"])
    eps_s = np.array(sc["eps_grid"])
    db_sdp = np.array(sc["bare_diamond_sdp"])
    dc_sdp = np.array(sc["cecc_diamond_sdp"])
    b4 = sc["benchmarks"]["1e-04"]

    # Plot ALL exact Watrous SDP checkpoints (not subsampled!)
    ax2.loglog(eps_d, ixd["bare"], "--", color=PHYS_PALETTE["crimson"], lw=1.55,
               label=rf"Bare $L=2$ (slope ${sc['slope_bare']:.3f}$)")
    ax2.loglog(eps_s, db_sdp, "o", color=PHYS_PALETTE["crimson"], mfc="white",
               mec=PHYS_PALETTE["crimson"], ms=4.4, mew=0.95, zorder=4)
    ax2.loglog(eps_d, ixd["cecc"], "-", color=PHYS_PALETTE["cobalt"], lw=1.75,
               label=rf"CECC $L=8$ (slope ${sc['slope_cecc']:.3f}$)")
    ax2.loglog(eps_s, dc_sdp, "s", color=PHYS_PALETTE["cobalt"], mfc="white",
               mec=PHYS_PALETTE["cobalt"], ms=4.1, mew=0.95, zorder=4)
    ax2.plot([], [], "o", mfc="white", mec=PHYS_PALETTE["charcoal"], ms=4.3, mew=0.95,
             label=r"Watrous SDP ($\Delta \le 1.1\!\times\!10^{-8}$)")

    draw_slope_triangle(ax2, 7.2e-3, 5.5e-2, 0.38, 1.0, "1", "1", below=False, color=PHYS_PALETTE["crimson"])
    draw_slope_triangle(ax2, 3.0e-4, 1.4e-6, 0.46, 2.0, "1", "2", below=True, color=PHYS_PALETTE["cobalt"])

    # Highlight exact suppression at 1e-4 (2,627x) and subtle milestone tick at 1e-3 (250x)
    ax2.annotate(
        "", xy=(1.0e-4, b4["cecc_diamond"] * 1.38), xytext=(1.0e-4, b4["bare_diamond"] * 0.72),
        arrowprops=dict(arrowstyle="<->", color=PHYS_PALETTE["emerald"], lw=1.45), zorder=5,
    )
    ax2.text(1.22e-4, math.sqrt(b4["bare_diamond"] * b4["cecc_diamond"]),
             rf"\textbf{{{b4['suppression_factor']:,.0f}$\times$}}",
             fontsize=7.7, color=PHYS_PALETTE["emerald"], va="center", ha="left")
    b3 = sc["benchmarks"]["1e-03"]
    ax2.annotate(
        "", xy=(1.0e-3, b3["cecc_diamond"] * 1.42), xytext=(1.0e-3, b3["bare_diamond"] * 0.70),
        arrowprops=dict(arrowstyle="<->", color=PHYS_PALETTE["emerald"], lw=1.0, alpha=0.65), zorder=5,
    )
    ax2.text(1.18e-3, math.sqrt(b3["bare_diamond"] * b3["cecc_diamond"]) * 1.12,
             rf"${b3['suppression_factor']:.0f}\times$", fontsize=6.8, color=PHYS_PALETTE["emerald"], va="center", ha="left")

    ax2.set_xlabel(r"Hybridization error $\epsilon$ ($\epsilon_2 = 1.37\epsilon$)", labelpad=4.5)
    ax2.set_ylabel(r"Diamond-norm error $\|\tilde{\mathcal{U}} - \mathcal{U}_X\|_\diamond$")
    ax2.set_xlim(7.8e-5, 4.6e-2)
    ax2.set_ylim(8e-8, 3.5e-1)
    polish_log_axis(ax2, "both")
    ax2.legend(loc="upper left", fontsize=6.6, handlelength=1.45)
    panel_lbl(ax2, "(b)", r"Ising $X$ diamond scaling", pad=4)

    # Clean frameless-interior asymmetry inset
    ax_in = inset_axes(
        ax2, width="37%", height="32%", loc="lower right",
        bbox_to_anchor=(0.0, 0.17, 0.98, 0.94), bbox_transform=ax2.transAxes,
    )
    ax_in.loglog(ixd["asym_ratios"], ixd["asym_bare"], "--", color=PHYS_PALETTE["crimson"], lw=1.2)
    ax_in.loglog(ixd["asym_ratios"], ixd["asym_cecc"], "-", color=PHYS_PALETTE["cobalt"], lw=1.35)
    ax_in.axvline(1.37, color=PHYS_PALETTE["ochre"], ls=":", lw=0.95)
    ax_in.set_xlabel(r"$\epsilon_2/\epsilon_1$ ($\epsilon_1\!=\!10^{-3}$)", fontsize=6.6, labelpad=1.5)
    ax_in.set_ylabel(r"$\|\Delta\mathcal{U}\|_\diamond$", fontsize=6.6, labelpad=1.5)
    ax_in.tick_params(axis="both", which="major", labelsize=6.5, length=2.4, pad=1.5)
    ax_in.tick_params(axis="both", which="minor", length=1.2)
    polish_log_axis(ax_in, "both")

    save_fig(fig, "fig04_ising_diamond_scaling")


# =============================================================================
# Figure 5 (7.05 x 5.10 in): 2-Row Fibonacci Showcase — Non-Compact Theorem 2(a-c)
#   Top Row:    (a) Poincare drift vs. Newton-Schulz O(s^4) commutator & noisy floor
#               (b) 16 pure-translation 2D PCA convex hull (0 in interior, t=0.0249)
#   Bottom Row: (c) Fibonacci H KBS slope 2.00  (d) Fibonacci T slope 2.01  (e) 100 Haar gates
# =============================================================================
def make_fig05() -> None:
    t3 = load_json("tier3_fibonacci_kbs.json")
    rt = load_json("b4_liouville_benchmarks.json")
    r2 = load_json("core_benchmarks.json")
    ts_by_gate = {r["gate"]: r for r in rt["two_stage_iterative_kick"]["records"]}
    t2c = r2["thm2_noncompact_teven_closures"]

    fig = plt.figure(figsize=(FULL_WIDTH, 5.10))
    gs_top = gridspec.GridSpec(
        1, 2, figure=fig, left=0.085, right=0.98, bottom=0.61, top=0.93,
        width_ratios=[1.15, 0.95], wspace=0.28,
    )
    gs_bot = gridspec.GridSpec(
        1, 3, figure=fig, left=0.085, right=0.98, bottom=0.08, top=0.44,
        width_ratios=[1.0, 1.0, 1.08], wspace=0.18,
    )

    # --- Top Row Panel (a): Poincare Recurrence Counterexample vs. Zero-Drift Newton-Schulz ---
    ax_nc = fig.add_subplot(gs_top[0, 0])
    ps = t2c["poincare_counterexample_sweep"]
    ns = t2c["newton_schulz_exact_anchors_sweep"]
    s_p = np.array([x["s"] for x in ps])
    dr_p = np.array([x["tangent_drift"] for x in ps])
    psu_p = np.array([x["psu2_err"] for x in ps])
    s_n = np.array([x["s"] for x in ns])
    cv_n = np.array([x["comm_v_err"] for x in ns])
    sat_v = t2c["newton_schulz_noisy_anchor_eps1e2"]["self_map_v_saturation"]

    ax_nc.loglog(s_p, dr_p, "s-", color=PHYS_PALETTE["crimson"], lw=1.65, ms=4.2, mec="white", mew=0.55,
                 label=r"Poincar\'e $a^k$ tangent drift ($O(1)$)")
    ax_nc.loglog(s_p, psu_p, "^:", color=PHYS_PALETTE["ochre"], lw=1.30, ms=3.8, mec="white", mew=0.5,
                 label=r"Poincar\'e $a^k$ base $\mathrm{PSU}(2)$ err.")
    ax_nc.loglog(s_n, cv_n, "o-", color=PHYS_PALETTE["cobalt"], lw=1.70, ms=4.2, mec="white", mew=0.55,
                 label=r"Newton--Schulz $[a,b]_{\mathrm{IF2}}$ (exact)")
    ax_nc.axhline(sat_v, color=PHYS_PALETTE["gray"], ls="--", lw=1.15,
                  label=r"Noisy anchor ($\varepsilon_P\!=\!10^{-2}$)")
    ax_nc.axhspan(1e-19, 2.2e-16, color=PHYS_PALETTE["emerald"], alpha=0.07, zorder=0)

    ax_nc.text(0.048, dr_p[1] * 2.25, rf"$\mathbf{{{dr_p[1]:.2f}}}$ ($k\!=\!125$)", fontsize=6.4,
               color=PHYS_PALETTE["crimson"], ha="center", va="bottom")
    ax_nc.text(0.0030, 8e-16, r"float64", fontsize=5.8, color=PHYS_PALETTE["emerald"], ha="left", va="bottom")
    draw_slope_triangle(ax_nc, 0.017, 1.5e-14, 0.42, 7.0, "1", "7", below=True, color=PHYS_PALETTE["cobalt"])

    ax_nc.set_xlim(2.4e-3, 1.35e-1)
    ax_nc.set_ylim(1e-19, 350.0)
    polish_log_axis(ax_nc, "both")
    ax_nc.set_xlabel(r"Step size $s$ in $G = \mathrm{SU}(2)\ltimes\mathfrak{su}(2)^{\oplus 2}$", fontsize=7.9)
    ax_nc.set_ylabel(r"Tangent / group error", fontsize=7.9)
    ax_nc.legend(loc="center left", bbox_to_anchor=(0.01, 0.50), fontsize=5.6, handlelength=1.2, borderaxespad=0.2)
    panel_lbl(ax_nc, "(a)", r"Non-compact $T$-even counterexample \& NS", pad=4)

    # --- Top Row Panel (b): 24 Pure-Translation 2D PCA Convex Hull + Exact Q(sqrt5) Kronecker ---
    ax_ch = fig.add_subplot(gs_top[0, 1])
    pts2 = np.array(t2c["pure_translations_6d"]["pca_2d"])
    t6_val = t2c["pure_translations_6d"]["lp_interior_margin_t"]
    t12_val = t2c["exact_kronecker_certificate"]["twelve_dim_12_conjugators"]["lp_interior_margin_t"]
    from scipy.spatial import ConvexHull
    hull = ConvexHull(pts2)
    hx = np.append(pts2[hull.vertices, 0], pts2[hull.vertices[0], 0])
    hy = np.append(pts2[hull.vertices, 1], pts2[hull.vertices[0], 1])
    ax_ch.fill(hx, hy, color=PHYS_PALETTE["cobalt"], alpha=0.12, zorder=1)
    ax_ch.plot(hx, hy, "-", color=PHYS_PALETTE["cobalt"], lw=1.35, zorder=2, label=r"$\mathrm{conv}\{t_{a,j}\}$ ($24$ vectors)")
    ax_ch.scatter(pts2[:, 0], pts2[:, 1], s=22, color=PHYS_PALETTE["cobalt"], edgecolors="white", lw=0.55, zorder=4)
    ax_ch.scatter([0.0], [0.0], s=64, marker="*", color=PHYS_PALETTE["crimson"], edgecolors="white", lw=0.5, zorder=6,
                  label=rf"$\mathbf{{0}} \in \mathrm{{int}}$ ($t\!=\!{t6_val:.4f}$)")
    ax_ch.axhline(0.0, color="#CBD5E1", ls=":", lw=0.7, zorder=0)
    ax_ch.axvline(0.0, color="#CBD5E1", ls=":", lw=0.7, zorder=0)
    ax_ch.text(0.04, 0.94,
               rf"$\mathbb{{Q}}(\sqrt{{5}})$ rank $6/6$ ($t_{{6\mathrm{{D}}}}\!=\!{t6_val:.4f}$)" + "\n"
               + rf"$12\mathrm{{D}}$ ($48$ vec.): rank $12/12$ ($t\!=\!{t12_val:.4f}$)",
               transform=ax_ch.transAxes, ha="left", va="top", fontsize=5.8, color=PHYS_PALETTE["charcoal"],
               bbox=dict(boxstyle="square,pad=0.18", fc="white", ec="#CBD5E1", lw=0.45, alpha=0.92))
    ax_ch.set_xlabel(r"PCA coordinate $u_1$ (pure translations)", fontsize=7.9)
    ax_ch.set_ylabel(r"PCA coordinate $u_2$", fontsize=7.9)
    ax_ch.set_xlim(-28.0, 28.0)
    ax_ch.set_ylim(-28.0, 34.0)
    ax_ch.xaxis.set_minor_locator(AutoMinorLocator(2))
    ax_ch.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax_ch.legend(loc="lower right", fontsize=5.8, handlelength=1.2)
    panel_lbl(ax_ch, "(b)", r"$\mathbb{Q}(\sqrt{5})$ Kronecker + LP (Thm.~2(2))", pad=4)

    # --- Bottom Row Panels (c)-(e): Exact KBS Slope 2.00 + 100 Haar Gates ---
    ax0 = fig.add_subplot(gs_bot[0, 0])
    ax1 = fig.add_subplot(gs_bot[0, 1], sharey=ax0)
    ax2 = fig.add_subplot(gs_bot[0, 2])
    plt.setp(ax1.get_yticklabels(), visible=False)

    legend_handles = []
    for idx, (ax, gname, letter, tag) in enumerate((
        (ax0, "H", "(c)", r"Fibonacci $H$"),
        (ax1, "T", "(d)", r"Fibonacci $T$"),
    )):
        gd = t3["named_gates"][gname]
        eps = np.array(gd["curve_base"]["eps_grid"])
        eb = np.array(gd["curve_base"]["diamond_to_target"])
        er = np.array(gd["curve_cecc_rough"]["diamond_to_target"])
        ek = np.array(gd["curve_cecc_kbs"]["diamond_to_target"])
        ts_r = ts_by_gate[gname]
        eps_ts = np.array(ts_r["eps_curve"])
        e_ts = np.array(ts_r["diamond_ts_curve"])

        l1, = ax.loglog(eps, eb, "--^", color=PHYS_PALETTE["crimson"], lw=1.40, ms=3.2, mec="white", mew=0.45, label="Bare KBS")
        l2, = ax.loglog(eps, er, "-.o", color=PHYS_PALETTE["gray"], lw=1.25, ms=2.9, mec="white", mew=0.45, label=r"Rough $L=18$")
        l3, = ax.loglog(eps, ek, "-s", color=PHYS_PALETTE["cobalt"], lw=1.50, ms=3.2, mec="white", mew=0.45, label="1-stage KBS")
        l5, = ax.loglog(eps_ts, e_ts, "-D", color=PHYS_PALETTE["emerald"], lw=1.45, ms=3.0, mec="white", mew=0.45, zorder=5, label="2-stage Pal.")
        sdp_pts = gd["curve_cecc_kbs"]["sdp_checks"]
        l4, = ax.loglog([p["eps"] for p in sdp_pts], [p["sdp"] for p in sdp_pts], "o",
                        mfc="none", mec=PHYS_PALETTE["ochre"], ms=6.0, mew=1.2, zorder=6, label="Watrous SDP")
        if idx == 0:
            legend_handles = [l1, l2, l3, l5, l4]

        es_r = gd["eps_star_rough_pred"]
        if eps.min() < es_r < eps.max():
            ax.axvline(es_r, color=PHYS_PALETTE["gray"], ls=":", lw=0.90)
            ax.text(es_r * 1.18, 2.3e-1, r"$\epsilon^*_{\mathrm{rough}}$", fontsize=6.4, color=PHYS_PALETTE["charcoal"])

        i_bm = 3
        gain_bm = gd["suppression_at_1e-4"]
        ax.annotate("", xy=(eps[i_bm], ek[i_bm] * 1.45), xytext=(eps[i_bm], eb[i_bm] * 0.72),
                    arrowprops=dict(arrowstyle="<->", color=PHYS_PALETTE["emerald"], lw=1.30))
        lbl_g = rf"\textbf{{{gain_bm:.0f}$\times$}}" if gain_bm >= 100 else rf"\textbf{{{gain_bm:.1f}$\times$}}"
        ax.text(eps[i_bm] * 0.85, math.sqrt(eb[i_bm] * ek[i_bm]) * 1.45, lbl_g,
                fontsize=6.9, color=PHYS_PALETTE["emerald"], ha="right", va="center")

        draw_slope_triangle(ax, 5.2e-4, 1.5e-4, 0.55, 2.0, "1", "2", below=True, color=PHYS_PALETTE["cobalt"])
        s_k = gd["curve_cecc_kbs"]["slope_to_target"]
        s_r = gd["curve_cecc_rough"]["slope_to_target"]
        ax.text(1.45e-3, 1.6e-5, rf"slope ${s_k:.2f}$", fontsize=6.5, color=PHYS_PALETTE["cobalt"], ha="center")
        if idx == 0:
            x_pt = 5.5e-4
            y_pt = float(np.interp(x_pt, eps, er))
            ax.annotate(
                rf"rough:" + "\n" + rf"${s_r:.2f}$",
                xy=(x_pt, y_pt * 1.20), xytext=(9.5e-4, 2.2e-2),
                fontsize=6.1, color=PHYS_PALETTE["gray"], ha="center", va="center", linespacing=1.02,
                arrowprops=dict(arrowstyle="->", color=PHYS_PALETTE["gray"], lw=0.72, shrinkA=1.5, shrinkB=1.5),
            )
        else:
            x_pt = 2.6e-4
            y_pt = float(np.interp(x_pt, eps, er))
            ax.annotate(
                rf"rough:" + "\n" + rf"${s_r:.2f}$",
                xy=(x_pt, y_pt * 1.25), xytext=(5.2e-4, 5.2e-3),
                fontsize=6.1, color=PHYS_PALETTE["gray"], ha="center", va="center", linespacing=1.02,
                arrowprops=dict(arrowstyle="->", color=PHYS_PALETTE["gray"], lw=0.72, shrinkA=1.5, shrinkB=1.5),
            )

        ax.set_xlabel(r"Over-rotation $\epsilon$ ($T$-odd)", fontsize=7.9)
        if idx == 0:
            ax.set_ylabel(r"Diamond norm $\|\tilde{\mathcal{U}} - \mathcal{U}\|_\diamond$", fontsize=7.9)
        ax.set_ylim(2.2e-6, 7.5e-1)
        polish_log_axis(ax, "both")
        panel_lbl(ax, letter, tag, pad=4)

    haar = t3["haar_100"]
    slopes = np.array([r["slope_cecc_target"] for r in haar["records"]])
    gains = np.array([r["suppression_1e-4"] for r in haar["records"]])
    q25_s, q75_s = np.percentile(slopes, [25, 75])
    ax2.axvspan(1.95, 2.05, color=PHYS_PALETTE["emerald"], alpha=0.09, zorder=0)
    bins = np.linspace(1.86, 2.14, 23)
    ax2.hist(slopes, bins=bins, density=True, color=PHYS_PALETTE["cobalt"], alpha=0.76, edgecolor="white", lw=0.5, zorder=2)
    sigma_rob = min(np.std(slopes, ddof=1), (q75_s - q25_s) / 1.34)
    bw_factor = (0.9 * sigma_rob * (len(slopes) ** (-0.2))) / np.std(slopes, ddof=1)
    xs_kde = np.linspace(1.86, 2.14, 260)
    ax2.plot(xs_kde, gaussian_kde(slopes, bw_method=bw_factor)(xs_kde), "-", color=PHYS_PALETTE["charcoal"], lw=1.30, zorder=3)
    ax2.axvline(2.0, color=PHYS_PALETTE["crimson"], ls="--", lw=1.20, zorder=4)
    in_view = slopes[(slopes >= 1.855) & (slopes <= 2.155)]
    ax2.plot(in_view, np.full_like(in_view, -0.85), "|", color=PHYS_PALETTE["cobalt"], ms=3.5, mew=0.6, alpha=0.65, zorder=5)
    ax2.plot([q25_s, q75_s], [20.6, 20.6], "-", color=PHYS_PALETTE["charcoal"], lw=1.3, zorder=5)
    ax2.text(1.992, 30.0, r"Ideal: $2.00$", fontsize=6.4, color=PHYS_PALETTE["crimson"], ha="right")
    ax2.text(1.860, 26.0, rf"${haar['slope_target_mean']:.3f}\!\pm\!{haar['slope_target_std']:.3f}$" + "\n" + r"$97/100$ in $\pm 0.05$",
             fontsize=6.1, color=PHYS_PALETTE["charcoal"], ha="left", va="top")
    ax2.set_ylim(-1.7, 33.8)
    ax2.set_xlim(1.852, 2.155)
    ax2.set_xticks([1.9, 2.0, 2.1])
    ax2.set_yticks([0, 10, 20, 30])
    ax2.xaxis.set_minor_locator(AutoMinorLocator(2))
    ax2.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax2.set_xlabel(r"Empirical slope ($\epsilon\!\in\![10^{-4},3\!\times\!10^{-3}]$)", fontsize=7.8)
    ax2.set_ylabel("Density", fontsize=7.9)
    panel_lbl(ax2, "(e)", "100 Haar gates", pad=4)

    ax_g = inset_axes(ax2, width="37%", height="33%", loc="upper right",
                      bbox_to_anchor=(0.0, -0.07, 0.98, 0.95), bbox_transform=ax2.transAxes)
    ax_g.hist(np.log10(gains), bins=11, color=PHYS_PALETTE["emerald"], alpha=0.84, edgecolor="white", lw=0.4)
    ax_g.axvline(math.log10(haar["median_suppression_1e-4"]), color=PHYS_PALETTE["crimson"], ls="--", lw=0.90)
    ax_g.set_xlabel(r"$\log_{10}(\mathrm{gain})$", fontsize=5.8, labelpad=1.0)
    ax_g.set_title(rf"Med.\ ${haar['median_suppression_1e-4']:.0f}\times$", fontsize=5.8, pad=1.5, color=PHYS_PALETTE["emerald"])
    ax_g.tick_params(labelsize=5.6, length=1.8, pad=1.0)
    ax_g.set_xticks([1.5, 2.0, 2.5])

    fig.legend(handles=legend_handles, loc="center", bbox_to_anchor=(0.52, 0.515),
               ncol=5, handlelength=1.4, columnspacing=1.0, fontsize=6.7)
    save_fig(fig, "fig05_fibonacci_kbs_slope2")


# =============================================================================
# Figure 6 (7.05 x 3.05 in): Cocycle-MITM + L=18 Crossover + Broken-Axis [CNOT] Pareto
# =============================================================================
def make_fig06() -> None:
    mitm = load_json("tier3_mitm_pareto.json")
    cnot = load_json("tier3_6anyon_cnot.json")
    dense = load_json("dense_viz_cache.json")

    fig = plt.figure(figsize=(FULL_WIDTH, 3.05))
    gs_outer = gridspec.GridSpec(1, 4, figure=fig, left=0.06, right=0.94, bottom=0.15, top=0.90,
                                 width_ratios=[0.96, 1.00, 1.34, 0.05], wspace=0.44)

    # Panel (a): 1Q H MITM Pareto
    ax1 = fig.add_subplot(gs_outer[0, 0])
    len_styles = [
        ("L14", PHYS_PALETTE["gray"], "^", ":"),
        ("L16", PHYS_PALETTE["ochre"], "D", "-."),
        ("L18", PHYS_PALETTE["emerald"], "s", "--"),
        ("L20", PHYS_PALETTE["cobalt"], "o", "-"),
    ]
    for lkey, col, mk, ls in len_styles:
        pts = sorted(mitm[lkey]["gates"]["H"]["pareto_sweep"], key=lambda p: p["ideal_diamond_err"])
        ax1.plot([p["ideal_diamond_err"] for p in pts], [p["omega1_total"] for p in pts],
                 linestyle=ls, marker=mk, color=col, ms=4.1, lw=1.45,
                 mec="white", mew=0.55, label=rf"$L={mitm[lkey]['total_len']}$")

    ax1.set_xscale("log")
    ax1.set_xticks([0.04, 0.1, 0.2, 0.5])
    ax1.xaxis.set_major_formatter(FixedFormatter(["0.04", "0.10", "0.20", "0.50"]))
    ax1.xaxis.set_minor_formatter(NullFormatter())
    ax1.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax1.set_xlim(0.036, 0.72)
    ax1.set_ylim(0, 5.95)
    ax1.set_xlabel(r"Ideal diamond error $d_{\mathrm{ideal}}$")
    ax1.set_ylabel(r"Magnus norm $\|\Omega_1\|_2$")
    ax1.legend(loc="upper right", fontsize=6.8, handlelength=1.5)
    panel_lbl(ax1, "(a)", r"1Q $H$ MITM")

    # Panel (b): Dense 70-pt L=18 Zero-Depth-Overhead Crossover with explicit epsilon_x marker
    ax2 = fig.add_subplot(gs_outer[0, 1])
    m18 = dense["mitm18_dense"]
    ep = np.array(m18["eps"])
    st_t, ce_t = np.array(m18["std_tot"]), np.array(m18["cecc_tot"])
    # Exact crossover eps where CECC_total crosses below Std_total
    i_x = int(np.argmin(np.abs(ce_t - st_t)))
    ep_x = float(ep[i_x])

    ax2.axvspan(ep_x, 5.6e-2, color=PHYS_PALETTE["emerald"], alpha=0.07, zorder=0)
    ax2.axvline(ep_x, color=PHYS_PALETTE["emerald"], ls=":", lw=0.85, alpha=0.75)
    ax2.text(ep_x * 0.90, 4.0e-1, r"$\epsilon_\times$", fontsize=7.0, color=PHYS_PALETTE["emerald"], ha="right")

    ax2.loglog(ep, st_t, "--", color=PHYS_PALETTE["crimson"], lw=1.55, label="Std (total)")
    ax2.loglog(ep, ce_t, "-", color=PHYS_PALETTE["cobalt"], lw=1.75, label="CECC (total)")
    ax2.loglog(ep, m18["std_coh"], ":", color=PHYS_PALETTE["crimson"], lw=1.2, alpha=0.85, label="Std (coh.)")
    ax2.loglog(ep, m18["cecc_coh"], "-.", color=PHYS_PALETTE["emerald"], lw=1.3, label="CECC (coh.)")
    ax2.loglog(ep[::14], st_t[::14], "o", color=PHYS_PALETTE["crimson"], ms=3.8, mec="white", mew=0.5)
    ax2.loglog(ep[::14], ce_t[::14], "s", color=PHYS_PALETTE["cobalt"], ms=3.8, mec="white", mew=0.5)

    i1 = int(np.argmin(np.abs(ep - 0.01)))
    coh_ratio_1e2 = m18["std_coh"][i1] / m18["cecc_coh"][i1]
    ax2.annotate(
        "", xy=(ep[i1], m18["cecc_coh"][i1] * 1.24), xytext=(ep[i1], m18["std_coh"][i1] * 0.82),
        arrowprops=dict(arrowstyle="<->", color=PHYS_PALETTE["emerald"], lw=1.35), zorder=5,
    )
    ax2.text(ep[i1] * 1.16, 3.0e-2,
             rf"\textbf{{{coh_ratio_1e2:.1f}$\times$}}" + "\ncoh.", fontsize=6.5,
             bbox=dict(boxstyle="square,pad=0.08", facecolor="#F4F8F6", edgecolor="none", alpha=0.90),
             color=PHYS_PALETTE["emerald"], ha="left", va="center", zorder=6)

    ax2.set_xlim(9e-4, 5.6e-2)
    ax2.set_ylim(5.5e-4, 9.5e-1)
    ax2.set_xlabel(r"Coherent error $\epsilon$ ($\epsilon_2\!=\!1.37\epsilon$)")
    ax2.set_ylabel(r"Diamond error ($L=18$)")
    polish_log_axis(ax2, "both")
    ax2.legend(loc="lower right", fontsize=6.3, handlelength=1.35)
    panel_lbl(ax2, "(b)", r"$L=18$ crossover")

    # Panel (c): Broken-Axis 6-Anyon [CNOT] 3D Pareto Marking ALL THREE Benchmark Words!
    gs_c = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_outer[0, 2], width_ratios=[0.66, 2.60], wspace=0.07)
    ax3l = fig.add_subplot(gs_c[0, 0])
    ax3r = fig.add_subplot(gs_c[0, 1], sharey=ax3l)
    ax_cb = fig.add_subplot(gs_outer[0, 3])
    pos_r = ax3r.get_position()
    ax_cb.set_position([pos_r.x1 + 0.012, pos_r.y0, 0.014, pos_r.height])

    all_pts = cnot["all_good_sample"]
    pf = cnot["pareto_frontier"]
    pf_sorted = sorted(pf, key=lambda p: (p["d_cnot"], p["omega1_fro"]))
    env, best_om = [], float("inf")
    for p in pf_sorted:
        if p["omega1_fro"] < best_om:
            env.append(p)
            best_om = p["omega1_fro"]

    norm_lk = LogNorm(vmin=1.8e-4, vmax=2.5e-2)
    for ax_sub in (ax3l, ax3r):
        ax_sub.scatter([p["d_cnot"] for p in all_pts], [p["omega1_fro"] for p in all_pts],
                       c="#DCE3EC", s=11, alpha=0.85, edgecolors="none", zorder=1)
        ax_sub.plot([p["d_cnot"] for p in env], [p["omega1_fro"] for p in env],
                    "-", color=PHYS_PALETTE["cobalt"], lw=1.15, alpha=0.72, zorder=2)
        sc_pf = ax_sub.scatter(
            [p["d_cnot"] for p in pf], [p["omega1_fro"] for p in pf],
            c=[max(p["leakage"], 1.8e-4) for p in pf],
            cmap="YlGnBu_r", norm=norm_lk, s=34, edgecolors="#1E293B", linewidths=0.45, zorder=3,
        )
        ax_sub.set_xscale("log")

    ax3l.set_xlim(2.6e-16, 2.2e-15)
    ax3l.set_xticks([1e-15])
    ax3l.set_xticklabels([r"$10^{-15}$"])
    ax3l.xaxis.set_minor_locator(LogLocator(base=10.0, subs=()))
    ax3l.xaxis.set_minor_formatter(NullFormatter())
    ax3l.spines["right"].set_visible(False)
    ax3l.tick_params(axis="y", which="both", right=False)
    ax3l.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax3l.set_ylim(9.45, 25.8)
    ax3l.set_ylabel(r"5D Magnus norm $\|\Omega_1\|_F$")

    ax3r.set_xlim(2.2e-6, 3.2e-1)
    ax3r.set_xticks([1e-5, 1e-4, 1e-3, 1e-2, 1e-1])
    polish_log_axis(ax3r, "x")
    ax3r.spines["left"].set_visible(False)
    ax3r.tick_params(axis="y", which="both", left=False, labelleft=False)

    d_brk = 0.019
    kw_b = dict(color=PHYS_PALETTE["charcoal"], lw=0.82, clip_on=False)
    ax3l.plot((1 - d_brk * 1.6, 1 + d_brk * 1.6), (-d_brk, +d_brk), transform=ax3l.transAxes, **kw_b)
    ax3l.plot((1 - d_brk * 1.6, 1 + d_brk * 1.6), (1 - d_brk, 1 + d_brk), transform=ax3l.transAxes, **kw_b)
    ax3r.plot((-d_brk * 0.45, +d_brk * 0.45), (-d_brk, +d_brk), transform=ax3r.transAxes, **kw_b)
    ax3r.plot((-d_brk * 0.45, +d_brk * 0.45), (1 - d_brk, 1 + d_brk), transform=ax3r.transAxes, **kw_b)

    # Annotate ALL 3 quantitative benchmark braids from Sec. 4.3!
    p_std = cnot["best_standard_cnot"]
    p_min_om = min(pf, key=lambda p: p["omega1_fro"])
    p_min_lk = min(pf, key=lambda p: p["leakage"])
    ax3r.annotate(
        rf"Std ($L\!=\!{p_std['length']}$)" + "\n" + rf"($\|\Omega_1\|_F\!=\!{p_std['omega1_fro']:.1f}$)",
        xy=(p_std["d_cnot"], p_std["omega1_fro"]), xytext=(18, -11), textcoords="offset points",
        fontsize=6.5, color=PHYS_PALETTE["crimson"], va="center",
        arrowprops=dict(arrowstyle="->", color=PHYS_PALETTE["crimson"], lw=0.85), zorder=6,
    )
    ax3r.annotate(
        rf"\textbf{{CECC}}" + "\n" + rf"($L\!=\!{p_min_om['length']}$, ${p_min_om['omega1_fro']:.1f}$)",
        xy=(p_min_om["d_cnot"], p_min_om["omega1_fro"]), xytext=(3.2e-2, 10.55),
        xycoords="data", textcoords="data",
        fontsize=6.0, color=PHYS_PALETTE["cobalt"], va="center", ha="center", linespacing=1.1,
        bbox=dict(boxstyle="square,pad=0.06", fc="white", ec="none", alpha=0.86),
        arrowprops=dict(arrowstyle="->", color=PHYS_PALETTE["cobalt"], lw=0.9), zorder=7,
    )
    ax3r.annotate(
        rf"\textbf{{Min-$\ell$}} ($L\!=\!{p_min_lk['length']}$)",
        xy=(p_min_lk["d_cnot"], p_min_lk["omega1_fro"]), xytext=(-94, 48), textcoords="offset points",
        fontsize=6.6, color=PHYS_PALETTE["emerald"], va="center",
        bbox=dict(boxstyle="square,pad=0.06", fc="white", ec="none", alpha=0.82),
        arrowprops=dict(arrowstyle="->", color=PHYS_PALETTE["emerald"], lw=0.9), zorder=6,
    )

    # Overlay exact Garside Equivalence Fiber Zero-Cost Rewriting vertical drop (Fedin & Morozov 2026)!
    rt = load_json("b4_liouville_benchmarks.json")
    gf_top = rt["garside_fiber_rewriting"]["top_fibers"][0]
    xd_g = gf_top["d_cnot"]
    y_hi_g, y_lo_g = gf_top["worst_omega1_fro"], gf_top["best_omega1_fro"]
    ax3r.scatter([xd_g], [y_hi_g], s=28, marker="o", facecolors="white", edgecolors=PHYS_PALETTE["plum"], lw=1.1, zorder=7)
    ax3r.scatter([xd_g], [y_lo_g], s=36, marker="*", color=PHYS_PALETTE["plum"], edgecolors="white", lw=0.45, zorder=8)
    ax3r.annotate(
        "", xy=(xd_g, y_lo_g + 0.28), xytext=(xd_g, y_hi_g - 0.28),
        arrowprops=dict(arrowstyle="->", color=PHYS_PALETTE["plum"], lw=1.55, shrinkA=0, shrinkB=0), zorder=7,
    )
    ax3r.text(1.7e-3, 10.62,
              r"\textbf{Garside} " + rf"${gf_top['fiber_max_to_min_ratio']:.2f}\times$" + "\n" + r"($\Delta U\!=\!\Delta L\!=\!0$)",
              ha="right", va="center", fontsize=6.3, color=PHYS_PALETTE["plum"], zorder=8,
              bbox=dict(boxstyle="square,pad=0.06", fc="white", ec="none", alpha=0.86),
              linespacing=1.1)
    ax3l.text(0.50, 0.94, "Exact", transform=ax3l.transAxes, ha="center", va="top", fontsize=6.5, color=PHYS_PALETTE["gray"])

    ax3l.set_title(r"\textbf{(c)}\;\;6-Anyon $[\mathrm{CNOT}]$", loc="left", pad=5.0, fontsize=8.8, color=PHYS_PALETTE["charcoal"])
    pos_l = ax3l.get_position()
    fig.text(0.5 * (pos_l.x0 + pos_r.x1), pos_l.y0 - 0.14, r"Makhlin distance $d_{[\mathrm{CNOT}]}$",
             ha="center", va="top", fontsize=8.5, color=PHYS_PALETTE["charcoal"])

    cb = fig.colorbar(sc_pf, cax=ax_cb)
    cb.set_label(r"Leakage $\ell$", fontsize=7.5)
    cb.ax.tick_params(labelsize=6.7, direction="in")

    save_fig(fig, "fig06_mitm_and_cnot_pareto")


# =============================================================================
# Figure 7 (7.05 x 4.70 in): 6-Panel 2x3 Ext-ARC, Mod-20 Trap, 6-Digit Reconciliation & 4n Scaling
# =============================================================================
def make_fig07() -> None:
    t4 = load_json("tier4_ext_arc.json")
    rt = load_json("b4_liouville_benchmarks.json")
    r2 = load_json("core_benchmarks.json")
    ps = t4["pure_sigma3_multi_cycle"]
    lv = rt["liouville_four_block"]
    mc100 = rt["multi_cycle_100_depolarizing"]
    m20 = r2["prop3_prop4_mod20_and_4n_global"]
    rec = r2["thm4_thm5_reconciliation_and_noisy_easy"]["multicycle_reconciliation"]

    fig = plt.figure(figsize=(FULL_WIDTH, 4.70))
    gs = gridspec.GridSpec(
        2, 3, figure=fig, left=0.075, right=0.985, bottom=0.09, top=0.93,
        height_ratios=[1.0, 1.02], width_ratios=[1.05, 0.96, 1.02], hspace=0.42, wspace=0.32,
    )

    # --- Panel (a): 25D Liouville 4-Block Theorem ---
    ax1 = fig.add_subplot(gs[0, 0])
    gkeys = ["bare", "P2", "P2xZ2", "P2xZ5"]
    cc_lc = [max(lv[k]["CC_to_LC"], 1e-19) for k in gkeys]
    cl_lc = [max(lv[k]["CL_to_LC"], 1e-19) for k in gkeys]
    x = np.arange(4)
    dx = 0.17
    floor_y = 1e-20
    ax1.axhspan(floor_y, 2.2e-16, color=PHYS_PALETTE["emerald"], alpha=0.07, zorder=0)
    ax1.axhline(2.2e-16, color=PHYS_PALETTE["gray"], ls=":", lw=0.80)
    ax1.vlines(x - dx, floor_y, cc_lc, color=PHYS_PALETTE["cobalt"], lw=1.9, zorder=2)
    ax1.scatter(x - dx, cc_lc, s=30, marker="o", color=PHYS_PALETTE["cobalt"], edgecolors="white", lw=0.6, label=r"$CC\!\to\!LC$", zorder=4)
    ax1.vlines(x + dx, floor_y, cl_lc, color=PHYS_PALETTE["crimson"], lw=1.9, zorder=2)
    ax1.scatter(x + dx, cl_lc, s=28, marker="D", color=PHYS_PALETTE["crimson"], edgecolors="white", lw=0.6, label=r"$CL\!\to\!LC$", zorder=4)
    ax1.annotate(r"$(-1)^2\!=\!+1$" + "\n" + rf"${cl_lc[2]*1e4:.2f}\!\times\!10^{{-4}}$",
                 xy=(2 + dx, cl_lc[2] * 0.5), xytext=(2.85, 3e-9), ha="center", va="center", fontsize=5.8,
                 color=PHYS_PALETTE["crimson"], arrowprops=dict(arrowstyle="->", color=PHYS_PALETTE["crimson"], lw=0.85), zorder=6)
    ax1.text(3.15, 5.5e-16, "float64", ha="center", va="bottom", fontsize=5.5, color=PHYS_PALETTE["gray"],
             bbox=dict(fc="white", ec="none", pad=0.4, alpha=0.90))
    ax1.set_yscale("log")
    ax1.set_ylim(floor_y, 600.0)
    ax1.set_xlim(-0.58, 3.62)
    ax1.set_xticks(x)
    ax1.set_xticklabels(["Bare", r"$\mathcal{P}_2$", r"$\mathcal{P}_2\!\times\!\mathbb{Z}_2$", r"$\mathcal{P}_2\!\times\!\mathbb{Z}_5$"], fontsize=6.4)
    ax1.set_ylabel(r"Liouville $\|\mathcal{S}_{ab}\|_F$", fontsize=7.8)
    polish_log_axis(ax1, "y")
    ax1.legend(loc="upper right", ncol=2, fontsize=5.6, handlelength=0.8, columnspacing=0.45)
    panel_lbl(ax1, "(a)", r"25D Liouville ($\mathbb{Z}_2$ vs.\ $\mathbb{Z}_5$)", pad=4)

    # --- Panel (b): Mod-20 (W,s) Unit Circle vs 24.72% Mod-10 Fixed-s Trap (Prop. 3) ---
    ax_u = fig.add_subplot(gs[0, 1])
    th_c = np.linspace(0, 2 * np.pi, 200)
    ax_u.plot(np.cos(th_c), np.sin(th_c), "-", color="#CBD5E1", lw=0.9, zorder=1)
    ax_u.axhline(0, color="#E2E8F0", lw=0.6, zorder=0)
    ax_u.axvline(0, color="#E2E8F0", lw=0.6, zorder=0)

    good_p = np.array(m20["good_mod20_4k_phases"])
    bad_p = np.array(m20["bad_mod10_phases"])
    bad_avg = np.mean(bad_p, axis=0)

    for px_g, py_g in good_p:
        ax_u.plot([0, px_g], [0, py_g], "-", color=PHYS_PALETTE["cobalt"], lw=1.05, alpha=0.55, zorder=2)
    ax_u.scatter(good_p[:, 0], good_p[:, 1], s=42, marker="*", color=PHYS_PALETTE["cobalt"], edgecolors="white", lw=0.4,
                 zorder=5, label=r"Mod-20 ($\Sigma\!=\!0$)")
    ax_u.scatter(bad_p[:, 0], bad_p[:, 1], s=26, marker="o", facecolors="none", edgecolors=PHYS_PALETTE["crimson"], lw=1.1,
                 zorder=4, label=r"Mod-10 fixed $s$")
    ax_u.annotate("", xy=(bad_avg[0], bad_avg[1]), xytext=(0, 0),
                  arrowprops=dict(arrowstyle="->", color=PHYS_PALETTE["crimson"], lw=1.55, mutation_scale=9, shrinkA=0, shrinkB=0), zorder=6)
    ax_u.text(bad_avg[0] + 0.08, bad_avg[1] - 0.19, r"\textbf{24.72\%}" + "\n" + r"residual", fontsize=6.0,
              color=PHYS_PALETTE["crimson"], ha="left", va="top", zorder=7,
              bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.80))

    ax_u.set_aspect("equal")
    ax_u.set_xlim(-1.44, 1.44)
    ax_u.set_ylim(-1.44, 1.44)
    ax_u.set_xticks([-1, 0, 1])
    ax_u.set_yticks([-1, 0, 1])
    ax_u.set_xlabel(r"$\mathrm{Re}\,\phi_{\mathrm{rel}}$", fontsize=7.8)
    ax_u.set_ylabel(r"$\mathrm{Im}\,\phi_{\mathrm{rel}}$", fontsize=7.8, labelpad=1.0)
    ax_u.legend(loc="lower left", fontsize=5.5, handlelength=0.9, borderaxespad=0.2)
    panel_lbl(ax_u, "(b)", r"Mod-20 $(W,s)$ vs.\ mod-10 trap", pad=4)

    # --- Panel (c): 4n-Anyon Global Z_5 Failure at n>=5 vs Block-Independent Z_5^n (Prop. 4) ---
    ax_4n = fig.add_subplot(gs[0, 2])
    rows_4n = m20["global_vs_independent_4n_rows"]
    ns_q = np.array([r["n_qubits"] for r in rows_4n])
    glob_surv = np.array([r["max_global_comp_leak_survival"] for r in rows_4n])

    ax_4n.bar(ns_q - 0.18, np.maximum(glob_surv, 0.015), width=0.34, color=PHYS_PALETTE["crimson"], alpha=0.85,
              edgecolor=PHYS_PALETTE["charcoal"], lw=0.45, label=r"Global $\mathbb{Z}_5$ ($w\!=\!5$ escape)")
    ax_4n.bar(ns_q + 0.18, np.full_like(ns_q, 0.015, dtype=float), width=0.34, color=PHYS_PALETTE["cobalt"], alpha=0.90,
              edgecolor=PHYS_PALETTE["charcoal"], lw=0.45, label=r"Local $\mathbb{Z}_5^{\otimes n}$ ($<\!10^{-15}$)")
    for n_v, g_v in zip(ns_q, glob_surv):
        lbl_t = r"\textbf{1.00}" if g_v > 0.5 else r"$0$"
        col_t = PHYS_PALETTE["crimson"] if g_v > 0.5 else PHYS_PALETTE["gray"]
        ax_4n.text(n_v - 0.18, g_v + 0.04, lbl_t, ha="center", va="bottom", fontsize=6.0, color=col_t)
    ax_4n.annotate(r"$w\!=\!5 \!\equiv\! 0$ (mod 5)" + "\n" + r"fails at $n\!\ge\!5$",
                   xy=(5 - 0.18, 0.85), xytext=(2.15, 0.66), fontsize=5.9, color=PHYS_PALETTE["crimson"],
                   arrowprops=dict(arrowstyle="->", color=PHYS_PALETTE["crimson"], lw=0.85))
    ax_4n.set_xticks(ns_q)
    ax_4n.set_xticklabels([rf"${n}$" + "\n" + rf"(${4*n}$a)" for n in ns_q], fontsize=6.2)
    ax_4n.set_ylim(0, 1.26)
    ax_4n.set_yticks([0.0, 0.5, 1.0])
    ax_4n.set_xlabel(r"Logical qubits $n$ ($4n$ anyons)", fontsize=7.8)
    ax_4n.set_ylabel(r"Max $V_C\!\leftrightarrow\!V_L$ survival", fontsize=7.8)
    ax_4n.legend(loc="upper left", fontsize=5.5, handlelength=0.95, borderaxespad=0.2)
    panel_lbl(ax_4n, "(c)", r"$4n$-anyon $\mathbb{Z}_5$ vs.\ $\mathbb{Z}_5^{\otimes n}$", pad=4)

    # --- Panel (d): Exact 6-Digit Multi-Cycle Channel Reconciliation (M=1..20) ---
    ax_rec = fig.add_subplot(gs[1, 0])
    m_arr = np.array([r["M"] for r in rec])
    ax_rec.plot(m_arr, [r["bare_D_diamond"] for r in rec], "--o", color=PHYS_PALETTE["crimson"], lw=1.40, ms=3.4, mec="white", mew=0.45, label="Bare")
    ax_rec.plot(m_arr, [r["p2_D_diamond"] for r in rec], "-.^", color=PHYS_PALETTE["gray"], lw=1.30, ms=3.4, mec="white", mew=0.45, label=r"$\mathcal{P}_2$-RC")
    m_fine = np.linspace(1, 20, 80)
    p_e1 = rec[0]["ext_1_minus_Fe"]
    ax_rec.plot(m_fine, 1.0 - (1.0 - p_e1) ** m_fine, "-", color=PHYS_PALETTE["emerald"], lw=1.55, label=r"$1\!-\!(1\!-\!p_1)^M$")
    ax_rec.plot(m_arr, [r["ext_D_diamond"] for r in rec], "s", color=PHYS_PALETTE["cobalt"], ms=3.8, mec="white", mew=0.5, zorder=5,
                label=r"Ext-ARC SDP ($1\!-\!F_e$)")
    ax_rec.text(13.8, 0.27, r"$D_\diamond \!=\! 1\!-\!F_e \!=\! \tfrac{5}{4}r_{\mathrm{comp}}\!-\!\tfrac{1}{4}L_1$" + "\n" + r"($\Delta \le 10^{-10}$, $M\!=\!1$--$20$)",
                fontsize=5.5, color=PHYS_PALETTE["cobalt"], ha="center", va="center",
                bbox=dict(boxstyle="square,pad=0.14", fc="white", ec="#CBD5E1", lw=0.4, alpha=0.94))
    ax_rec.set_xlabel(r"Circuit depth $M$ (cycles, $\eta\!=\!0.05$)", fontsize=7.8)
    ax_rec.set_ylabel(r"Diamond distance $D_\diamond = \mathrm{err}_L/2$", fontsize=7.8)
    ax_rec.set_xlim(0.5, 20.8)
    ax_rec.set_ylim(-0.03, 1.05)
    ax_rec.xaxis.set_minor_locator(AutoMinorLocator(2))
    ax_rec.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax_rec.legend(loc="upper left", fontsize=5.5, handlelength=1.15, borderaxespad=0.2)
    panel_lbl(ax_rec, "(d)", r"6-digit channel reconciliation", pad=4)

    # --- Panel (e): Depth M<=100 Zero-Overhead Writhe vs Explicit 14.4-Braid Twist ---
    ax2 = fig.add_subplot(gs[1, 1])
    sdp_m = np.array(mc100["sdp_cycles"])
    cv100 = mc100["curves"]
    ax2.plot(sdp_m, cv100["bare"]["err_L_sdp"], "--o", color=PHYS_PALETTE["crimson"], lw=1.35, ms=3.3, mec="white", mew=0.45, label="Bare")
    ax2.plot(sdp_m, cv100["pauli_rc"]["err_L_sdp"], "-.^", color=PHYS_PALETTE["gray"], lw=1.25, ms=3.2, mec="white", mew=0.45, label=r"$\mathcal{P}_2$-RC")
    ax2.plot(sdp_m, cv100["explicit_twist_ext_arc"]["err_L_sdp"], ":D", color=PHYS_PALETTE["ochre"], lw=1.45, ms=3.2, mec="white", mew=0.45, label="Twist (14.4)")
    ax2.plot(sdp_m, cv100["writhe_zero_ext_arc"]["err_L_sdp"], "-s", color=PHYS_PALETTE["cobalt"], lw=1.70, ms=3.6, mec="white", mew=0.5, label="Writhe (0)")
    i50 = list(sdp_m).index(50)
    y_exp50 = cv100["explicit_twist_ext_arc"]["err_L_sdp"][i50]
    y_wr50 = cv100["writhe_zero_ext_arc"]["err_L_sdp"][i50]
    ax2.annotate("", xy=(50, y_wr50 + 0.05), xytext=(50, y_exp50 - 0.05),
                 arrowprops=dict(arrowstyle="<->", color=PHYS_PALETTE["emerald"], lw=1.3), zorder=5)
    ax2.text(44, 1.18, rf"\textbf{{{y_exp50/y_wr50:.2f}$\times$}}", ha="right", va="center", fontsize=6.4, color=PHYS_PALETTE["emerald"])
    ax2.set_xlabel(r"Depth $M$ ($p_{\mathrm{dep}}\!=\!10^{-3}$)", fontsize=7.8)
    ax2.set_ylabel(r"Composable $\mathrm{err}_L$ (SDP)", fontsize=7.8)
    ax2.set_xlim(0, 105)
    ax2.set_ylim(-0.22, 2.22)
    ax2.xaxis.set_minor_locator(AutoMinorLocator(2))
    ax2.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax2.legend(loc="lower right", ncol=1, fontsize=4.9, handlelength=0.95, labelspacing=0.12,
               handletextpad=0.35, borderpad=0.15, borderaxespad=0.18,
               frameon=True, facecolor="white", framealpha=0.94, edgecolor="none")
    panel_lbl(ax2, "(e)", r"$M\!\le\!100$: writhe vs.\ twist", pad=4)

    # --- Panel (f): 30-Cycle Coherent Rabi vs. Exact Wood-Gambetta Markov DLM ---
    ax3 = fig.add_subplot(gs[1, 2])
    cyc = ps["cycles"]
    spp = ps["states"]["state_plusplus"]
    s11 = ps["states"]["state_11"]
    smx = ps["states"]["state_mixed_comp"]
    ax3.plot(cyc, s11["bare"]["leakage_pop"], "--", color=PHYS_PALETTE["crimson"], lw=1.45, label=r"Bare ($|11\rangle$)")
    ax3.plot(cyc, smx["bare"]["leakage_pop"], ":", color=PHYS_PALETTE["ochre"], lw=1.45, label=r"Bare ($\Pi_C/4$)")
    ax3.plot(cyc, spp["pauli_rc"]["leakage_pop"], "-.", color=PHYS_PALETTE["gray"], lw=1.25, label=r"$\mathcal{P}_2$-RC")
    ax3.plot(cyc, s11["ext_arc"]["leakage_pop"], "-", color=PHYS_PALETTE["cobalt"], lw=1.70, label="Ext-ARC")
    L1 = float(s11["ext_arc"]["leakage_pop"][0])
    L2 = 4.0 * L1
    cyc_arr = np.array(cyc, dtype=float)
    dlm_exact = (L1 / (L1 + L2)) * (1.0 - (1.0 - L1 - L2) ** cyc_arr)
    ax3.plot(cyc_arr[::5], dlm_exact[::5], "o", mfc="white", mec=PHYS_PALETTE["emerald"], ms=3.8, mew=0.9, zorder=5, label="DLM theory")
    r_lk = s11["bare"]["leakage_pop"][19] / s11["ext_arc"]["leakage_pop"][19]
    ax3.annotate("", xy=(20, s11["ext_arc"]["leakage_pop"][19] + 0.015), xytext=(20, s11["bare"]["leakage_pop"][19] - 0.015),
                 arrowprops=dict(arrowstyle="<->", color=PHYS_PALETTE["emerald"], lw=1.3))
    ax3.text(21.0, 0.115, rf"\textbf{{{r_lk:.1f}$\times$}}", fontsize=6.5, color=PHYS_PALETTE["emerald"], ha="left", va="center")
    ax3.set_xlabel(r"Circuit depth $M$ (cycles)", fontsize=7.8)
    ax3.set_ylabel(r"Leakage $\mathrm{Tr}(\Pi_L \rho)$", fontsize=7.8)
    ax3.set_xlim(1, 30)
    ax3.set_ylim(-0.01, 0.38)
    ax3.xaxis.set_minor_locator(AutoMinorLocator(2))
    ax3.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax3.legend(loc="upper left", fontsize=5.4, handlelength=1.1, borderaxespad=0.2)
    panel_lbl(ax3, "(f)", r"Coherent vs.\ DLM leakage", pad=4)

    save_fig(fig, "fig07_ext_arc_6anyon")


# =============================================================================
# Figure 8 (7.05 x 4.45 in): 2x2 Hybrid Scaling, Thm. 5, Noisy Easy-Layer Synergy & 32x32 Phase Map
# =============================================================================
def make_fig08() -> None:
    dense = load_json("dense_viz_cache.json")
    t4 = load_json("tier4_ext_arc.json")
    r2 = load_json("core_benchmarks.json")
    hyb30 = dense["hybrid_30_dense"]
    th5d = dense["th5_dense"]
    pd32 = dense["phase_diagram_32x32"]
    ne_rec = r2["thm4_thm5_reconciliation_and_noisy_easy"]

    fig = plt.figure(figsize=(FULL_WIDTH, 4.48))
    gs = gridspec.GridSpec(
        2, 2, figure=fig, left=0.085, right=0.96, bottom=0.09, top=0.94,
        width_ratios=[1.0, 1.08], hspace=0.38, wspace=0.30,
    )

    # Panel (a): 30-cycle Hybrid Watrous SDP curves
    ax1 = fig.add_subplot(gs[0, 0])
    cy = np.array(hyb30["cycles"])
    ax1.semilogy(cy, hyb30["bare"], "--", color=PHYS_PALETTE["crimson"], lw=1.50, label="Bare")
    ax1.semilogy(cy, hyb30["cecc_only"], ":", color=PHYS_PALETTE["emerald"], lw=1.50, label="CECC only")
    ax1.semilogy(cy, hyb30["ext_arc"], "-.", color=PHYS_PALETTE["gray"], lw=1.30, label="Ext-ARC")
    ax1.semilogy(cy, hyb30["hybrid"], "-", color=PHYS_PALETTE["cobalt"], lw=1.75, label="Hybrid (noisy)")
    idx_m = [0, 4, 9, 14, 19, 24, 29]
    ax1.semilogy(cy[idx_m], np.array(hyb30["bare"])[idx_m], "o", color=PHYS_PALETTE["crimson"], ms=3.5, mec="white", mew=0.5)
    ax1.semilogy(cy[idx_m], np.array(hyb30["cecc_only"])[idx_m], "D", color=PHYS_PALETTE["emerald"], ms=3.3, mec="white", mew=0.5)
    ax1.semilogy(cy[idx_m], np.array(hyb30["ext_arc"])[idx_m], "^", color=PHYS_PALETTE["gray"], ms=3.4, mec="white", mew=0.5)
    ax1.semilogy(cy[idx_m], np.array(hyb30["hybrid"])[idx_m], "s", color=PHYS_PALETTE["cobalt"], ms=3.6, mec="white", mew=0.5)

    b20, h20 = hyb30["bare"][19], hyb30["hybrid"][19]
    ax1.annotate("", xy=(20, h20 * 1.32), xytext=(20, b20 * 0.74),
                 arrowprops=dict(arrowstyle="<->", color=PHYS_PALETTE["emerald"], lw=1.35), zorder=5)
    ax1.text(21.2, 0.56, rf"\textbf{{{b20/h20:.1f}$\times$}}", fontsize=7.0, color=PHYS_PALETTE["emerald"], va="center")
    ax1.set_xlabel(r"Circuit depth $M$ (cycles)", fontsize=7.9)
    ax1.set_ylabel(r"Composable error $\mathrm{err}_L$ (SDP)", fontsize=7.9)
    ax1.set_xlim(1, 30.8)
    ax1.xaxis.set_minor_locator(AutoMinorLocator(2))
    polish_log_axis(ax1, "y")
    ax1.legend(loc="lower right", ncol=2, fontsize=5.9, handlelength=1.25, columnspacing=0.6)
    panel_lbl(ax1, "(a)", "Hybrid depth scaling", pad=4)

    # Panel (b): Theorem 5(b) Imperfect-Twirling Perturbation Bound
    ax2 = fig.add_subplot(gs[0, 1])
    etw = np.array([r["eps_tw"] for r in th5d])
    e_imp = np.array([r["err_L_imp"] for r in th5d])
    e_bnd = np.array([r["bound"] for r in th5d])
    e_id = th5d[0]["err_L_ideal"]
    th5_ref = [r for r in t4["imperfect_twirl_theorem5"] if r["eps_tw"] > 0]

    ax2.fill_between(etw, e_imp, e_bnd, color=PHYS_PALETTE["ochre"], alpha=0.11, zorder=1)
    ax2.loglog(etw, e_bnd, "--", color=PHYS_PALETTE["ochre"], lw=1.50, label="Thm.~5(2) bound")
    ax2.loglog(etw, e_imp, "-", color=PHYS_PALETTE["cobalt"], lw=1.70, label="Exact SDP")
    ax2.loglog([r["eps_tw"] for r in th5_ref], [r["err_L_imperfect_sdp"] for r in th5_ref], "o",
               color=PHYS_PALETTE["cobalt"], mfc="white", mec=PHYS_PALETTE["cobalt"], ms=4.2, mew=0.9, zorder=4)
    ax2.axhline(e_id, color=PHYS_PALETTE["gray"], ls=":", lw=1.0, label="Ideal twirl")
    ax2.set_xlabel(r"Explicit twist coherent error $\epsilon_{\mathrm{tw}}$", fontsize=7.9)
    ax2.set_ylabel(r"1-cycle $\mathrm{err}_L$ (SDP)", fontsize=7.9)
    polish_log_axis(ax2, "both")
    ax2.legend(loc="upper left", fontsize=6.1, handlelength=1.35)
    panel_lbl(ax2, "(b)", "Full-diamond imperfect-twist bound", pad=4)

    # Panel (c): Wallman-Emerson Noisy Easy-Layer Threshold & CECC Feedback Synergy
    ax_ne = fig.add_subplot(gs[1, 0])
    ner = ne_rec["noisy_easy_layer_sweep"]
    eps_e = np.array([r["eps_easy"] for r in ner])
    d_bd = np.array([r["D_diamond_block_diag"] for r in ner])
    p2_base = ne_rec["baselines_M1"]["p2_D_diamond"]
    eta_sq = ne_rec["eta_hard"] ** 2  # 0.0025

    ax_ne.axvspan(0.0, eta_sq, color=PHYS_PALETTE["cobalt"], alpha=0.10, zorder=0)
    ax_ne.axvline(eta_sq, color=PHYS_PALETTE["cobalt"], ls=":", lw=1.0)
    ax_ne.axhline(p2_base, color=PHYS_PALETTE["crimson"], ls="--", lw=1.30, label=rf"$\mathcal{{P}}_2$-RC ($D_\diamond\!=\!{p2_base:.4f}$)")
    ax_ne.plot(eps_e, d_bd, "s-", color=PHYS_PALETTE["cobalt"], lw=1.70, ms=4.0, mec="white", mew=0.5,
               label=r"Noisy-easy Ext-ARC (block-diag.)")
    ax_ne.text(eta_sq * 1.25, 0.0056,
               r"CECC easy-" + "\n" + r"layer zone" + "\n" + r"($\varepsilon_{\mathrm{easy}}\!\lesssim\!\eta_{\mathrm{hard}}^2$)",
               fontsize=5.8, color=PHYS_PALETTE["cobalt"], ha="left", va="center", linespacing=1.15)

    # Compact inset positioned cleanly in the open mid-right band clear of all curves & text!
    ax_in = inset_axes(ax_ne, width="34%", height="34%", loc="center right",
                       bbox_to_anchor=(0.02, 0.14, 0.96, 0.78), bbox_transform=ax_ne.transAxes)
    nz = [r for r in ner if r["eps_easy"] > 0]
    ep_nz = np.array([r["eps_easy"] for r in nz])
    ax_in.loglog(ep_nz, [r["coh_CL_generic_leak"] for r in nz], "--o", color=PHYS_PALETTE["crimson"], lw=1.15, ms=2.4, label="Leak")
    ax_in.loglog(ep_nz, [r["coh_CL_block_diag"] for r in nz], "-s", color=PHYS_PALETTE["emerald"], lw=1.25, ms=2.4, label="Blk-d.")
    ax_in.text(0.06, 0.89, r"\textbf{5.0$\times$} lower", transform=ax_in.transAxes, fontsize=5.7, color=PHYS_PALETTE["emerald"], va="top")
    ax_in.set_xlabel(r"$\varepsilon_{\mathrm{easy}}$", fontsize=5.8, labelpad=0.6)
    ax_in.set_ylabel(r"$\mathrm{coh}_{CL}$", fontsize=5.8, labelpad=0.6)
    ax_in.tick_params(labelsize=5.5, length=1.8, pad=1.0)
    ax_in.patch.set_alpha(0.95)

    ax_ne.set_xlim(-0.0008, 0.0315)
    ax_ne.set_ylim(0.0020, 0.0092)
    ax_ne.xaxis.set_minor_locator(AutoMinorLocator(2))
    ax_ne.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax_ne.set_xlabel(r"Frame-dependent easy-layer error $\varepsilon_{\mathrm{easy}}$", fontsize=7.9)
    ax_ne.set_ylabel(r"1-cycle $D_\diamond = \mathrm{err}_L/2$", fontsize=7.9)
    ax_ne.legend(loc="upper right", fontsize=5.8, handlelength=1.25, borderaxespad=0.25)
    panel_lbl(ax_ne, "(c)", r"Noisy easy-layer synergy (Thm.~5)", pad=4)

    # Panel (d): 32x32->160x160 Smooth Phase Map WITH Real SC & Ion Hardware Operating Points!
    ax3 = fig.add_subplot(gs[1, 1])
    eps_g, p_g = np.array(pd32["eps_grid"]), np.array(pd32["p_grid"])
    gain_32 = np.array(pd32["gain_hybrid"])

    log_e, log_p = np.log10(eps_g), np.log10(p_g)
    spline = RectBivariateSpline(log_p, log_e, np.log10(np.maximum(gain_32, 0.1)), kx=3, ky=3)
    log_e_f, log_p_f = np.linspace(log_e[0], log_e[-1], 160), np.linspace(log_p[0], log_p[-1], 160)
    gain_fine = 10.0 ** spline(log_p_f, log_e_f)
    X_f, Y_f = np.meshgrid(10.0 ** log_e_f, 10.0 ** log_p_f)

    vmax_c = max(185.0, float(gain_fine.max()))
    pcm = ax3.pcolormesh(X_f, Y_f, gain_fine, shading="gouraud", cmap="YlGnBu_r",
                         norm=LogNorm(vmin=0.25, vmax=vmax_c), rasterized=True)
    cs1 = ax3.contour(X_f, Y_f, gain_fine, levels=[1.0], colors=["white"], linewidths=[1.60], linestyles=["-"])
    cs2 = ax3.contour(X_f, Y_f, gain_fine, levels=[5.0, 20.0, 50.0, 100.0],
                      colors=["#FFFFFF", "#1E293B", "#1E293B", "#1E293B"],
                      linewidths=[0.85, 0.80, 0.80, 0.85], linestyles=["--", "--", "-.", ":"])
    ax3.clabel(cs1, fmt={1.0: r"$1\!\times$"}, fontsize=6.6, inline=True, manual=[(8.5e-3, 1.8e-3)])
    ax3.clabel(cs2, fmt={5.0: r"$5\!\times$", 20.0: r"$20\!\times$", 50.0: r"$50\!\times$", 100.0: r"$100\!\times$"},
               fontsize=6.2, inline=True,
               manual=[(7.2e-3, 2.8e-4), (1.8e-2, 2.0e-4), (1.3e-2, 5.2e-5), (1.3e-2, 2.5e-5)])

    # Exact calibrated hardware operating points matching digital_hardware.py & Appendix D!
    ax3.scatter([0.04], [5e-3], marker="D", s=32, color=PHYS_PALETTE["ochre"], edgecolors="white", lw=0.80, zorder=6)
    ax3.text(0.04 * 1.15, 5e-3 * 1.15, "SC", fontsize=6.3, color="white", ha="left", va="bottom", zorder=7,
             bbox=dict(boxstyle="square,pad=0.06", fc="#1E293B", ec="none", alpha=0.55))
    ax3.scatter([0.03], [1e-3], marker="o", s=34, color=PHYS_PALETTE["cobalt"], edgecolors="white", lw=0.80, zorder=6)
    ax3.text(0.03 * 1.18, 1e-3 * 0.92, "Ion", fontsize=6.3, color="white", ha="left", va="top", zorder=7,
             bbox=dict(boxstyle="square,pad=0.06", fc="#1E293B", ec="none", alpha=0.62))

    max_idx = np.unravel_index(np.argmax(gain_32), gain_32.shape)
    ep_pk, pp_pk = float(eps_g[max_idx[1]]), max(float(p_g[max_idx[0]]), 1.15e-5)
    ax3.scatter([ep_pk], [pp_pk], marker="*", s=68, color=PHYS_PALETTE["crimson"],
                edgecolors="white", lw=0.65, zorder=6, clip_on=False)
    ax3.annotate(rf"\textbf{{Peak {gain_32.max():.0f}$\times$}}",
                 xy=(ep_pk * 0.90, pp_pk * 1.06), xytext=(2.8e-3, 1.55e-5),
                 ha="center", va="bottom", fontsize=6.3, color=PHYS_PALETTE["charcoal"],
                 bbox=dict(boxstyle="square,pad=0.14", fc="white", ec="#CBD5E1", lw=0.45, alpha=0.92),
                 arrowprops=dict(arrowstyle="->", color=PHYS_PALETTE["crimson"], lw=0.9, connectionstyle="arc3,rad=0.12"),
                 zorder=7)

    ax3.set_xscale("log")
    ax3.set_yscale("log")
    polish_log_axis(ax3, "both")
    ax3.set_xlabel(r"Coherent error $\epsilon_{\mathrm{coh}}$", fontsize=7.9)
    ax3.set_ylabel(r"Incoherent $p_{\mathrm{incoh}}$", fontsize=7.9)
    cb = fig.colorbar(pcm, ax=ax3, pad=0.02, aspect=18)
    cb.set_label("Hybrid SDP gain", fontsize=7.1)
    cb.ax.tick_params(labelsize=6.3, direction="in")
    panel_lbl(ax3, "(d)", r"2D SDP phase map ($32\!\times\!32$)", pad=4)

    save_fig(fig, "fig08_hybrid_and_phase_diagram")


# =============================================================================
# Figure 9 (7.05 x 4.68 in): 6-Panel Real Finite-Size Kitaev Model I vs. Model II
#   & Proposition 5 (Moving-Frame Z_2={I,Z}) + 4D Parity ULE Phase Map!
#   Top Row:
#     (a) 9-site (18-Majorana) two-chain + central-ancilla Kitaev Y-junction schematic
#     (b) Model I vs Model II single-step BdG tomography w_eff(B_2^{+/-1}) (b/a = 1.685)
#     (c) Model II real finite-size Z-gate scaling (slope 0.999 -> 1.951, 83.9x at mu=0.10!)
#   Bottom Row:
#     (d) 50-sample random on-site disorder (sigma_mu=0.25): 27.7x Intr-Z vs 0.49x Naive-X
#     (e) U-shaped T_b golden operating window (diabatic bulk leakage vs splitting)
#     (f) 4D parity-sector Nathan-Rudner ULE (2021 Erratum) 2D Pareto net-gain phase map
# =============================================================================
def make_fig09() -> None:
    ga = load_json("extended_benchmarks.json")
    r2 = load_json("core_benchmarks.json")
    bdg = r2["sec6_kitaev_9site_model1_vs_model2"]

    fig = plt.figure(figsize=(FULL_WIDTH, 4.70))
    gs_top = gridspec.GridSpec(
        1, 3, figure=fig, left=0.04, right=0.98, bottom=0.59, top=0.92,
        width_ratios=[0.96, 1.04, 1.04], wspace=0.33,
    )
    gs_bot = gridspec.GridSpec(
        1, 3, figure=fig, left=0.075, right=0.95, bottom=0.09, top=0.46,
        width_ratios=[1.02, 0.98, 1.12], wspace=0.31,
    )

    # --- Panel (a): 9-Site Two-Chain + Central-Ancilla Kitaev Y-Junction ---
    ax_dev = fig.add_subplot(gs_top[0, 0])
    ax_dev.set_xlim(-1.42, 1.42)
    ax_dev.set_ylim(-1.14, 0.96)
    ax_dev.axis("off")

    arm_coords = [
        np.column_stack([np.linspace(-1.14, -0.26, 4), np.linspace(0.56, 0.16, 4)]),
        np.column_stack([np.linspace(1.14, 0.26, 4), np.linspace(0.56, 0.16, 4)]),
    ]
    for pts in arm_coords:
        ax_dev.plot(pts[:, 0], pts[:, 1], "-", color=PHYS_PALETTE["cobalt"], lw=6.0, alpha=0.14, solid_capstyle="round", zorder=1)
        ax_dev.plot(pts[:, 0], pts[:, 1], "-", color=PHYS_PALETTE["cobalt"], lw=1.30, zorder=2)
        ax_dev.scatter(pts[:, 0], pts[:, 1], s=16, color="white", edgecolors=PHYS_PALETTE["cobalt"], lw=0.82, zorder=3)
    # Central ancilla site (gamma_A, gamma_B)
    anc_pts = np.array([[0.0, -0.18], [0.0, -0.82]])
    ax_dev.plot(anc_pts[:, 0], anc_pts[:, 1], "-", color=PHYS_PALETTE["emerald"], lw=6.0, alpha=0.16, solid_capstyle="round", zorder=1)
    ax_dev.plot(anc_pts[:, 0], anc_pts[:, 1], "-", color=PHYS_PALETTE["emerald"], lw=1.35, zorder=2)

    jpts = [arm_coords[0][-1], arm_coords[1][-1], anc_pts[0]]
    for p1, p2, col_j in ((jpts[0], jpts[2], PHYS_PALETTE["ochre"]), (jpts[1], jpts[2], PHYS_PALETTE["cobalt"]), (jpts[0], jpts[1], PHYS_PALETTE["crimson"])):
        ax_dev.plot([p1[0], p2[0]], [p1[1], p2[1]], "--", color=col_j, lw=0.95, zorder=1.5)

    for pt, lbl, ofs in (
        (arm_coords[0][0], r"$\gamma_1$", (-0.22, 0.08)),
        (arm_coords[0][-1], r"$\gamma_2$", (-0.28, -0.22)),
        (arm_coords[1][-1], r"$\gamma_3$", (0.28, -0.22)),
        (arm_coords[1][0], r"$\gamma_4$", (0.22, 0.08)),
        (anc_pts[0], r"$\gamma_A$", (0.30, -0.02)),
        (anc_pts[1], r"$\gamma_B$", (0.30, -0.02)),
    ):
        ax_dev.scatter([pt[0]], [pt[1]], s=60, color=PHYS_PALETTE["crimson"], alpha=0.18, edgecolors="none", zorder=3.5)
        ax_dev.scatter([pt[0]], [pt[1]], s=20, color=PHYS_PALETTE["crimson"], edgecolors="white", lw=0.55, zorder=4)
        ax_dev.text(pt[0] + ofs[0], pt[1] + ofs[1], lbl, fontsize=6.6, ha="center", va="center", color=PHYS_PALETTE["charcoal"])

    ax_dev.text(-0.62, 0.74, r"$E_L\!\propto\!(\mu_L/2t)^4$", fontsize=6.3, color=PHYS_PALETTE["cobalt"], ha="center")
    ax_dev.text(0.62, 0.74, r"$E_R\!\propto\!(\mu_R/2t)^4$", fontsize=6.3, color=PHYS_PALETTE["cobalt"], ha="center")
    ax_dev.text(-0.88, -0.64, r"9-site BdG:" + "\n" + r"$C^2$ quintic" + "\n" + r"($\mu_R\!=\!1.37\mu_L$)",
                fontsize=6.3, color=PHYS_PALETTE["charcoal"], ha="center", va="center")
    ax_dev.set_title(r"\textbf{(a)}\;\;Kitaev Y-junction ($9$-site)", loc="left", pad=4.5, fontsize=8.3, color=PHYS_PALETTE["charcoal"])

    # --- Panel (b): Model I vs Model II Single-Step BdG Tomography w_eff(B_2^{+/-1}) ---
    ax_tm = fig.add_subplot(gs_top[0, 1])
    t1 = bdg["model1_active_bell"]["tomography"]
    t2 = bdg["model2_tomography_mu020"]["tomography"]
    # Compare |w_x|, |w_y|, |w_z| (normalized by max) for Model I B_2^+ vs Model II B_2^+, B_2^-
    w_m1 = np.abs(t1["2"]["w_eff"])
    w_m2p = np.abs(t2["2"]["w_eff"])
    w_m2m = np.abs(t2["-2"]["w_eff"])
    w_m1_n = w_m1 / np.linalg.norm(w_m1)
    w_m2p_n = w_m2p / np.linalg.norm(w_m2p)
    w_m2m_n = w_m2m / np.linalg.norm(w_m2m)

    idx_ax = np.arange(3)
    bw = 0.25
    ax_tm.bar(idx_ax - bw, w_m1_n, width=bw, color=PHYS_PALETTE["gray"], alpha=0.82, edgecolor=PHYS_PALETTE["charcoal"], lw=0.4,
              label=r"Model I $B_2^+$ (bell)")
    ax_tm.bar(idx_ax, w_m2p_n, width=bw, color=PHYS_PALETTE["cobalt"], alpha=0.90, edgecolor=PHYS_PALETTE["charcoal"], lw=0.4,
              label=r"Model II $B_2^+$ ($-a,-b$)")
    ax_tm.bar(idx_ax + bw, w_m2m_n, width=bw, color=PHYS_PALETTE["crimson"], alpha=0.86, edgecolor=PHYS_PALETTE["charcoal"], lw=0.4,
              label=r"Model II $B_2^-$ ($+b,-a$)")
    ba = bdg["model2_tomography_mu020"]["moving_frame_b_over_a"]
    ax_tm.text(0.04, 0.96, rf"$b/a = {ba:.3f}$" + "\n" + r"($y$--$z$ mix)",
               transform=ax_tm.transAxes, fontsize=6.0, color=PHYS_PALETTE["cobalt"], ha="left", va="top",
               bbox=dict(boxstyle="square,pad=0.14", fc="white", ec="#CBD5E1", lw=0.4, alpha=0.92))
    ax_tm.set_xticks(idx_ax)
    ax_tm.set_xticklabels([r"$|w_x|$", r"$|w_y|$", r"$|w_z|$"], fontsize=7.4)
    ax_tm.set_ylim(0, 1.56)
    ax_tm.set_yticks([0.0, 0.5, 1.0])
    ax_tm.set_ylabel(r"Norm.\ $|\mathbf{w}_{\mathrm{eff}}(B_2^{\pm 1})|$", fontsize=7.8)
    ax_tm.legend(loc="upper right", fontsize=5.6, handlelength=0.95, borderaxespad=0.2)
    ax_tm.set_title(r"\textbf{(b)}\;\;Model I vs.\ II tomography", loc="left", pad=4.5, fontsize=8.3, color=PHYS_PALETTE["charcoal"])

    # --- Panel (c): Model II Real Finite-Size Z-Gate Scaling (ZERO Artificial Envelope!) ---
    ax_sc = fig.add_subplot(gs_top[0, 2])
    mrows = bdg["model2_mu_scaling"]
    es_arr = np.array([r["E_split_sum"] for r in mrows])
    bz_arr = np.array([r["bare_Z_D"] for r in mrows])
    nz_arr = np.array([r["naive_active_Z_D"] for r in mrows])
    iz_arr = np.array([r["intrinsic_Z_D"] for r in mrows])
    sl = bdg["model2_slopes"]

    ax_sc.axhspan(1e-5, 3.0e-5, color=PHYS_PALETTE["gray"], alpha=0.14, zorder=0)
    ax_sc.text(es_arr[-1] * 0.95, 1.25e-5, "Diabatic floor", fontsize=5.5, color=PHYS_PALETTE["gray"], ha="right", va="bottom")
    ax_sc.loglog(es_arr, bz_arr, "--o", color=PHYS_PALETTE["crimson"], lw=1.45, ms=3.4, mec="white", mew=0.45,
                 label=rf"Bare $Z$ (slope ${sl['bare_Z_slope']:.2f}$)")
    ax_sc.loglog(es_arr, nz_arr, "-.^", color=PHYS_PALETTE["gray"], lw=1.25, ms=3.3, mec="white", mew=0.45,
                 label=rf"Naive $Z$ (${sl['naive_active_Z_slope']:.2f}$)")
    ax_sc.loglog(es_arr, iz_arr, "-s", color=PHYS_PALETTE["cobalt"], lw=1.75, ms=3.7, mec="white", mew=0.5,
                 label=rf"Intr.\ $Z$ (\textbf{{{sl['intrinsic_Z_slope']:.2f}}})")
    # Overlay Hahn-echo benchmark at mu=0.10 (identical total duration 8*T_b -> 6.3x vs 84.3x!)
    xt0 = next(r for r in bdg["model2_hahn_echo_and_crosstalk_mu010"] if abs(r["kappa_xtalk"]) < 1e-9)
    i10 = 2  # mu = 0.10
    ax_sc.loglog([es_arr[i10]], [xt0["hahn_echo_Z_D"]], "D", mfc="white", mec=PHYS_PALETTE["ochre"], ms=4.6, mew=1.15, zorder=6,
                 label=rf"Hahn echo (${xt0['gain_hahn_echo']:.1f}\times$)")
    ax_sc.annotate("", xy=(es_arr[i10] * 1.18, iz_arr[i10] * 1.45), xytext=(es_arr[i10] * 1.18, bz_arr[i10] * 0.74),
                   arrowprops=dict(arrowstyle="<->", color=PHYS_PALETTE["emerald"], lw=1.25), zorder=5)
    ax_sc.text(es_arr[i10] * 0.72, 2.8e-4,
               rf"\textbf{{{sl['gain_at_mu010']:.1f}$\times$}}" + "\n" + r"($\mu\!=\!0.1$)",
               fontsize=6.0, color=PHYS_PALETTE["emerald"], ha="right", va="center")
    draw_slope_triangle(ax_sc, 1.45e-4, 5.2e-4, 0.34, 2.0, "1", "2", below=True, color=PHYS_PALETTE["cobalt"])

    ax_sc.set_xlim(5.2e-6, 1.1e-3)
    ax_sc.set_ylim(1.0e-5, 5.8e-1)
    polish_log_axis(ax_sc, "both")
    ax_sc.set_xlabel(r"Intrinsic splitting $E_L + E_R$ ($\Delta$)", fontsize=7.8)
    ax_sc.set_ylabel(r"Diamond distance $D_\diamond$", fontsize=7.8)
    ax_sc.legend(loc="upper left", fontsize=5.5, handlelength=1.05, borderaxespad=0.18, labelspacing=0.22)
    ax_sc.set_title(r"\textbf{(c)}\;\;Model II BdG (0-envelope)", loc="left", pad=4.5, fontsize=8.3, color=PHYS_PALETTE["charcoal"])

    # --- Panel (d): 50-Sample Random On-Site Disorder Box + Strip Plot ---
    ax_dis = fig.add_subplot(gs_bot[0, 0])
    dis = bdg["model2_disorder_ensemble"]
    data_box = [dis["bare_Z_D"], dis["intrinsic_Z_D"], dis["bare_X_D"], dis["naive_X_D"]]
    cols_box = [PHYS_PALETTE["crimson"], PHYS_PALETTE["cobalt"], PHYS_PALETTE["gray"], PHYS_PALETTE["ochre"]]
    pos_box = [1, 2, 3.2, 4.2]

    bp = ax_dis.boxplot(data_box, positions=pos_box, widths=0.52, patch_artist=True, showfliers=False,
                        medianprops=dict(color="white", lw=1.35),
                        whiskerprops=dict(color=PHYS_PALETTE["charcoal"], lw=0.85),
                        capprops=dict(color=PHYS_PALETTE["charcoal"], lw=0.85),
                        boxprops=dict(edgecolor=PHYS_PALETTE["charcoal"], lw=0.65))
    for patch, col in zip(bp["boxes"], cols_box):
        patch.set_facecolor(col)
        patch.set_alpha(0.78)
    rng_j = np.random.default_rng(7)
    for px_b, vals, col in zip(pos_box, data_box, cols_box):
        xj = px_b + rng_j.uniform(-0.14, 0.14, size=len(vals))
        ax_dis.scatter(xj, vals, s=5.5, color=col, alpha=0.45, edgecolors="none", zorder=3)

    ax_dis.text(1.5, 2.0, rf"\textbf{{{dis['median_gain_intrinsic_Z']:.1f}$\times$}}" + "\n(better)",
                ha="center", va="center", fontsize=6.1, color=PHYS_PALETTE["emerald"], linespacing=1.02)
    ax_dis.text(3.7, 2.0, rf"\textbf{{{dis['median_gain_naive_X']:.2f}$\times$}}" + "\n(worse)",
                ha="center", va="center", fontsize=6.0, color=PHYS_PALETTE["crimson"], linespacing=1.02)
    ax_dis.axvline(2.6, color="#CBD5E1", ls=":", lw=0.8)
    ax_dis.set_yscale("log")
    ax_dis.set_ylim(1.5e-5, 6.5)
    ax_dis.set_xlim(0.4, 4.8)
    ax_dis.set_xticks(pos_box)
    ax_dis.set_xticklabels(["Bare\n$Z$", "Intr.\n$Z$", "Bare\n$X$", "Naive\n$X$"], fontsize=6.5)
    polish_log_axis(ax_dis, "y")
    ax_dis.set_ylabel(r"Diamond distance $D_\diamond$", fontsize=7.8)
    ax_dis.set_title(rf"\textbf{{(d)}}\;\;Disorder ($n\!=\!{dis['n_samples']}$, $\sigma_\mu\!=\!0.25$)", loc="left", pad=4.5, fontsize=8.3, color=PHYS_PALETTE["charcoal"])

    # --- Panel (e): U-Shaped T_b Golden Operating Window (mu = 0.12) ---
    ax_tb = fig.add_subplot(gs_bot[0, 1])
    tbr = bdg["model2_tb_golden_window_mu012"]
    tb_x = np.array([r["T_b"] for r in tbr])
    bt_y = np.array([r["bare_Z_total"] for r in tbr])
    it_y = np.array([r["intrinsic_Z_total"] for r in tbr])

    ax_tb.axvspan(90, 410, color=PHYS_PALETTE["emerald"], alpha=0.08, zorder=0)
    ax_tb.loglog(tb_x, bt_y, "--o", color=PHYS_PALETTE["crimson"], lw=1.45, ms=3.4, mec="white", mew=0.45, label=r"Bare $Z$ ($L\!=\!2$)")
    ax_tb.loglog(tb_x, it_y, "-s", color=PHYS_PALETTE["cobalt"], lw=1.75, ms=3.7, mec="white", mew=0.5, label=r"Intr.\ CECC $Z$ ($L\!=\!8$)")
    ax_tb.text(26.5, 1.55e-2, "Diabatic\nwall", fontsize=5.9, color=PHYS_PALETTE["gray"], ha="center")
    ax_tb.text(215, 2.0e-1, "Golden\nwindow", fontsize=6.1, color=PHYS_PALETTE["emerald"], ha="center")
    ax_tb.annotate("", xy=(300, it_y[-2] * 1.25), xytext=(300, bt_y[-2] * 0.80),
                   arrowprops=dict(arrowstyle="<->", color=PHYS_PALETTE["emerald"], lw=1.3))
    ax_tb.text(275, math.sqrt(bt_y[-2] * it_y[-2]), rf"\textbf{{{bt_y[-2]/it_y[-2]:.1f}$\times$}}",
               fontsize=6.3, color=PHYS_PALETTE["emerald"], ha="right", va="center")
    ax_tb.set_xlim(18, 430)
    ax_tb.set_ylim(8e-4, 1.6)
    polish_log_axis(ax_tb, "both")
    ax_tb.set_xticks([30, 100, 300])
    ax_tb.xaxis.set_major_formatter(FixedFormatter(["30", "100", "300"]))
    ax_tb.set_xlabel(r"Braid duration $T_b$ ($1/\Delta$, $\mu\!=\!0.12$)", fontsize=7.8)
    ax_tb.set_ylabel(r"Total error $\sqrt{D_\diamond^2 + \mathrm{leak}}$", fontsize=7.8)
    ax_tb.legend(loc="lower left", fontsize=5.6, handlelength=1.15, borderaxespad=0.2)
    ax_tb.set_title(r"\textbf{(e)}\;\;$T_b$ golden operating window", loc="left", pad=4.5, fontsize=8.3, color=PHYS_PALETTE["charcoal"])

    # --- Panel (f): 4D Parity Nathan-Rudner ULE (2021 Erratum) 2D Pareto Net-Gain Phase Map! ---
    ax3 = fig.add_subplot(gs_bot[0, 2])
    ule2d = ga["ule_4d_phase_diagram"]
    eu = np.array(ule2d["eps_hyb_grid"], dtype=float)
    gu = np.array(ule2d["gamma_grid"], dtype=float)
    gm_mat = np.array(ule2d["gain_matrix"], dtype=float)

    le_u, lg_u = np.log10(eu), np.log10(gu)
    spl_u = RectBivariateSpline(lg_u, le_u, np.log10(np.maximum(gm_mat, 0.1)), kx=2, ky=2)
    le_f, lg_f = np.linspace(le_u[0], le_u[-1], 120), np.linspace(lg_u[0], lg_u[-1], 120)
    gf_u = 10.0 ** spl_u(lg_f, le_f)
    Xu, Yu = np.meshgrid(10.0 ** le_f, 10.0 ** lg_f)

    pcm_u = ax3.pcolormesh(Xu, Yu, gf_u, shading="gouraud", cmap="YlGnBu_r",
                           norm=LogNorm(vmin=0.25, vmax=125.0), rasterized=True)
    cs_u1 = ax3.contour(Xu, Yu, gf_u, levels=[1.0], colors=["white"], linewidths=[1.6], linestyles=["-"])
    cs_u2 = ax3.contour(Xu, Yu, gf_u, levels=[5.0, 20.0, 50.0],
                        colors=["#FFFFFF", "#1E293B", "#1E293B"], linewidths=[0.85, 0.85, 0.85],
                        linestyles=["--", "-.", ":"])
    ax3.clabel(cs_u1, fmt={1.0: r"$1\!\times$"}, fontsize=6.4, inline=True, manual=[(6.5e-3, 1.3e-3)])
    ax3.clabel(cs_u2, fmt={5.0: r"$5\!\times$", 20.0: r"$20\!\times$", 50.0: r"$50\!\times$"},
               fontsize=6.0, inline=True, manual=[(5.0e-3, 1.8e-4), (4.5e-3, 2.2e-5), (1.7e-3, 3.0e-6)])
    ax3.text(1.25e-3, 4.2e-3, r"$\gamma\tau_b \!\lesssim\! 0.19\,\epsilon_{\mathrm{hyb}}$",
             fontsize=5.9, color="white", ha="left", va="center",
             bbox=dict(boxstyle="square,pad=0.12", fc="#1E293B", ec="none", alpha=0.55))

    ax3.set_xscale("log")
    ax3.set_yscale("log")
    polish_log_axis(ax3, "both")
    ax3.set_xlabel(r"Hybridization $\epsilon_{\mathrm{hyb}}$", fontsize=7.8)
    ax3.set_ylabel(r"Bath + QP rate $\gamma\tau_b$", fontsize=7.8)
    cb_u = fig.colorbar(pcm_u, ax=ax3, pad=0.025, aspect=18)
    cb_u.set_label(r"4D ULE gain", fontsize=7.0)
    cb_u.ax.tick_params(labelsize=6.2, direction="in")
    ax3.set_title(r"\textbf{(f)}\;\;4D ULE phase map", loc="left", pad=4.5, fontsize=8.3, color=PHYS_PALETTE["charcoal"])

    save_fig(fig, "fig09_microscopic_bdg_ule")


# =============================================================================
# Figure 10 (7.05 x 4.45 in): 2x2 Multi-Arm Scaling, 1/f^alpha Filter & Digital SC/Ion Hardware!
# =============================================================================
def make_fig10() -> None:
    dense = load_json("dense_viz_cache.json")
    rt = load_json("b4_liouville_benchmarks.json")
    ga = load_json("extended_benchmarks.json")
    d2 = dense["hw_2q_dense"]

    fig = plt.figure(figsize=(FULL_WIDTH, 4.50))
    gs = gridspec.GridSpec(
        2, 2, figure=fig, left=0.085, right=0.98, bottom=0.09, top=0.93,
        hspace=0.40, wspace=0.28,
    )

    # Panel (a): Central-Valve Multi-Arm Scaling (L_arm=4..10) + 4-Waveform Bar Inset
    ax_arm = fig.add_subplot(gs[0, 0])
    kt = ga["kitaev_tri_junction"]
    l_arr = np.array([r["L_arm"] for r in kt["arm_scaling"]], dtype=float)
    e_hyb_arr = np.array([r["E_hyb"] for r in kt["arm_scaling"]], dtype=float)
    zmm_arr = np.array([r["zero_mode_manifold_leak"] for r in kt["arm_scaling"]], dtype=float)
    ag_arr = np.array([r["above_gap_leak"] for r in kt["arm_scaling"]], dtype=float)
    xi_val = kt["localization_length_xi"]

    ax_arm.semilogy(l_arr, e_hyb_arr, "o-", color=PHYS_PALETTE["cobalt"], lw=1.6, ms=4.1, mec="white", mew=0.5,
                    label=rf"$E_{{\mathrm{{hyb}}}}\!\propto\!\mathrm{{e}}^{{-L/{xi_val:.2f}}}$")
    ax_arm.semilogy(l_arr, zmm_arr, "s--", color=PHYS_PALETTE["crimson"], lw=1.35, ms=3.8, mec="white", mew=0.5,
                    label=r"Zero-mode leak (SCT)")
    ax_arm.semilogy(l_arr, ag_arr, "^:", color=PHYS_PALETTE["emerald"], lw=1.25, ms=3.8, mec="white", mew=0.5,
                    label=r"Above-gap (Blk)")
    ph8 = kt["pure_hopping_valve_diagnostic_L8"]["zero_mode_manifold_leak"]
    ax_arm.semilogy([8.0], [ph8], "x", color=PHYS_PALETTE["gray"], ms=5.5, mew=1.25, zorder=6,
                    label=r"Pure-hop ($L\!=\!8$)")

    wf120 = kt["waveform_comparison_L8"]["Tb_120"]
    # Placed strictly inside open upper-center sky — ZERO curve/tick/legend overlap!
    ax_wf = inset_axes(ax_arm, width="100%", height="100%", loc="lower left",
                       bbox_to_anchor=(0.26, 0.66, 0.28, 0.30), bbox_transform=ax_arm.transAxes)
    wf_keys = ["linear", "sta_poly5", "blackman", "sin2"]
    wf_lbls = ["Lin", "P5", "Blk", r"$\sin^2$"]
    wf_vals = [wf120[k]["above_gap_leak"] for k in wf_keys]
    wf_cols = [PHYS_PALETTE["crimson"], PHYS_PALETTE["ochre"], PHYS_PALETTE["cobalt"], PHYS_PALETTE["emerald"]]
    ax_wf.bar(range(4), wf_vals, color=wf_cols, width=0.58, edgecolor=PHYS_PALETTE["charcoal"], lw=0.4)
    ax_wf.set_yscale("log")
    ax_wf.set_ylim(2.5e-8, 3e-2)
    ax_wf.set_xlim(-0.55, 3.65)
    ax_wf.set_xticks(range(4))
    ax_wf.set_xticklabels(wf_lbls, fontsize=5.4)
    ax_wf.set_yticks([1e-7, 1e-4])
    ax_wf.tick_params(axis="y", labelsize=5.2, length=1.8, pad=0.8)
    ax_wf.tick_params(axis="x", length=0, pad=1.0)
    ax_wf.text(0.95, 0.90, r"$T_b\!=\!120$", transform=ax_wf.transAxes, ha="right", va="top", fontsize=5.3)
    ax_wf.patch.set_alpha(0.96)

    ax_arm.set_xlim(3.5, 10.5)
    ax_arm.set_xticks([4, 6, 8, 10])
    ax_arm.set_ylim(2.0e-8, 35.0)
    polish_log_axis(ax_arm, "y")
    ax_arm.set_xlabel(r"Arm length $L_{\mathrm{arm}}$ (sites)", fontsize=7.9)
    ax_arm.set_ylabel(r"Splitting / leakage", fontsize=7.9)
    ax_arm.legend(loc="upper right", fontsize=5.0, handlelength=1.05, labelspacing=0.20, borderaxespad=0.20)
    panel_lbl(ax_arm, "(a)", r"SCT tri-junction valve \& 4-ramp check", pad=4)

    # Panel (b): Discrete Braid Filter Function F(omega) for 1/f^alpha Noise
    ax_ff = fig.add_subplot(gs[0, 1])
    ff = rt["braid_filter_function"]
    om_f = np.array(ff["ising_bare_X"]["omegas"])
    fb_f = np.array(ff["ising_bare_X"]["F_omega"])
    fc_f = np.array(ff["ising_cecc_X"]["F_omega"])
    om_c = ff["ising_crossover_omega_tau"]
    f1f = ga["filter_1_over_f"]

    ax_ff.axvspan(om_f[0], om_c, color=PHYS_PALETTE["emerald"], alpha=0.07, zorder=0)
    ax_ff.axvline(om_c, color=PHYS_PALETTE["ochre"], ls=":", lw=1.05)
    ax_ff.loglog(om_f, fb_f, "--", color=PHYS_PALETTE["crimson"], lw=1.45, label=r"Bare ($\omega^0$)")
    ax_ff.loglog(om_f, fc_f, "-", color=PHYS_PALETTE["cobalt"], lw=1.70, label=r"CECC ($\omega^2$)")
    ax_ff.text(om_c * 0.72, 2.2e-3, rf"$\omega_c\tau\!=\!{om_c:.3f}$", fontsize=6.4, color=PHYS_PALETTE["ochre"], ha="right", va="center")
    g_1f = f1f["integrals_1_over_f_alpha"]["alpha=1"]["w_uv=0.01"]
    ax_ff.text(2.0e-4, 3.0, rf"$1/f$ gain: \textbf{{{g_1f:,.0f}$\times$}}" + "\n" + r"($\omega_{\mathrm{uv}}\tau\!=\!10^{-2}$)",
               fontsize=6.2, color=PHYS_PALETTE["emerald"], ha="left", va="top")
    ax_ff.set_xlim(1e-4, 3.2)
    ax_ff.set_ylim(2e-6, 320.0)
    ax_ff.set_xticks([1e-4, 1e-2, 1.0])
    ax_ff.set_yticks([1e-4, 1e-1, 1e2])
    polish_log_axis(ax_ff, "both")
    ax_ff.set_xlabel(r"Noise freq.\ $\omega \tau_{\mathrm{braid}}$", fontsize=7.9)
    ax_ff.set_ylabel(r"Braid filter $F(\omega)$", fontsize=7.9)
    ax_ff.legend(loc="lower right", fontsize=6.1, handlelength=1.25)
    panel_lbl(ax_ff, "(b)", r"$1/f^\alpha$ discrete braid filter $F(\omega)$", pad=4)

    # Panels (c) & (d): Digital SC & Trapped-Ion 20-Cycle 6-Anyon Writhe-Hybrid
    ax1 = fig.add_subplot(gs[1, 0])
    ax2 = fig.add_subplot(gs[1, 1], sharey=ax1)
    for idx, (ax, key, letter, tag) in enumerate((
        (ax1, "superconducting_2024_2025", "(c)", r"Digital SC ($p\!=\!5\!\times\!10^{-3}$)"),
        (ax2, "trapped_ion_2026", "(d)", r"Trapped-Ion H2 ($p\!=\!10^{-3}$)"),
    )):
        reg = d2[key]
        deps = np.array(reg["depths"])
        cv = reg["err_L_sdp"]
        ax.plot(deps, cv["bare"], "--", color=PHYS_PALETTE["crimson"], lw=1.45, label="Bare")
        ax.plot(deps, cv["ext_arc"], "-.", color=PHYS_PALETTE["gray"], lw=1.20, label="Ext-ARC (twist)")
        ax.plot(deps, cv["cecc_zero_overhead"], ":", color=PHYS_PALETTE["emerald"], lw=1.45, label="CECC (0-ovhd)")
        ax.plot(deps, cv["hybrid_zero_overhead"], "-.", color=PHYS_PALETTE["plum"], lw=1.40, label="Hybrid (twist)")
        ax.plot(deps, cv["hybrid_writhe_zero"], "-", color=PHYS_PALETTE["cobalt"], lw=1.80, label="Hybrid (mod-20 writhe)")
        m_i = [0, 3, 7, 11, 15, 19]
        ax.plot(deps[m_i], np.array(cv["bare"])[m_i], "o", color=PHYS_PALETTE["crimson"], ms=3.4, mec="white", mew=0.45)
        ax.plot(deps[m_i], np.array(cv["hybrid_zero_overhead"])[m_i], "v", color=PHYS_PALETTE["plum"], ms=3.4, mec="white", mew=0.45)
        ax.plot(deps[m_i], np.array(cv["hybrid_writhe_zero"])[m_i], "s", color=PHYS_PALETTE["cobalt"], ms=3.6, mec="white", mew=0.5)

        y_top = cv["bare"][-1]
        y_exp = cv["hybrid_zero_overhead"][-1]
        y_wr = cv["hybrid_writhe_zero"][-1]
        ax.annotate("", xy=(20.45, y_wr), xytext=(20.45, y_top),
                    arrowprops=dict(arrowstyle="<->", color=PHYS_PALETTE["cobalt"], lw=1.30, shrinkA=0, shrinkB=0), zorder=5)
        g_wr = y_top / y_wr
        g_wr_str = f"{g_wr:.2f}" if g_wr < 10.0 else f"{g_wr:.1f}"
        ax.text(19.6, 0.54 * (y_top + y_wr),
                rf"\textbf{{{g_wr_str}$\times$}} writhe" + "\n" + rf"(${y_top/y_exp:.2f}\times$ twist)",
                ha="right", va="center", fontsize=6.2, color=PHYS_PALETTE["cobalt"])
        ax.set_xlabel(r"Circuit depth $M$ (cycles)", fontsize=7.9)
        if idx == 0:
            ax.set_ylabel(r"Composable $\mathrm{err}_L$ (SDP)", fontsize=7.9)
            ax.legend(loc="upper left", fontsize=5.5, handlelength=1.15, borderaxespad=0.22)
        ax.set_xlim(0.5, 21.8)
        ax.set_ylim(-0.04, 1.94)
        ax.xaxis.set_minor_locator(AutoMinorLocator(2))
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
        panel_lbl(ax, letter, tag, pad=4)

    save_fig(fig, "fig10_digital_hardware")


def generate_all_figures() -> None:
    apply_precision_style()
    print("[Figures] Building Nature Physics / Quantum editorial figure suite (pdflatex PGF + TikZ)...")
    make_tikz_figures.generate_tikz_figures()
    make_fig02()
    make_fig04()
    make_fig05()
    make_fig06()
    make_fig07()
    make_fig08()
    make_fig09()
    make_fig10()
    print("[Figures] All 10 Nature Physics / Quantum vector PDFs and 300 DPI previews generated.")


if __name__ == "__main__":
    generate_all_figures()
