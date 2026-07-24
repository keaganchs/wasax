"""High-speed-train visualisations: geometry, Doppler trajectory, and the
3-D Doppler-dispersion comparison of OFDM vs OTFS.

Reuses the shared dark theme from :mod:`wasax.viz`.
"""

from __future__ import annotations

import numpy as np
from matplotlib import animation
from matplotlib import pyplot as plt
from matplotlib.patches import Polygon, Rectangle

from . import hst
from .viz import ACCENTS, BG, FG, GRID, PANEL, _glow_line, _style_axis, use_theme

CYAN, MAGENTA, AMBER, GREEN = ACCENTS


# --------------------------------------------------------------------------
# A little stylised high-speed train (top-view, nose pointing +x).
# --------------------------------------------------------------------------
def _draw_train(ax, x, y=0.0, length=70.0, half_h=9.0, color=CYAN):
    nose = 22.0
    body = [
        (x - length, y - half_h), (x + length - nose, y - half_h),
        (x + length, y), (x + length - nose, y + half_h),
        (x - length, y + half_h),
    ]
    ax.add_patch(Polygon(body, closed=True, facecolor=color, edgecolor=FG,
                         linewidth=1.0, alpha=0.92, zorder=5))
    # a livery stripe + a few windows
    ax.add_patch(Rectangle((x - length, y - 1.6), 2 * length - nose, 3.2,
                           facecolor=BG, alpha=0.55, zorder=6))
    for wx in np.linspace(x - length + 12, x + length - nose - 6, 5):
        ax.add_patch(Rectangle((wx, y + 3.0), 10, 4.0, facecolor=BG,
                               alpha=0.75, zorder=6))
    # motion arrow
    ax.annotate("", xy=(x + length + 70, y), xytext=(x + length + 10, y),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=2), zorder=6)


def _draw_gnb(ax, pos, color=AMBER):
    x, y = float(pos[0]), float(pos[1])
    ax.plot([x, x], [y, y + 26], color=color, lw=2.4, zorder=5)
    ax.add_patch(Polygon([(x - 9, y + 26), (x + 9, y + 26), (x, y + 40)],
                         closed=True, facecolor=color, edgecolor=FG, lw=0.8, zorder=5))
    for r in (10, 17, 24):  # radiating arcs
        ax.add_patch(plt.Circle((x, y + 33), r, fill=False, ec=color,
                                alpha=0.25, lw=1.2, zorder=4))
    ax.text(x, y + 46, "gNB", color=color, ha="center", fontsize=9, fontweight="bold")


def scenario_figure(sc, x_snap, df, path):
    """Top-view geometry (with rays) + the Doppler S-curve trajectory."""
    use_theme()
    fig = plt.figure(figsize=(13, 6.6))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.05, 1], hspace=0.42)

    # ---- Top view --------------------------------------------------------
    ax = fig.add_subplot(gs[0])
    ax.set_facecolor(PANEL)
    train = np.array([x_snap, 0.0])
    bs = np.asarray(sc.bs)
    refl = np.asarray(sc.reflectors)

    ax.axhline(0, color=GRID, lw=6, alpha=0.35, zorder=0)          # track bed
    ax.plot([-650, 950], [0, 0], color=FG, lw=0.8, ls=(0, (6, 6)), alpha=0.5, zorder=1)

    _, dopplers, gains = hst.paths_at(float(x_snap), sc)
    dopplers = np.asarray(dopplers)
    gains = np.abs(np.asarray(gains))
    # LOS ray
    ax.plot([train[0], bs[0]], [train[1], bs[1]], color=CYAN, lw=1.8, alpha=0.9, zorder=3)
    # reflected rays, coloured by Doppler sign
    for i, p in enumerate(refl):
        c = GREEN if dopplers[i + 1] >= 0 else MAGENTA
        ax.plot([train[0], p[0]], [train[1], p[1]], color=c, lw=1.2, alpha=0.7, zorder=2)
        ax.plot([p[0], bs[0]], [p[1], bs[1]], color=c, lw=1.0, alpha=0.5,
                ls=(0, (2, 2)), zorder=2)
        ax.scatter(*p, s=70, color=c, edgecolors=FG, linewidths=0.6, zorder=4)
        ax.annotate(f"{dopplers[i + 1] / 1e3:+.1f} kHz", p, textcoords="offset points",
                    xytext=(6, 6), color=c, fontsize=8)

    _draw_gnb(ax, bs)
    _draw_train(ax, x_snap)
    ax.set_xlim(-650, 950)
    ax.set_ylim(-70, 175)
    ax.set_aspect("equal")
    _style_axis(ax, f"top view · train at {x_snap:.0f} m, {sc.v * 3.6:.0f} km/h  "
                    f"(rays coloured by Doppler sign:  green +,  magenta −)")
    ax.set_xlabel("distance along track (m)")
    ax.set_ylabel("m")

    # ---- Doppler trajectory ---------------------------------------------
    ax2 = fig.add_subplot(gs[1])
    xs = np.linspace(-650, 950, 400)
    traj = np.asarray(hst.doppler_trajectory(xs, sc)) / 1e3
    _glow_line(ax2, xs, traj, CYAN, lw=1.8)
    ax2.axhline(0, color=GRID, lw=0.7)
    ax2.axvline(x_snap, color=AMBER, lw=1.4, ls="--", alpha=0.9)
    # the instantaneous per-path Doppler spread at the snapshot
    for i, d in enumerate(dopplers):
        c = CYAN if i == 0 else (GREEN if d >= 0 else MAGENTA)
        ax2.scatter([x_snap], [d / 1e3], s=40 + 260 * gains[i], color=c,
                    edgecolors=FG, linewidths=0.5, zorder=5)
    _style_axis(ax2, "line-of-sight Doppler vs position (the HST S-curve) · "
                     "dots = all paths' Doppler at the snapshot")
    ax2.set_xlabel("train position along track (m)")
    ax2.set_ylabel("Doppler (kHz)")
    ax2.set_xlim(-650, 950)

    fig.suptitle(f"wasax · high-speed-train channel  ·  {sc.fc / 1e9:.0f} GHz, "
                 f"f_d,max ≈ {sc.fd_max / 1e3:.1f} kHz,  ε_max ≈ "
                 f"{hst.normalized_doppler(sc, df):.2f}",
                 fontsize=14, fontweight="bold", color=FG)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------
# The 3-D dispersion comparison.
# --------------------------------------------------------------------------
def _style_3d(ax, title):
    ax.set_facecolor(PANEL)
    ax.set_title(title, color=FG, fontsize=11, fontweight="bold", pad=2)
    try:
        ax.set_box_aspect((1, 1, 0.6))
    except Exception:
        pass
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor(PANEL)
        axis.pane.set_edgecolor(GRID)
        axis.pane.set_alpha(0.65)
        axis._axinfo["grid"].update(color=GRID, linewidth=0.5, alpha=0.4)
        axis.label.set_color(FG)
        axis.set_tick_params(colors=FG, labelsize=8)


def _ofdm_surface(ax, Hmag, N):
    Mp, M = np.meshgrid(np.arange(N), np.arange(N))
    ax.plot_surface(Mp, M, Hmag, cmap="magma", rstride=1, cstride=1,
                    linewidth=0, antialiased=True, vmin=0, vmax=Hmag.max())
    _style_3d(ax, "OFDM · frequency-domain channel |H[m, m′]|")
    ax.set_xlabel("transmit subcarrier m′")
    ax.set_ylabel("receive subcarrier m")
    ax.set_zlabel("|H|")
    ax.set_zlim(0, max(Hmag.max() * 1.05, 1e-3))
    ax.view_init(elev=34, azim=-58)


def _otfs_stems(ax, delays, dopplers, mags, tau_lim, dop_lim):
    tau = np.asarray(delays) * 1e6      # µs
    nu = np.asarray(dopplers) / 1e3     # kHz
    mags = np.asarray(mags)
    for t, d, mth in zip(tau, nu, mags):
        c = CYAN if abs(d) < 1e-6 else (GREEN if d >= 0 else MAGENTA)
        ax.plot([t, t], [d, d], [0, mth], color=c, lw=2.4, alpha=0.9)
        ax.scatter([t], [d], [mth], s=70, color=c, edgecolors=FG,
                   linewidths=0.6, depthshade=False)
        ax.plot([t, t], [d, d], [0, 0], marker="o", color=c, ms=3, alpha=0.5)
    _style_3d(ax, "OTFS · delay-Doppler channel |h(τ, ν)|")
    ax.set_xlabel("delay τ (µs)")
    ax.set_ylabel("Doppler ν (kHz)")
    ax.set_zlabel("|h|")
    ax.set_xlim(-0.3, tau_lim)
    ax.set_ylim(-dop_lim, dop_lim)
    ax.set_zlim(0, 1.0)
    ax.view_init(elev=34, azim=-58)


def dispersion_3d(sc, x_snap, N, df, path):
    """Two 3-D panels: OFDM ICI surface vs OTFS sparse delay-Doppler taps."""
    use_theme()
    delays, dopplers, gains = hst.paths_at(float(x_snap), sc)
    H = np.abs(np.asarray(hst.ici_matrix(delays, dopplers, gains, N, df)))

    fig = plt.figure(figsize=(14, 6.6))
    ax0 = fig.add_subplot(1, 2, 1, projection="3d")
    _ofdm_surface(ax0, H, N)
    ax0.text2D(0.5, -0.02, "Doppler spread couples subcarriers → the diagonal\n"
               "smears into off-diagonal ridges  (Inter-Carrier Interference)",
               transform=ax0.transAxes, ha="center", color=MAGENTA, fontsize=9)

    ax1 = fig.add_subplot(1, 2, 2, projection="3d")
    dop_lim = float(np.max(np.abs(dopplers)) / 1e3) * 1.25 + 0.5
    tau_lim = float(np.max(delays) * 1e6) * 1.2 + 0.3
    _otfs_stems(ax1, delays, dopplers, np.abs(np.asarray(gains)), tau_lim, dop_lim)
    ax1.text2D(0.5, -0.02, "The same Doppler spread is just a few sharp,\n"
               "well-separated taps → clean to equalize",
               transform=ax1.transAxes, ha="center", color=GREEN, fontsize=9)

    fig.suptitle("wasax · Doppler dispersion in 3-D — high-speed train, "
                 f"{sc.v * 3.6:.0f} km/h @ {sc.fc / 1e9:.0f} GHz  "
                 f"(ε_max ≈ {hst.normalized_doppler(sc, df):.2f})",
                 fontsize=14, fontweight="bold", color=FG, y=0.99)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def animate_pass(sc, N, df, path, fps=12, n_frames=48):
    """Train sweeps past the gNB; both 3-D channels update live."""
    use_theme()
    xs = np.linspace(-500, 700, n_frames)
    # precompute for stable axis limits
    all_dop = np.asarray(hst.doppler_trajectory(xs, sc)) / 1e3
    dop_lim = float(sc.fd_max / 1e3) * 1.2

    fig = plt.figure(figsize=(14, 6.4))
    ax0 = fig.add_subplot(1, 2, 1, projection="3d")
    ax1 = fig.add_subplot(1, 2, 2, projection="3d")
    Mp, M = np.meshgrid(np.arange(N), np.arange(N))

    def update(i):
        ax0.cla()
        ax1.cla()
        x = xs[i]
        delays, dopplers, gains = hst.paths_at(float(x), sc)
        H = np.abs(np.asarray(hst.ici_matrix(delays, dopplers, gains, N, df)))
        ax0.plot_surface(Mp, M, H, cmap="magma", rstride=1, cstride=1,
                         linewidth=0, antialiased=True, vmin=0, vmax=1.0)
        _style_3d(ax0, "OFDM |H[m, m′]| — ICI")
        ax0.set_xlabel("m′"); ax0.set_ylabel("m"); ax0.set_zlabel("|H|")
        ax0.set_zlim(0, 1.0); ax0.view_init(elev=34, azim=-58)

        tau_lim = float(np.max(delays) * 1e6) * 1.2 + 0.3
        _otfs_stems(ax1, delays, dopplers, np.abs(np.asarray(gains)), tau_lim, dop_lim)

        fig.suptitle(f"wasax · train passing gNB — position {x:+.0f} m,  "
                     f"LOS Doppler {all_dop[i]:+.1f} kHz",
                     fontsize=13, fontweight="bold", color=FG)
        return []

    anim = animation.FuncAnimation(fig, update, frames=n_frames,
                                   interval=1000 / fps, blit=False)
    anim.save(path, writer=animation.PillowWriter(fps=fps))
    plt.close(fig)
