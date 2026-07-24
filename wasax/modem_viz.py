"""Visualisations comparing OFDM and OTFS waveforms.

Reuses the shared dark theme from :mod:`wasax.viz`.  Three views:

1. ``symbol_spread`` -- where a *single* data symbol lives and how far it
   spreads (the core OFDM-vs-OTFS intuition).
2. ``channel_domains`` -- the same doubly-dispersive channel: sparse in
   delay-Doppler, smeared in time-frequency.
3. ``animate_otfs_basis`` -- sweep a delay-Doppler cell and watch its
   time-frequency footprint (each cell is a distinct 2-D wave).
"""

from __future__ import annotations

import numpy as np
from matplotlib import animation
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from . import viz
from .viz import ACCENTS, BG, FG, GRID, PANEL, _glow_line, _style_axis, use_theme

# Diverging map for signed (real-part) fields: magenta -> background -> cyan,
# so 0 sits at the dark panel colour and both signs glow.
DIVERGING = LinearSegmentedColormap.from_list(
    "wasax_div", [ACCENTS[1], "#241a2b", BG, "#0e2733", ACCENTS[0]]
)


def _cell_grid(ax, data, cmap, title, xlabel, ylabel, diverging=False):
    """imshow a small M x N grid with crisp cells + faint gridlines."""
    data = np.asarray(data)
    if diverging:
        v = np.max(np.abs(data)) + 1e-9
        kw = dict(cmap=cmap, vmin=-v, vmax=v)
    else:
        kw = dict(cmap=cmap, vmin=0, vmax=np.max(data) + 1e-9)
    im = ax.imshow(data.T, origin="lower", aspect="auto", interpolation="nearest", **kw)
    M, N = data.shape
    ax.set_xticks(np.arange(-0.5, M, max(1, M // 8)), minor=False)
    ax.set_yticks(np.arange(-0.5, N, max(1, N // 8)), minor=False)
    ax.set_xticks(np.arange(-0.5, M, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, N, 1), minor=True)
    ax.grid(which="minor", color=GRID, linewidth=0.4, alpha=0.5)
    ax.tick_params(labelbottom=False, labelleft=False)
    _style_axis(ax, title)
    ax.grid(which="major", alpha=0)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    return im


def _waveform(ax, sig, N, color, title):
    """Real part of the transmitted waveform, with time-slot boundaries."""
    sig = np.asarray(sig).real
    x = np.arange(sig.size)
    _glow_line(ax, x, sig, color, lw=1.3)
    slot = sig.size // N
    for b in range(0, sig.size + 1, slot):
        ax.axvline(b - 0.5, color=GRID, lw=0.5, alpha=0.6)
    _style_axis(ax, title)
    ax.set_xlim(0, sig.size)
    ax.set_xlabel("time sample (whole frame, dividers = slots)")
    m = np.max(np.abs(sig)) * 1.2 + 1e-9
    ax.set_ylim(-m, m)


def _caption(ax, text, color):
    """A short caption inside the bottom of an axes, readable on busy panels."""
    ax.text(0.5, 0.035, text, transform=ax.transAxes, ha="center", va="bottom",
            color=color, fontsize=8.5, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.28", fc=BG, ec=color, alpha=0.82, lw=0.8))


def symbol_spread(dd_impulse, tf_ofdm, tf_otfs, s_ofdm, s_otfs, N, path):
    """2x3: data domain | time-frequency footprint | transmitted waveform."""
    use_theme()
    fig = plt.figure(figsize=(13.5, 7.4))
    gs = fig.add_gridspec(2, 3, hspace=0.5, wspace=0.28, top=0.88, bottom=0.08)

    # --- OFDM row ---------------------------------------------------------
    ax = fig.add_subplot(gs[0, 0])
    _cell_grid(ax, np.abs(np.asarray(tf_ofdm)), "magma",
               "OFDM · data domain (time-frequency)", "subcarrier m →", "time slot n →")
    _caption(ax, "1 symbol → 1 cell", ACCENTS[2])

    ax = fig.add_subplot(gs[0, 1])
    _cell_grid(ax, np.asarray(tf_ofdm).real, DIVERGING,
               "OFDM · time-frequency footprint", "subcarrier m →", "time slot n →",
               diverging=True)
    _caption(ax, "localized in time & frequency", FG)

    ax = fig.add_subplot(gs[0, 2])
    _waveform(ax, s_ofdm, N, ACCENTS[0], "OFDM · transmitted waveform")
    _caption(ax, "energy in ONE slot", FG)

    # --- OTFS row ---------------------------------------------------------
    ax = fig.add_subplot(gs[1, 0])
    _cell_grid(ax, np.abs(np.asarray(dd_impulse)), "magma",
               "OTFS · data domain (delay-Doppler)", "delay l →", "Doppler k →")
    _caption(ax, "1 symbol → 1 cell", ACCENTS[2])

    ax = fig.add_subplot(gs[1, 1])
    _cell_grid(ax, np.asarray(tf_otfs).real, DIVERGING,
               "OTFS · time-frequency footprint", "subcarrier m →", "time slot n →",
               diverging=True)
    _caption(ax, "spread over EVERY cell (a 2-D wave)", ACCENTS[3])

    ax = fig.add_subplot(gs[1, 2])
    _waveform(ax, s_otfs, N, ACCENTS[1], "OTFS · transmitted waveform")
    _caption(ax, "energy spread across ALL slots", ACCENTS[3])

    fig.suptitle("wasax · one symbol, two philosophies:  OFDM localizes, OTFS spreads",
                 fontsize=15, fontweight="bold", color=FG, y=0.965)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def channel_domains(h_dd, H_tf, paths, path):
    """The same channel: sparse spikes in DD vs a smeared surface in TF."""
    use_theme()
    h_dd = np.asarray(h_dd)
    H_tf = np.asarray(H_tf)
    M, N = h_dd.shape
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(13, 5.2))

    # Delay-Doppler: scatter the few taps, sized by |gain|.
    ax0.set_facecolor(PANEL)
    for line in ("bottom", "top", "left", "right"):
        ax0.spines[line].set_color(GRID)
    ax0.set_xlim(-0.5, M - 0.5)
    ax0.set_ylim(-N / 2 - 0.5, N / 2 - 0.5)
    for l, k, g in paths:
        kk = k if k <= N / 2 else k - N
        mag = abs(g)
        ax0.scatter([l], [kk], s=900 * mag, color=ACCENTS[1], alpha=0.25, zorder=2)
        ax0.scatter([l], [kk], s=140 * mag, color=ACCENTS[1], zorder=3,
                    edgecolors=FG, linewidths=0.6)
        ax0.annotate(f"τ={l}, ν={kk:+d}", (l, kk), textcoords="offset points",
                     xytext=(8, 8), color=FG, fontsize=8)
    ax0.grid(True, color=GRID, alpha=0.3, linewidth=0.5)
    _style_axis(ax0, "channel in DELAY-DOPPLER · sparse & stationary")
    ax0.set_xlabel("delay τ (bins)")
    ax0.set_ylabel("Doppler ν (bins)")

    # Time-frequency: magnitude of the smeared, time-varying surface.
    im = ax1.imshow(np.abs(H_tf).T, origin="lower", aspect="auto",
                    cmap="magma", interpolation="bilinear")
    _style_axis(ax1, "same channel in TIME-FREQUENCY · smeared & time-varying")
    ax1.set_xlabel("subcarrier m  (frequency →)")
    ax1.set_ylabel("time slot n  (time →)")
    cb = fig.colorbar(im, ax=ax1, pad=0.02)
    cb.set_label("|H|", color=FG)
    plt.setp(cb.ax.get_yticklabels(), color=FG)
    cb.ax.yaxis.set_tick_params(color=FG)

    fig.suptitle("wasax · why OTFS equalizes easily: the channel is only "
                 f"{len(paths)} taps in delay-Doppler",
                 fontsize=14, fontweight="bold", color=FG)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def animate_otfs_basis(isfft_fn, M, N, path, fps=8):
    """Sweep a delay-Doppler cell; show its time-frequency footprint (real)."""
    use_theme()
    # A path through the DD grid: raster a few delays x a few Dopplers.
    delays = list(range(0, M, max(1, M // 8)))
    dopps = list(range(0, N, max(1, N // 6)))
    cells = [(l, k) for k in dopps for l in delays]

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(11, 5))
    fig.suptitle("wasax · OTFS basis: each delay-Doppler cell is a distinct 2-D wave",
                 fontsize=13, fontweight="bold", color=FG)

    dd0 = np.zeros((M, N))
    dd0[cells[0]] = 1.0
    im0 = _cell_grid(ax0, dd0, "magma", "delay-Doppler cell", "delay l →", "Doppler k →")
    tf0 = np.asarray(isfft_fn(_impulse(M, N, *cells[0]))).real
    v = 1.0 / np.sqrt(M * N)
    im1 = ax1.imshow(tf0.T, origin="lower", aspect="auto", cmap=DIVERGING,
                     vmin=-v, vmax=v, interpolation="bilinear")
    _style_axis(ax1, "time-frequency footprint (real part)")
    ax1.set_xlabel("subcarrier m →")
    ax1.set_ylabel("time slot n →")
    ax1.tick_params(labelbottom=False, labelleft=False)

    def update(i):
        l, k = cells[i % len(cells)]
        dd = np.zeros((M, N))
        dd[l, k] = 1.0
        im0.set_data(dd.T)
        im1.set_data(np.asarray(isfft_fn(_impulse(M, N, l, k))).real.T)
        ax0.set_title(f"delay-Doppler cell  (l={l}, k={k})", color=FG)
        return [im0, im1]

    anim = animation.FuncAnimation(fig, update, frames=len(cells),
                                   interval=1000 / fps, blit=False)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    anim.save(path, writer=animation.PillowWriter(fps=fps))
    plt.close(fig)


def _impulse(M, N, row, col):
    import jax.numpy as jnp
    return jnp.zeros((M, N), dtype=jnp.complex64).at[row, col].set(1.0 + 0j)
