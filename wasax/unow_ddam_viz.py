"""Visualisations for uNOW (low-PAPR waveform) and DDAM (channel alignment).

Reuses the shared dark theme from :mod:`wasax.viz`.
"""

from __future__ import annotations

import numpy as np
from matplotlib import pyplot as plt

from . import ddam, unow
from .modem_viz import DIVERGING
from .viz import ACCENTS, BG, FG, GRID, PANEL, _glow_line, _style_axis, use_theme

CYAN, MAGENTA, AMBER, GREEN = ACCENTS
WF = {"OFDM": CYAN, "DFT-s-OFDM": AMBER, "uNOW": GREEN}


# ==========================================================================
# uNOW: peak-to-average power + spectrum + envelope.
# ==========================================================================
def unow_figure(path, M=64, U=4, n_syms=500, seed=1):
    use_theme()
    streams = {k: unow.stream(k, n_syms, M, U, seed) for k in WF}

    fig = plt.figure(figsize=(13.5, 6.4))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.35, 1], height_ratios=[1, 1],
                          hspace=0.5, wspace=0.24)

    # --- PAPR CCDF -------------------------------------------------------
    axc = fig.add_subplot(gs[:, 0])
    backoffs = {}
    for k, s in streams.items():
        g, ccdf = unow.papr_ccdf(s)
        _glow_line(axc, g, np.maximum(ccdf, 1e-4), WF[k], lw=1.6, label=k)
        backoffs[k] = unow.amplifier_backoff_db(s)
    axc.axhline(1e-3, color=FG, ls=":", lw=0.9, alpha=0.5)
    axc.text(9, 1.35e-3, "back-off point (CCDF 10⁻³)", color=FG, fontsize=8,
             alpha=0.7, ha="center")
    for k in WF:
        axc.scatter([backoffs[k]], [1e-3], s=55, color=WF[k], edgecolors=FG,
                    zorder=6, linewidths=0.6)
    axc.set_yscale("log")
    axc.set_ylim(1e-3, 1)
    axc.set_xlim(3, 12)
    _style_axis(axc, "PAPR complementary CDF")
    axc.set_xlabel("PAPR threshold γ (dB)")
    axc.set_ylabel("P(PAPR > γ)")
    axc.legend(loc="lower left", frameon=False, labelcolor=FG, fontsize=9)
    gain = backoffs["OFDM"] - backoffs["uNOW"]
    axc.text(0.97, 0.95, f"uNOW needs {gain:.1f} dB less\namplifier back-off than OFDM",
             transform=axc.transAxes, ha="right", va="top", color=GREEN, fontsize=9,
             fontweight="bold")

    # --- PSD (FDSS spectral shaping) -------------------------------------
    axp = fig.add_subplot(gs[0, 1])
    for k in ["OFDM", "uNOW"]:
        f, p = unow.welch_like_psd(streams[k])
        _glow_line(axp, f, p, WF[k], lw=1.3, label=k)
    _style_axis(axp, "spectrum · FDSS softens the edges")
    axp.set_xlim(-0.5, 0.5)
    axp.set_ylim(-45, 3)
    axp.set_xlabel("norm. frequency")
    axp.set_ylabel("dB")
    axp.legend(loc="lower center", ncol=2, frameon=False, labelcolor=FG, fontsize=8)

    # --- Time-domain envelope --------------------------------------------
    axe = fig.add_subplot(gs[1, 1])
    for k in ["OFDM", "uNOW"]:
        s = streams[k][0]
        env = np.abs(s) / np.sqrt(np.mean(np.abs(s) ** 2))
        _glow_line(axe, np.arange(len(env)), env, WF[k], lw=1.1, label=k)
    axe.axhline(1, color=FG, ls=":", lw=0.7, alpha=0.5)
    _style_axis(axe, "signal envelope |s| (flatter = friendlier to the amp)")
    axe.set_xlabel("sample")
    axe.set_ylabel("|s| / rms")
    axe.set_xlim(0, len(streams["OFDM"][0]))

    fig.suptitle("wasax · uNOW — a low-PAPR 6G waveform (DFT-s-OFDM + π/2-BPSK + FDSS)",
                 fontsize=14, fontweight="bold", color=FG, y=1.0)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return backoffs


# ==========================================================================
# DDAM: the doubly-dispersive channel collapsing to one static tap.
# ==========================================================================
def _chan_heatmap(ax, h, D, title):
    re = np.asarray(h).real
    v = np.max(np.abs(re)) + 1e-9
    im = ax.imshow(re, aspect="auto", cmap=DIVERGING, vmin=-v, vmax=v,
                   origin="lower", extent=(-0.5, D + 0.5, 0, re.shape[0]),
                   interpolation="nearest")
    _style_axis(ax, title)
    ax.set_xlabel("delay tap τ (samples)")
    ax.set_ylabel("time n (samples)")
    ax.grid(False)
    return im


def ddam_channel_figure(path, M=128, T=64, seed=0):
    use_theme()
    paths = ddam.default_paths()
    D = int(np.asarray(paths[0]).max())
    hb = ddam.baseline_channel(paths, T)
    hd = ddam.ddam_channel(paths, T, M)

    fig = plt.figure(figsize=(14, 5.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.05], wspace=0.32)

    _chan_heatmap(fig.add_subplot(gs[0]), hb, D,
                  "conventional · doubly-dispersive\n(many taps, Doppler ripples)")
    _chan_heatmap(fig.add_subplot(gs[1]), hd, D,
                  f"after DDAM (M={M})\n→ ONE static, ISI-free tap")

    # beam pattern
    axb = fig.add_subplot(gs[2])
    ang, patterns = ddam.beam_pattern(paths[3], M)
    thetas = np.asarray(paths[3])
    cols = [CYAN, MAGENTA, AMBER, GREEN, "#f43f6b"]
    for i, pat in enumerate(patterns):
        axb.plot(np.rad2deg(ang), pat, color=cols[i % len(cols)], lw=1.2, alpha=0.9)
        axb.axvline(np.rad2deg(thetas[i]), color=cols[i % len(cols)], ls=":",
                    lw=0.8, alpha=0.6)
    _style_axis(axb, f"the array points a beam at each path\n(M={M} antennas resolve {len(thetas)} paths)")
    axb.set_xlabel("angle (degrees)")
    axb.set_ylabel("array gain (dB)")
    axb.set_xlim(-90, 90)
    axb.set_ylim(-30, 2)

    fig.suptitle("wasax · DDAM — per-path delay+Doppler pre-compensation collapses "
                 "a doubly-dispersive channel to a single tap",
                 fontsize=13.5, fontweight="bold", color=FG, y=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def ddam_diagnostics_figure(path):
    use_theme()
    paths = ddam.default_paths()
    L = np.asarray(paths[0]).shape[0]
    D = int(np.asarray(paths[0]).max())

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13, 5.4),
                                  gridspec_kw=dict(width_ratios=[1.1, 1]))

    # residual ISR vs number of antennas
    Ms = np.array([2, 4, 8, 16, 32, 64, 128, 256, 512])
    isr = np.array([ddam.residual_isr_db(paths, int(m)) for m in Ms])
    _glow_line(ax, Ms, isr, CYAN, lw=1.8)
    ax.scatter(Ms, isr, s=45, color=CYAN, edgecolors=FG, zorder=6, linewidths=0.5)
    ax.axvline(L, color=MAGENTA, ls=":", lw=1.3)
    ax.text(L * 1.1, -8, f"L = {L} paths", color=MAGENTA, fontsize=9)
    ax.set_xscale("log", base=2)
    _style_axis(ax, "residual ISI vanishes as antennas ≫ paths")
    ax.set_xlabel("number of BS antennas M")
    ax.set_ylabel("residual ISI-to-signal (dB)")
    ax.set_xticks(Ms)
    ax.set_xticklabels([str(m) for m in Ms])

    # delay-Doppler footprint before/after
    delays = np.asarray(paths[0]); dopplers = np.asarray(paths[1])
    gains = np.abs(np.asarray(paths[2]))
    ax2.scatter(delays, dopplers * 1e3, s=60 + 300 * gains, color=MAGENTA,
                edgecolors=FG, linewidths=0.6, alpha=0.85, label="conventional (spread)")
    ax2.scatter([D], [0], s=380, color=GREEN, edgecolors=FG, linewidths=0.8,
                marker="*", zorder=6, label="after DDAM (one tap)")
    ax2.axhline(0, color=GRID, lw=0.7)
    _style_axis(ax2, "delay-Doppler footprint collapses to a point")
    ax2.set_xlabel("delay τ (samples)")
    ax2.set_ylabel("Doppler ν (×10⁻³ cyc/sample)")
    ax2.legend(loc="upper right", frameon=False, labelcolor=FG, fontsize=9)

    fig.suptitle("wasax · DDAM diagnostics — the massive-MIMO requirement (M ≫ L) "
                 "and the channel it produces",
                 fontsize=13, fontweight="bold", color=FG, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
