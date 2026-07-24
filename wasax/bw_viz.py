"""Bandwidth of recent waveforms: computed PSD/occupied-bandwidth diagnostics,
plus a spectral-efficiency + real-world-carrier-bandwidth comparison drawn from
2026 sources.

Reuses the shared dark theme from :mod:`wasax.viz`.
"""

from __future__ import annotations

import jax
import numpy as np
from matplotlib import pyplot as plt

from . import afdm
from .viz import ACCENTS, BG, FG, GRID, PANEL, _glow_line, _style_axis, use_theme

CYAN, MAGENTA, AMBER, GREEN = ACCENTS
WF_COLORS = {"OFDM": CYAN, "OTFS": MAGENTA, "AFDM": AMBER, "AFDM-FTN": GREEN}


# --------------------------------------------------------------------------
# 1. Computed PSD + occupied bandwidth.
# --------------------------------------------------------------------------
def psd_bandwidth_figure(path, N=256, guard=56, cp=16, n_syms=140, seed=0):
    use_theme()
    key = jax.random.PRNGKey(seed)
    c1, c2 = afdm.afdm_c1(8, N), 1e-4
    fs = 1.0
    streams = {
        "OFDM": afdm.ofdm_stream(n_syms, N, guard, cp, key)[0],
        "OTFS": afdm.otfs_stream(n_syms, N, guard, cp, key)[0],
        "AFDM": afdm.afdm_stream(n_syms, N, guard, cp, key, c1, c2)[0],
    }

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.6),
                                  gridspec_kw=dict(width_ratios=[1.5, 1]))
    bws = {}
    for name, s in streams.items():
        f, p = afdm.welch_psd(s, fs, nperseg=1024)
        _glow_line(ax, f, p, WF_COLORS[name], lw=1.5, label=name)
        bws[name] = afdm.occupied_bw(s, fs)
    # active-band edges (OFDM/OTFS)
    edge = (N - guard) / N / 2
    ax.axvspan(-0.5, -edge, color=FG, alpha=0.05)
    ax.axvspan(edge, 0.5, color=FG, alpha=0.05)
    ax.text(0.44, -3, "guard\nband", color=FG, alpha=0.6, fontsize=8, ha="center")
    _style_axis(ax, "power spectral density (computed via Welch)")
    ax.set_xlabel("normalized frequency  (× sample rate)")
    ax.set_ylabel("PSD (dB)")
    ax.set_xlim(-0.5, 0.5)
    ax.set_ylim(-55, 3)
    ax.legend(loc="lower center", ncol=3, frameon=False, labelcolor=FG, fontsize=9)

    # occupied-bandwidth bars
    names = list(bws)
    vals = [bws[n] for n in names]
    ax2.barh(names, vals, color=[WF_COLORS[n] for n in names], alpha=0.85,
             edgecolor=FG, linewidth=0.6)
    for i, v in enumerate(vals):
        ax2.text(v - 0.02, i, f"{v:.2f}", ha="right", va="center", color=BG,
                 fontweight="bold", fontsize=10)
    ax2.axvline((N - guard) / N, color=GREEN, ls=":", lw=1.3)
    ax2.text((N - guard) / N - 0.02, 0.5, f"active bins {N-guard}/{N}",
             color=GREEN, fontsize=8, ha="right", va="center", rotation=90)
    _style_axis(ax2, "99% occupied bandwidth")
    ax2.set_xlabel("fraction of sample rate")
    ax2.set_xlim(0, 1.05)

    fig.suptitle(f"wasax · same guard bins ({guard}/{N}), different bandwidth — "
                 "AFDM chirps fill the band, OFDM/OTFS leave guard bands",
                 fontsize=13, fontweight="bold", color=FG, y=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return bws


# --------------------------------------------------------------------------
# 2. Spectral efficiency + real-world carrier bandwidths (2026 sources).
# --------------------------------------------------------------------------
def spectral_efficiency_figure(path, N=256, cp=16):
    use_theme()
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(14, 6),
                                  gridspec_kw=dict(width_ratios=[1, 1.1]))

    # --- spectral efficiency (bits/s/Hz), QPSK (2 b/sym), rate-1/2 FEC ----
    bits, rate = 2.0, 0.5
    cp_eff = N / (N + cp)
    base = bits * rate * cp_eff
    alpha = 0.7  # FTN compression factor (arXiv:2607.12510)
    methods = ["OFDM", "OTFS", "AFDM", "AFDM-FTN"]
    se = [base, base, base, base / alpha]
    bars = ax.bar(methods, se, color=[WF_COLORS[m] for m in methods], alpha=0.85,
                  edgecolor=FG, linewidth=0.7)
    for b, v in zip(bars, se):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center",
                color=FG, fontweight="bold", fontsize=10)
    ax.annotate(f"faster-than-Nyquist\nα={alpha} → ×{1/alpha:.2f} SE",
                xy=(3, se[3]), xytext=(2.1, se[3] + 0.35),
                arrowprops=dict(arrowstyle="-|>", color=GREEN), color=GREEN, fontsize=9)
    _style_axis(ax, "spectral efficiency · QPSK, rate-½ FEC")
    ax.set_ylabel("bits / s / Hz")
    ax.set_ylim(0, max(se) * 1.35)
    ax.text(0.02, 0.96, "OFDM/OTFS/AFDM occupy the same BW →\nsame SE; "
            "the 2026 gain is FTN packing", transform=ax.transAxes, va="top",
            color=FG, fontsize=8.5, alpha=0.85)

    # --- real-world channel bandwidths (log scale) -----------------------
    systems = [
        ("4G LTE\ncarrier", 20e6, CYAN),
        ("5G FR1\ncarrier", 100e6, CYAN),
        ("6G study\ncarrier\n(MWC 2026)", 400e6, AMBER),
        ("sub-THz\nper carrier", 30e9, MAGENTA),
        ("sub-THz\nallocated\n(100–300 GHz)", 97e9, GREEN),
    ]
    ys = np.arange(len(systems))[::-1]
    for y, (lab, bw, c) in zip(ys, systems):
        ax2.barh(y, bw, color=c, alpha=0.85, edgecolor=FG, linewidth=0.6, height=0.6)
        ax2.text(bw * 1.4, y, f"{lab}", va="center", color=FG, fontsize=8.5)
    ax2.set_xscale("log")
    ax2.set_xlim(1e7, 5e12)
    ax2.set_yticks([])
    _style_axis(ax2, "raw channel bandwidth is what really scales in 6G")
    ax2.set_xlabel("channel bandwidth (Hz)")
    for x, lbl in [(1e7, "10 MHz"), (1e8, "100 MHz"), (1e9, "1 GHz"),
                   (1e10, "10 GHz"), (1e11, "100 GHz")]:
        ax2.axvline(x, color=GRID, lw=0.5, alpha=0.5)

    fig.suptitle("wasax · \"bandwidth\" of recent methods: waveforms share the band, "
                 "FTN packs it tighter, and 6G carriers get huge",
                 fontsize=13, fontweight="bold", color=FG, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------
# 3. Diagnostics: PAPR CCDF + a summary table.
# --------------------------------------------------------------------------
def diagnostics_figure(path, bws, N=256, seed=1):
    use_theme()
    key = jax.random.PRNGKey(seed)
    c1, c2 = afdm.afdm_c1(8, N), 1e-4
    _, ofdm_syms = afdm.ofdm_stream(400, N, 0, 0, key)
    _, afdm_syms = afdm.afdm_stream(400, N, 0, 0, key, c1, c2)
    # single-carrier reference: RRC-pulse-shaped QPSK (realistic PAPR)
    sc = afdm.single_carrier_stream(400, N, key)

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.6),
                                  gridspec_kw=dict(width_ratios=[1.3, 1]))
    series = [("OFDM", ofdm_syms, CYAN), ("AFDM", afdm_syms, AMBER),
              ("single-carrier", sc, FG)]
    paprs = {}
    for name, syms, c in series:
        g, ccdf = afdm.papr_ccdf(syms)
        _glow_line(ax, g, np.maximum(ccdf, 1e-4), c, lw=1.5, label=name)
        paprs[name] = np.percentile(afdm.papr_db(syms), 99.9)
    ax.set_yscale("log")
    ax.set_ylim(1e-3, 1)
    ax.set_xlim(3, 13)
    _style_axis(ax, "PAPR complementary CDF (peak-to-average power)")
    ax.set_xlabel("PAPR threshold γ (dB)")
    ax.set_ylabel("P(PAPR > γ)")
    ax.legend(loc="lower left", frameon=False, labelcolor=FG, fontsize=9)

    # summary table
    ax2.axis("off")
    ax2.set_title("simulation diagnostics", color=FG, fontsize=11, fontweight="bold")
    rows = [
        ("waveform", "occ. BW", "PAPR₉₉.₉", "domain"),
        ("OFDM", f"{bws['OFDM']:.2f} Fs", f"{paprs['OFDM']:.1f} dB", "time-freq"),
        ("OTFS", f"{bws['OTFS']:.2f} Fs", f"{paprs['OFDM']:.1f} dB", "delay-Doppler"),
        ("AFDM", f"{bws['AFDM']:.2f} Fs", f"{paprs['AFDM']:.1f} dB", "affine (chirp)"),
        ("single-carr.", "—", f"{max(paprs['single-carrier'], 0):.1f} dB", "time (RRC)"),
    ]
    colx = [0.02, 0.36, 0.60, 0.99]
    for r, row in enumerate(rows):
        y = 0.82 - r * 0.15
        header = r == 0
        for cx, cell, align in zip(colx, row, ["left", "left", "left", "right"]):
            ax2.text(cx, y, cell, transform=ax2.transAxes, ha=align, va="center",
                     color=(AMBER if header else FG),
                     fontweight="bold" if header else "normal",
                     fontsize=10)
        if header:
            ax2.plot([0.0, 1.0], [y - 0.06, y - 0.06], color=GRID, lw=1,
                     transform=ax2.transAxes)
    ax2.text(0.02, 0.06, "high PAPR (OFDM/OTFS/AFDM) stresses the power amplifier\n"
             "→ back-off that eats into the link budget; a real bandwidth-adjacent\n"
             "cost the recent chirp/FTN waveforms must still manage.",
             transform=ax2.transAxes, va="bottom", color=FG, fontsize=8.5, alpha=0.85)

    fig.suptitle("wasax · waveform diagnostics from the simulation",
                 fontsize=13, fontweight="bold", color=FG, y=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
