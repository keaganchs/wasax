"""Visualisations for radiation-induced faults + forward error correction.

Reuses the shared dark theme from :mod:`wasax.viz`.  Four views:

1. ``scenario_figure``   -- a satellite orbit through the SAA + particle flux.
2. ``fec_repair_figure`` -- a codeword hit by radiation, then repaired by RS.
3. ``coding_gain_figure``-- codeword failure rate vs raw error rate (the cliff).
4. ``animate_orbit``     -- an orbit pass: strikes spike, FEC holds, then breaks.
"""

from __future__ import annotations

from math import comb

import jax
import numpy as np
from matplotlib import animation
from matplotlib import patches
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap

from . import rad
from .viz import ACCENTS, BG, FG, GRID, PANEL, _glow_line, _style_axis, use_theme

CYAN, MAGENTA, AMBER, GREEN = ACCENTS
DATA = "#2b6b8a"      # data symbols (calm steel-blue)
PARITY = "#8a6d1f"    # parity symbols (dim amber)
ERROR = "#f43f6b"     # errored symbol (hot)
CORRECTED = GREEN     # repaired symbol
CELL_CMAP = ListedColormap([DATA, PARITY, ERROR, CORRECTED])
# state codes: 0 data-ok, 1 parity-ok, 2 errored, 3 corrected


def _codeword_states(rs, error_mask, corrected_mask):
    st = np.zeros(rs.n, dtype=np.int32)
    st[rs.k:] = 1
    st[error_mask] = 2
    st[corrected_mask] = 3
    return st


def _draw_grid(ax, states, rows, cols, title):
    grid = states.reshape(rows, cols)
    ax.imshow(grid, cmap=CELL_CMAP, vmin=0, vmax=3, aspect="equal",
              interpolation="nearest")
    ax.set_xticks(np.arange(-0.5, cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, rows, 1), minor=True)
    ax.grid(which="minor", color=BG, linewidth=1.2)
    ax.tick_params(which="both", bottom=False, left=False,
                   labelbottom=False, labelleft=False)
    ax.set_title(title, color=FG, fontsize=10, fontweight="bold", pad=6)
    for s in ax.spines.values():
        s.set_color(GRID)


# --------------------------------------------------------------------------
# 1. Orbit scenario.
# --------------------------------------------------------------------------
def scenario_figure(path, seed=3):
    use_theme()
    fig = plt.figure(figsize=(13, 6))
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.15], wspace=0.22)

    # ---- Earth + orbit ---------------------------------------------------
    ax = fig.add_subplot(gs[0])
    ax.set_facecolor(BG)
    ax.set_aspect("equal")
    ax.set_xlim(-1.7, 1.7)
    ax.set_ylim(-1.7, 1.7)
    # atmosphere glow
    for r, a in [(1.28, 0.05), (1.18, 0.08), (1.09, 0.12)]:
        ax.add_patch(plt.Circle((0, 0), r, color=CYAN, alpha=a, zorder=1))
    ax.add_patch(plt.Circle((0, 0), 1.0, color="#123", zorder=2))
    ax.add_patch(plt.Circle((0, 0), 1.0, fill=False, ec=CYAN, lw=1.2, alpha=0.6, zorder=3))
    # a couple of stylised landmasses
    for cx, cy, rr in [(-0.2, 0.35, 0.32), (0.35, -0.1, 0.26), (0.1, -0.55, 0.2)]:
        ax.add_patch(plt.Circle((cx, cy), rr, color="#1c4a3a", alpha=0.7, zorder=3))
    # South Atlantic Anomaly (trapped-radiation hotspot)
    saa = patches.Ellipse((-0.35, -0.45), 0.9, 0.6, angle=25, color=MAGENTA,
                          alpha=0.35, zorder=4)
    ax.add_patch(saa)
    ax.add_patch(patches.Ellipse((-0.35, -0.45), 0.55, 0.36, angle=25, color=MAGENTA,
                                 alpha=0.45, zorder=4))
    ax.text(-0.35, -0.95, "SAA", color=MAGENTA, ha="center", fontsize=9, fontweight="bold")

    # orbit
    th = np.linspace(0, 2 * np.pi, 400)
    ox, oy = 1.42 * np.cos(th), 1.42 * np.sin(th)
    ax.plot(ox, oy, color=FG, lw=0.8, ls=(0, (5, 5)), alpha=0.5, zorder=5)
    # satellite over the SAA
    sat_th = np.deg2rad(212)
    sx, sy = 1.42 * np.cos(sat_th), 1.42 * np.sin(sat_th)
    ax.plot([sx - 0.16, sx + 0.16], [sy, sy], color=CYAN, lw=1.5, zorder=6)  # panels
    ax.add_patch(plt.Circle((sx, sy), 0.06, color=AMBER, ec=FG, lw=0.6, zorder=7))
    ax.text(sx - 0.1, sy - 0.22, "satellite", color=AMBER, fontsize=8, ha="center")

    # cosmic rays raining in
    rng = np.random.default_rng(seed)
    for _ in range(9):
        ang = rng.uniform(0, 2 * np.pi)
        r0, r1 = 1.75, 1.05
        x0, y0 = r0 * np.cos(ang), r0 * np.sin(ang)
        x1, y1 = r1 * np.cos(ang), r1 * np.sin(ang)
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=1.1, alpha=0.6),
                    zorder=6)
    # a strike on the satellite
    ax.annotate("", xy=(sx, sy), xytext=(sx - 0.5, sy + 0.5),
                arrowprops=dict(arrowstyle="-|>", color=ERROR, lw=1.8), zorder=8)
    ax.axis("off")
    ax.set_title("LEO satellite · galactic cosmic rays + the South Atlantic Anomaly",
                 color=FG, fontsize=10.5, fontweight="bold")

    # ---- Flux + strikes --------------------------------------------------
    ax2 = fig.add_subplot(gs[1])
    phase = np.linspace(0, 1, 500)
    flux = np.asarray(rad.saa_flux(phase))
    _glow_line(ax2, phase, flux, MAGENTA, lw=1.6)
    ax2.fill_between(phase, flux, 0, color=MAGENTA, alpha=0.12)
    # sampled strikes
    key = jax.random.PRNGKey(seed)
    bins = np.linspace(0, 1, 120)
    fb = np.asarray(rad.saa_flux(bins))
    counts = np.asarray(rad.strikes(key, fb, gain=3.0))
    for b, c in zip(bins, counts):
        for j in range(int(c)):
            is_mbu = (j % 3 == 0)
            ax2.scatter([b], [0.2 + 0.12 * j], s=18,
                        color=ERROR if is_mbu else GREEN, alpha=0.8, zorder=5)
    _style_axis(ax2, "particle flux around one orbit · dots = strikes "
                     "(green = SEU, red = MBU burst)")
    ax2.set_xlabel("orbital phase")
    ax2.set_ylabel("relative particle flux")
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, flux.max() * 1.15)
    ax2.axvspan(0.29, 0.41, color=MAGENTA, alpha=0.06)
    ax2.text(0.35, flux.max() * 1.05, "SAA crossing", color=MAGENTA, ha="center",
             fontsize=9, fontweight="bold")

    fig.suptitle("wasax · radiation-induced faults in a satellite",
                 fontsize=15, fontweight="bold", color=FG, y=1.0)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------
# 2. FEC repair of a codeword.
# --------------------------------------------------------------------------
def fec_repair_figure(rs, path, rows=15, cols=17, seed=7):
    use_theme()
    assert rows * cols == rs.n
    rng = np.random.default_rng(seed)

    def make_case(n_errors):
        msg = rng.integers(0, 256, rs.k)
        cw = rs.encode(msg)
        corrupt = cw.copy()
        mask = np.zeros(rs.n, dtype=bool)
        placed = 0
        while placed < n_errors:
            burst = rng.choice([1, 1, 2, 3])  # some SEUs, some MBU bursts
            start = rng.integers(0, rs.n)
            for b in range(burst):
                q = (start + b) % rs.n
                if not mask[q] and placed < n_errors:
                    corrupt[q] ^= 1 + int(rng.integers(0, 255))
                    mask[q] = True
                    placed += 1
        dec, n_err, ok = rs.decode(corrupt)
        recovered = ok and np.array_equal(dec, msg)
        return mask, ok, recovered, n_errors

    fig, axes = plt.subplots(2, 3, figsize=(13, 10.5),
                             gridspec_kw=dict(hspace=0.28, wspace=0.08))
    for row, n_err in enumerate([12, 21]):
        mask, ok, recovered, ne = make_case(n_err)
        corrected_mask = mask if ok else np.zeros(rs.n, dtype=bool)

        st_enc = _codeword_states(rs, np.zeros(rs.n, bool), np.zeros(rs.n, bool))
        st_hit = _codeword_states(rs, mask, np.zeros(rs.n, bool))
        st_fix = _codeword_states(rs, mask & ~corrected_mask, corrected_mask)

        _draw_grid(axes[row, 0], st_enc, rows, cols,
                   f"encoded  ·  {rs.k} data + {rs.nsym} parity")
        _draw_grid(axes[row, 1], st_hit, rows, cols,
                   f"after radiation  ·  {ne} symbol errors")
        verdict = (f"RS decode ✓  {ne} ≤ t={rs.t}  → RECOVERED" if recovered
                   else f"RS decode ✗  {ne} > t={rs.t}  → uncorrectable (flag)")
        _draw_grid(axes[row, 2], st_fix, rows, cols, verdict)
        axes[row, 2].set_title(verdict, color=(GREEN if recovered else ERROR),
                               fontsize=10, fontweight="bold", pad=6)

    # legend
    handles = [patches.Patch(color=DATA, label="data symbol"),
               patches.Patch(color=PARITY, label="parity symbol"),
               patches.Patch(color=ERROR, label="errored (bit-flip)"),
               patches.Patch(color=CORRECTED, label="corrected by RS")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False,
               labelcolor=FG, fontsize=9, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("wasax · Reed-Solomon RS(255,223) repairing radiation faults  "
                 "(CCSDS deep-space FEC, corrects up to 16 symbols/codeword)",
                 fontsize=13, fontweight="bold", color=FG, y=0.97)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------
# 3. Coding-gain curve.
# --------------------------------------------------------------------------
def coding_gain_figure(rs, path, seed=11):
    use_theme()
    n, t = rs.n, rs.t
    p = np.logspace(-3, -0.3, 60)  # raw symbol error probability

    # theoretical codeword failure prob: P(>t symbol errors)
    def cw_fail(pp):
        s = sum(comb(n, i) * pp**i * (1 - pp) ** (n - i) for i in range(t + 1))
        return 1 - s
    theory = np.array([cw_fail(pp) for pp in p])

    # Monte-Carlo validation at a few points (uses the real decoder)
    rng = np.random.default_rng(seed)
    mc_p = np.array([0.01, 0.03, 0.06, 0.1, 0.15])
    mc_fail = []
    for pp in mc_p:
        fails = 0
        trials = 220
        for _ in range(trials):
            msg = rng.integers(0, 256, rs.k)
            cw = rs.encode(msg)
            flips = rng.random(n) < pp
            cw[flips] ^= rng.integers(1, 256, flips.sum())
            dec, _, ok = rs.decode(cw)
            if not (ok and np.array_equal(dec, msg)):
                fails += 1
        mc_fail.append(fails / trials)

    fig, ax = plt.subplots(figsize=(11, 6.2))
    ax.plot(p, p, color=FG, lw=1.2, ls="--", alpha=0.5, label="uncoded (raw)")
    _glow_line(ax, p, theory, CYAN, lw=1.8, label="RS(255,223) — theory")
    ax.scatter(mc_p, np.maximum(mc_fail, 1e-4), s=70, color=AMBER, edgecolors=FG,
               linewidths=0.6, zorder=6, label="RS — Monte-Carlo decode")
    # correction threshold p ~ t/n
    ax.axvline(t / n, color=GREEN, ls=":", lw=1.4, alpha=0.8)
    ax.text(t / n * 1.05, 2e-4, f"t/n = {t}/{n} ≈ {t/n:.2f}\n(correction limit)",
            color=GREEN, fontsize=8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1e-3, 0.5)
    ax.set_ylim(1e-4, 1.2)
    _style_axis(ax, "coding gain · the FEC cliff")
    ax.set_xlabel("raw symbol error probability  (radiation severity →)")
    ax.set_ylabel("codeword failure probability")
    ax.legend(loc="lower right", frameon=False, labelcolor=FG, fontsize=9)
    fig.suptitle("wasax · forward error correction turns a steady drizzle of "
                 "bit-flips into (almost) zero data loss",
                 fontsize=13, fontweight="bold", color=FG)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------
# 4. Orbit-pass animation.
# --------------------------------------------------------------------------
def animate_orbit(rs, path, fps=10, n_frames=90, rows=15, cols=17, seed=5):
    use_theme()
    phases = np.linspace(0, 1, n_frames)
    flux = np.asarray(rad.saa_flux(phases))
    key = jax.random.PRNGKey(seed)

    # pre-simulate the whole pass so counters are deterministic
    rng = np.random.default_rng(seed)
    frames_data = []
    corrected = failed = 0
    bits_before = bits_after = 0
    for i, ph in enumerate(phases):
        msg = rng.integers(0, 256, rs.k)
        cw = rs.encode(msg)
        n_strikes = rng.poisson(1.3 * flux[i])
        corrupt, mask = rad.inject(jax.random.fold_in(key, i), cw, int(n_strikes))
        dec, n_err, ok = rs.decode(corrupt)
        recovered = ok and np.array_equal(dec, msg)
        corrected += int(recovered)
        failed += int(not recovered)
        raw_bad = int(mask.sum())
        bits_before += raw_bad
        bits_after += 0 if recovered else raw_bad
        frames_data.append((mask, ok and recovered, corrected, failed,
                            bits_before, bits_after, int(n_strikes)))

    fig = plt.figure(figsize=(12.5, 7))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.1], width_ratios=[1.3, 1],
                          hspace=0.42, wspace=0.25)
    ax_flux = fig.add_subplot(gs[0, :])
    ax_grid = fig.add_subplot(gs[1, 0])
    ax_cnt = fig.add_subplot(gs[1, 1])

    def update(i):
        ax_flux.cla(); ax_grid.cla(); ax_cnt.cla()
        mask, recovered, corrected, failed, bb, ba, nst = frames_data[i]

        # flux with moving marker
        _glow_line(ax_flux, phases, flux, MAGENTA, lw=1.5)
        ax_flux.fill_between(phases, flux, 0, color=MAGENTA, alpha=0.1)
        ax_flux.axvline(phases[i], color=AMBER, lw=1.4)
        ax_flux.scatter([phases[i]], [flux[i]], s=60, color=AMBER,
                        edgecolors=FG, zorder=6)
        _style_axis(ax_flux, "particle flux over the orbit")
        ax_flux.set_xlim(0, 1); ax_flux.set_ylim(0, flux.max() * 1.15)
        ax_flux.set_xlabel("orbital phase"); ax_flux.set_ylabel("flux")

        # live codeword grid
        cmask = mask if recovered else np.zeros(rs.n, bool)
        st = _codeword_states(rs, mask & ~cmask, cmask)
        _draw_grid(ax_grid, st, rows, cols,
                   f"codeword #{i}  ·  {int(mask.sum())} errors  "
                   + ("→ ✓ repaired" if recovered else "→ ✗ lost"))
        ax_grid.set_title(ax_grid.get_title(),
                          color=(GREEN if recovered else ERROR),
                          fontsize=10, fontweight="bold")

        # counters
        ax_cnt.set_facecolor(PANEL)
        ax_cnt.axis("off")
        total = corrected + failed
        ber_b = bb / max(total * rs.n, 1)
        ber_a = ba / max(total * rs.n, 1)
        lines = [
            ("frames corrected", f"{corrected}", GREEN),
            ("frames lost", f"{failed}", ERROR),
            ("symbol-error rate (pre-FEC)", f"{ber_b:.2e}", MAGENTA),
            ("symbol-error rate (post-FEC)", f"{ber_a:.2e}", CYAN),
        ]
        for j, (lab, val, c) in enumerate(lines):
            y = 0.85 - j * 0.22
            ax_cnt.text(0.02, y, lab, color=FG, fontsize=10, transform=ax_cnt.transAxes)
            ax_cnt.text(0.98, y, val, color=c, fontsize=15, fontweight="bold",
                        ha="right", transform=ax_cnt.transAxes)
        ax_cnt.set_title("running tally", color=FG, fontsize=10, fontweight="bold")
        fig.suptitle("wasax · one orbit under radiation — Reed-Solomon holds the line",
                     fontsize=13, fontweight="bold", color=FG)
        return []

    anim = animation.FuncAnimation(fig, update, frames=n_frames,
                                   interval=1000 / fps, blit=False)
    anim.save(path, writer=animation.PillowWriter(fps=fps))
    plt.close(fig)
