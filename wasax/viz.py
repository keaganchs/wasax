"""Matplotlib visualisations for the wasax simulator.

A single dark theme + palette is shared across every figure so the gallery
reads as one coherent system.  All figures are returned so callers decide
whether to save PNGs or build animations.
"""

from __future__ import annotations

import numpy as np
from matplotlib import animation
from matplotlib import pyplot as plt
from matplotlib.collections import LineCollection

# ---- Shared theme --------------------------------------------------------
BG = "#0e1117"
PANEL = "#161b26"
FG = "#e6edf3"
GRID = "#2a3240"
# Categorical accents: cyan, magenta, amber, green -- distinct in both hue and
# lightness so they stay legible on the dark panel.
ACCENTS = ["#38bdf8", "#f472b6", "#fbbf24", "#4ade80"]
SEQ = "magma"  # perceptually-uniform sequential map for fields/spectrograms


def use_theme() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": BG,
            "axes.facecolor": PANEL,
            "savefig.facecolor": BG,
            "text.color": FG,
            "axes.labelcolor": FG,
            "axes.edgecolor": GRID,
            "xtick.color": FG,
            "ytick.color": FG,
            "grid.color": GRID,
            "axes.titlecolor": FG,
            "font.family": "DejaVu Sans",
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
        }
    )


def _style_axis(ax, title=None):
    ax.set_facecolor(PANEL)
    ax.grid(True, alpha=0.25, linewidth=0.6)
    for spine in ax.spines.values():
        spine.set_color(GRID)
    if title:
        ax.set_title(title, pad=8)


def _glow_line(ax, x, y, color, lw=1.8, label=None):
    """Draw a line with a soft neon glow (stacked translucent strokes)."""
    for w, a in [(lw + 5, 0.06), (lw + 3, 0.10), (lw + 1, 0.18)]:
        ax.plot(x, y, color=color, linewidth=w, alpha=a, solid_capstyle="round")
    ax.plot(x, y, color=color, linewidth=lw, label=label, solid_capstyle="round")


# ---- Static gallery ------------------------------------------------------
def oscillator_gallery(t, waves: dict, path: str):
    """Grid of oscillator waveforms, each with its own accent colour + glow."""
    use_theme()
    t = np.asarray(t)
    n = len(waves)
    ncols = 2
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(11, 2.1 * nrows))
    axes = np.atleast_1d(axes).ravel()
    show = t < min(t[-1], 0.01)  # ~first 10 ms so cycles are visible
    for i, (name, wave) in enumerate(waves.items()):
        ax = axes[i]
        c = ACCENTS[i % len(ACCENTS)]
        _glow_line(ax, t[show] * 1000, np.asarray(wave)[show], c)
        ax.axhline(0, color=GRID, lw=0.7)
        _style_axis(ax, name)
        ax.set_ylim(-1.15, 1.15)
        ax.set_xlabel("time (ms)")
    for j in range(n, len(axes)):
        axes[j].axis("off")
    fig.suptitle("wasax · oscillator bank", fontsize=15, fontweight="bold", color=FG)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def signal_lab(t, signal, freqs, db, env, path: str):
    """A 3-panel 'signal lab': enveloped waveform, spectrum, phase portrait."""
    use_theme()
    t = np.asarray(t)
    signal = np.asarray(signal)
    fig = plt.figure(figsize=(12, 6.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1], hspace=0.35, wspace=0.22)

    ax0 = fig.add_subplot(gs[0, :])
    _glow_line(ax0, t * 1000, signal, ACCENTS[0], lw=1.4)
    ax0.plot(t * 1000, np.asarray(env), color=ACCENTS[2], lw=1.2, alpha=0.9, ls="--")
    ax0.plot(t * 1000, -np.asarray(env), color=ACCENTS[2], lw=1.2, alpha=0.9, ls="--")
    _style_axis(ax0, "plucked voice · signal + ADSR envelope")
    ax0.set_xlabel("time (ms)")

    ax1 = fig.add_subplot(gs[1, 0])
    freqs = np.asarray(freqs)
    db = np.asarray(db)
    mask = freqs < 6000
    _glow_line(ax1, freqs[mask], db[mask], ACCENTS[1], lw=1.3)
    ax1.fill_between(freqs[mask], db[mask], -120, color=ACCENTS[1], alpha=0.12)
    _style_axis(ax1, "magnitude spectrum")
    ax1.set_xlabel("frequency (Hz)")
    ax1.set_ylabel("dB")
    ax1.set_ylim(-120, 4)

    ax2 = fig.add_subplot(gs[1, 1])
    # phase portrait: signal vs its time-derivative, coloured by time
    deriv = np.gradient(signal)
    deriv /= np.max(np.abs(deriv) + 1e-9)
    pts = np.array([signal, deriv]).T.reshape(-1, 1, 2)
    segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
    lc = LineCollection(segs, cmap=SEQ, linewidth=1.1, alpha=0.9)
    lc.set_array(np.linspace(0, 1, len(segs)))
    ax2.add_collection(lc)
    ax2.set_xlim(-1.1, 1.1)
    ax2.set_ylim(-1.1, 1.1)
    _style_axis(ax2, "phase portrait (x vs ẋ)")
    ax2.set_xlabel("amplitude")

    fig.suptitle("wasax · signal lab", fontsize=15, fontweight="bold", color=FG)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def string_spacetime(frames, path: str):
    """A space-time (waterfall) heatmap of the vibrating string."""
    use_theme()
    frames = np.asarray(frames)
    fig, ax = plt.subplots(figsize=(11, 5))
    vmax = np.max(np.abs(frames)) + 1e-9
    im = ax.imshow(
        frames,
        aspect="auto",
        cmap="magma",
        origin="lower",
        vmin=-vmax,
        vmax=vmax,
        extent=(0, 1, 0, frames.shape[0]),
        interpolation="bilinear",
    )
    _style_axis(ax, "vibrating string · space-time diagram")
    ax.set_xlabel("position along string")
    ax.set_ylabel("time step →")
    cb = fig.colorbar(im, ax=ax, pad=0.01)
    cb.set_label("displacement", color=FG)
    cb.ax.yaxis.set_tick_params(color=FG)
    plt.setp(cb.ax.get_yticklabels(), color=FG)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ---- Animations ----------------------------------------------------------
def animate_string(frames, path: str, fps: int = 30, stride: int = 1):
    """Animated GIF of the string oscillating, with a fading motion trail."""
    use_theme()
    frames = np.asarray(frames)[::stride]
    n_frames, n = frames.shape
    x = np.linspace(0, 1, n)
    vmax = np.max(np.abs(frames)) * 1.15 + 1e-9

    fig, ax = plt.subplots(figsize=(10, 4))
    _style_axis(ax, "wasax · plucked string (wave equation)")
    ax.set_xlim(0, 1)
    ax.set_ylim(-vmax, vmax)
    ax.set_xlabel("position")
    ax.axhline(0, color=GRID, lw=0.7)

    n_trail = 6
    trail = [ax.plot([], [], color=ACCENTS[0], lw=1.5)[0] for _ in range(n_trail)]
    (glow,) = ax.plot([], [], color=ACCENTS[0], lw=7, alpha=0.15)

    def update(i):
        glow.set_data(x, frames[i])
        for k, line in enumerate(trail):
            j = max(0, i - k * 2)
            line.set_data(x, frames[j])
            line.set_alpha(0.9 * (1 - k / n_trail) ** 2 + 0.1)
        return [glow, *trail]

    anim = animation.FuncAnimation(
        fig, update, frames=n_frames, interval=1000 / fps, blit=True
    )
    anim.save(path, writer=animation.PillowWriter(fps=fps))
    plt.close(fig)


def animate_membrane(frames, path: str, fps: int = 30, stride: int = 1):
    """Animated GIF of the 2-D drum membrane as a glowing heatmap."""
    use_theme()
    frames = np.asarray(frames)[::stride]
    vmax = np.max(np.abs(frames)) * 0.8 + 1e-9

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.set_xticks([])
    ax.set_yticks([])
    _style_axis(ax, "wasax · drum membrane (2-D wave equation)")
    im = ax.imshow(
        frames[0], cmap="magma", vmin=-vmax, vmax=vmax, interpolation="bilinear"
    )

    def update(i):
        im.set_data(frames[i])
        return [im]

    anim = animation.FuncAnimation(
        fig, update, frames=len(frames), interval=1000 / fps, blit=True
    )
    anim.save(path, writer=animation.PillowWriter(fps=fps))
    plt.close(fig)
