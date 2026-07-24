"""wasax demo -- generate the full gallery of images and animations.

Run with:  uv run python demo.py  [--fast]

``--fast`` shrinks the simulations/animations for a quick smoke test.
"""

from __future__ import annotations

import argparse
import os
import time

import jax

from wasax import pde, synth, viz

SAMPLE_RATE = 44100
OUT = "output"


def banner(msg: str) -> None:
    print(f"\033[38;5;39m▸ {msg}\033[0m", flush=True)


def main(fast: bool = False) -> None:
    os.makedirs(OUT, exist_ok=True)
    banner(f"JAX backend: {jax.default_backend()} · devices: {jax.devices()}")
    t0 = time.time()

    # ---- 1. Oscillator bank -------------------------------------------
    banner("synthesising oscillator bank")
    t = synth.timebase(0.02, SAMPLE_RATE)  # 20 ms
    waves = {
        "sine · 440 Hz": synth.sine(t, 440),
        "square · 220 Hz": synth.square(t, 220),
        "sawtooth · 220 Hz": synth.sawtooth(t, 220),
        "triangle · 330 Hz": synth.triangle(t, 330),
        "FM bell · 330 Hz": synth.fm(t, 330, ratio=2.0, index=6.0),
        "additive saw · 220 Hz (40 partials)": synth.band_limited_saw(t, 220, 40),
    }
    viz.oscillator_gallery(t, waves, f"{OUT}/01_oscillators.png")

    # ---- 2. Signal lab: a plucked chord --------------------------------
    banner("building plucked voice + spectrum + phase portrait")
    tv = synth.timebase(1.0, SAMPLE_RATE)
    voice = synth.pluck(tv, 220.0, ratio=1.5, index=6.0)
    env = synth.adsr(tv.shape[0], attack=0.01, decay=0.25, sustain=0.35, release=0.5)
    freqs, db = pde.spectrum(voice, SAMPLE_RATE)
    viz.signal_lab(tv, voice, freqs, db, env, f"{OUT}/02_signal_lab.png")

    # A little polyphony to prove vmap works over voices.
    a_minor = [220.0, 261.63, 329.63]  # A3, C4, E4
    _ = synth.chord(tv, a_minor)  # exercised for correctness

    # ---- 3. 1-D string wave equation -----------------------------------
    banner("simulating plucked string (1-D wave equation)")
    n_pts = 240 if fast else 400
    n_steps = 600 if fast else 1800
    u0 = pde.pluck_initial(n_pts, position=0.28, width=0.05)
    frames = pde.simulate_string(u0, n_steps, save_every=4)
    frames.block_until_ready()
    viz.string_spacetime(frames, f"{OUT}/03_string_spacetime.png")
    viz.animate_string(frames, f"{OUT}/04_string.gif", fps=30)

    # ---- 4. 2-D drum membrane wave equation ----------------------------
    banner("simulating drum membrane (2-D wave equation)")
    grid = 96 if fast else 140
    m_steps = 400 if fast else 900
    m0 = pde.strike_initial(grid, cx=0.35, cy=0.6, width=0.05)
    mframes = pde.simulate_membrane(m0, m_steps, save_every=3)
    mframes.block_until_ready()
    stride = 2 if fast else 1
    viz.animate_membrane(mframes, f"{OUT}/05_membrane.gif", fps=30, stride=stride)

    dt = time.time() - t0
    banner(f"done in {dt:.1f}s — see ./{OUT}/")
    for f in sorted(os.listdir(OUT)):
        size = os.path.getsize(os.path.join(OUT, f)) / 1024
        print(f"    {f:<28} {size:8.0f} KB")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fast", action="store_true", help="quick, low-res run")
    args = p.parse_args()
    main(fast=args.fast)
