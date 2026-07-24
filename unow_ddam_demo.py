"""uNOW (low-PAPR waveform) and DDAM (delay-Doppler alignment), visualised.

Run with:  uv run python unow_ddam_demo.py

Produces, in ./output/:
  60_unow_papr.png        uNOW PAPR CCDF + spectrum + envelope
  61_ddam_channel.png     doubly-dispersive channel collapsing to one tap + beams
  62_ddam_diagnostics.png residual ISI vs antennas + delay-Doppler collapse
"""

from __future__ import annotations

import os

import jax

from wasax import unow_ddam_viz as v

OUT = "output"


def banner(msg: str) -> None:
    print(f"\033[38;5;39m▸ {msg}\033[0m", flush=True)


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    banner(f"JAX backend: {jax.default_backend()}")

    banner("uNOW: peak-to-average power, spectrum, envelope")
    backoffs = v.unow_figure(f"{OUT}/60_unow_papr.png")
    for k, b in backoffs.items():
        print(f"    {k:12s} amplifier back-off ≈ {b:.2f} dB")

    banner("DDAM: doubly-dispersive channel → one static ISI-free tap")
    v.ddam_channel_figure(f"{OUT}/61_ddam_channel.png", M=128)

    banner("DDAM diagnostics: residual ISI vs antennas, delay-Doppler collapse")
    v.ddam_diagnostics_figure(f"{OUT}/62_ddam_diagnostics.png")

    banner("done — see ./output/60_*, 61_*, 62_*")
    for f in sorted(os.listdir(OUT)):
        if f[:2] in {"60", "61", "62"}:
            kb = os.path.getsize(os.path.join(OUT, f)) / 1024
            print(f"    {f:<26} {kb:8.0f} KB")


if __name__ == "__main__":
    main()
