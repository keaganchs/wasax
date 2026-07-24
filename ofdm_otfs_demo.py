"""OFDM vs OTFS -- an intuitive visual comparison.

Run with:  uv run python ofdm_otfs_demo.py

Produces, in ./output/:
  10_symbol_spread.png   one symbol: OFDM localizes, OTFS spreads everywhere
  11_channel_domains.png the channel: sparse in delay-Doppler, smeared in TF
  12_otfs_basis.gif      each delay-Doppler cell is a distinct 2-D wave
"""

from __future__ import annotations

import os

import jax

from wasax import modem, modem_viz

OUT = "output"
M, N = 16, 16  # M delay bins / subcarriers, N Doppler bins / time slots


def banner(msg: str) -> None:
    print(f"\033[38;5;39m▸ {msg}\033[0m", flush=True)


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    banner(f"JAX backend: {jax.default_backend()} · grid {M}×{N}")

    # ---- 1. A single symbol in each scheme ------------------------------
    banner("one symbol: OFDM (time-freq) vs OTFS (delay-Doppler)")
    l0, k0 = 6, 4  # where we place the lone symbol
    dd = modem.impulse(M, N, l0, k0)  # OTFS: symbol in delay-Doppler
    tf_ofdm = modem.impulse(M, N, l0, k0)  # OFDM: symbol in time-frequency
    tf_otfs = modem.isfft(dd)  # OTFS symbol lifted to time-frequency

    s_ofdm = modem.ofdm_tx(tf_ofdm)  # transmitted waveforms
    s_otfs = modem.otfs_tx(dd)

    modem_viz.symbol_spread(
        dd, tf_ofdm, tf_otfs, s_ofdm, s_otfs, N, f"{OUT}/10_symbol_spread.png"
    )

    # ---- 2. The doubly-dispersive channel in both domains ---------------
    banner("channel: sparse in delay-Doppler, smeared in time-frequency")
    paths = [
        (0, 0, 1.0),        # line-of-sight
        (4, 3, 0.6),        # a reflector: 4-bin delay, +3 Doppler
        (9, -4, 0.5 + 0.3j) # a fast scatterer: 9-bin delay, -4 Doppler
    ]
    h_dd = modem.channel_dd(M, N, paths)
    H_tf = modem.channel_tf(M, N, paths)
    modem_viz.channel_domains(h_dd, H_tf, paths, f"{OUT}/11_channel_domains.png")

    # ---- 3. Animated OTFS basis functions -------------------------------
    banner("animating OTFS basis functions (sweeping delay-Doppler cells)")
    modem_viz.animate_otfs_basis(modem.isfft, M, N, f"{OUT}/12_otfs_basis.gif", fps=6)

    banner("done — see ./output/10_*, 11_*, 12_*")
    for f in sorted(os.listdir(OUT)):
        if f[:2] in {"10", "11", "12"}:
            kb = os.path.getsize(os.path.join(OUT, f)) / 1024
            print(f"    {f:<28} {kb:8.0f} KB")


if __name__ == "__main__":
    main()
