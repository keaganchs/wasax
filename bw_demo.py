"""Bandwidth of recent (2026) waveform methods + simulation diagnostics.

Run with:  uv run python bw_demo.py

Produces, in ./output/:
  40_psd_bandwidth.png       computed PSD + 99% occupied bandwidth
  41_spectral_efficiency.png SE (incl. AFDM-FTN) + real 6G carrier bandwidths
  42_diagnostics.png         PAPR CCDF + a diagnostics summary table

Recent methods surveyed (2026):
  * AFDM  -- affine (chirp) FDM, 6G/ISAC candidate.
  * AFDM-FTN -- faster-than-Nyquist AFDM (arXiv:2607.12510), packs more bits
                into the same bandwidth via compression factor alpha.
  * Real 6G bandwidth: 400 MHz carrier at MWC 2026 (3GPP Rel-20 study);
    sub-THz 1-30 GHz per carrier (~97 GHz allocated, 100-300 GHz).
"""

from __future__ import annotations

import os

import jax

from wasax import bw_viz

OUT = "output"


def banner(msg: str) -> None:
    print(f"\033[38;5;39m▸ {msg}\033[0m", flush=True)


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    banner(f"JAX backend: {jax.default_backend()}")

    banner("computing PSD + occupied bandwidth (OFDM / OTFS / AFDM)")
    bws = bw_viz.psd_bandwidth_figure(f"{OUT}/40_psd_bandwidth.png")
    for k, v in bws.items():
        print(f"    {k:6s} 99% occupied BW = {v:.3f} × Fs")

    banner("spectral efficiency (incl. AFDM-FTN) + real 6G carrier bandwidths")
    bw_viz.spectral_efficiency_figure(f"{OUT}/41_spectral_efficiency.png")

    banner("diagnostics: PAPR CCDF + summary table")
    bw_viz.diagnostics_figure(f"{OUT}/42_diagnostics.png", bws)

    banner("done — see ./output/40_*, 41_*, 42_*")
    for f in sorted(os.listdir(OUT)):
        if f[:2] in {"40", "41", "42"}:
            kb = os.path.getsize(os.path.join(OUT, f)) / 1024
            print(f"    {f:<28} {kb:8.0f} KB")


if __name__ == "__main__":
    main()
