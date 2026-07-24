"""High-speed-train Doppler dispersion: OFDM vs OTFS in 3-D.

Run with:  uv run python hst_demo.py

Produces, in ./output/:
  20_hst_scenario.png     train/gNB geometry + the Doppler S-curve
  21_dispersion_3d.png    3-D: OFDM ICI surface  vs  OTFS delay-Doppler taps
  22_hst_pass.gif         the train passing the gNB, both 3-D channels live
"""

from __future__ import annotations

import os

import jax

from wasax import hst, hst_viz

OUT = "output"
N = 64          # subcarriers
DF = 30e3       # subcarrier spacing, Hz
X_SNAP = -80.0  # train position for the static snapshots (approaching gNB)


def banner(msg: str) -> None:
    print(f"\033[38;5;39m▸ {msg}\033[0m", flush=True)


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    sc = hst.make_scenario(v_kmh=500, fc=28e9, d_min=30.0)
    banner(f"JAX backend: {jax.default_backend()} · "
           f"500 km/h @ 28 GHz → f_d,max ≈ {sc.fd_max / 1e3:.1f} kHz, "
           f"ε_max ≈ {hst.normalized_doppler(sc, DF):.2f}")

    banner("scenario geometry + Doppler S-curve")
    hst_viz.scenario_figure(sc, X_SNAP, DF, f"{OUT}/20_hst_scenario.png")

    banner("3-D Doppler dispersion: OFDM ICI surface vs OTFS delay-Doppler taps")
    hst_viz.dispersion_3d(sc, X_SNAP, N, DF, f"{OUT}/21_dispersion_3d.png")

    banner("animating the train passing the gNB (both 3-D channels live)")
    hst_viz.animate_pass(sc, N, DF, f"{OUT}/22_hst_pass.gif", fps=12, n_frames=48)

    banner("done — see ./output/20_*, 21_*, 22_*")
    for f in sorted(os.listdir(OUT)):
        if f[:2] in {"20", "21", "22"}:
            kb = os.path.getsize(os.path.join(OUT, f)) / 1024
            print(f"    {f:<26} {kb:8.0f} KB")


if __name__ == "__main__":
    main()
