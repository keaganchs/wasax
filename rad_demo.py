"""Radiation-induced faults + forward error correction, visualised.

Run with:  uv run python rad_demo.py

Produces, in ./output/:
  30_rad_scenario.png    satellite orbit through the SAA + particle flux
  31_fec_repair.png      an RS(255,223) codeword hit by radiation, then repaired
  32_coding_gain.png     codeword failure rate vs raw error rate (the FEC cliff)
  33_orbit_pass.gif      an orbit pass: strikes spike, FEC holds, then breaks
"""

from __future__ import annotations

import os

import jax

from wasax import rad, rad_viz

OUT = "output"


def banner(msg: str) -> None:
    print(f"\033[38;5;39m▸ {msg}\033[0m", flush=True)


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    rs = rad.ReedSolomon(255, 223)
    banner(f"JAX backend: {jax.default_backend()} · "
           f"RS({rs.n},{rs.k}), corrects up to t={rs.t} symbols/codeword")

    banner("orbit scenario: SAA + galactic cosmic rays")
    rad_viz.scenario_figure(f"{OUT}/30_rad_scenario.png")

    banner("FEC repair: a codeword hit by SEUs/MBUs, then Reed-Solomon decode")
    rad_viz.fec_repair_figure(rs, f"{OUT}/31_fec_repair.png")

    banner("coding gain: Monte-Carlo + theory (the FEC cliff)")
    rad_viz.coding_gain_figure(rs, f"{OUT}/32_coding_gain.png")

    banner("animating one orbit pass (live decode + running BER)")
    rad_viz.animate_orbit(rs, f"{OUT}/33_orbit_pass.gif", fps=10, n_frames=90)

    banner("done — see ./output/30_*, 31_*, 32_*, 33_*")
    for f in sorted(os.listdir(OUT)):
        if f[:2] in {"30", "31", "32", "33"}:
            kb = os.path.getsize(os.path.join(OUT, f)) / 1024
            print(f"    {f:<24} {kb:8.0f} KB")


if __name__ == "__main__":
    main()
