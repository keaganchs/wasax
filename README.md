# wasax

A **wa**veform **s**imulator in J**AX** — synthesis + wave-equation physics,
with a matplotlib visualization gallery. Everything numeric is pure JAX:
`jit`-compiled, `vmap`-vectorized, and time-stepped with `lax.scan`.

## Quick start

```bash
uv run python demo.py          # full-quality gallery → ./output/
uv run python demo.py --fast   # quick low-res smoke test
```

## What it does

**Synthesis engine** (`wasax/synth.py`) — pure-JAX oscillators (sine, square,
saw, triangle), 2-operator **FM synthesis**, additive/Fourier saw built with
`vmap` over harmonics, an **ADSR envelope**, a one-pole IIR low-pass filter
(`lax.scan`), and polyphonic chords via `vmap` over voices.

**Wave-equation physics** (`wasax/pde.py`) — the classical wave equation
integrated with an explicit leapfrog finite-difference scheme, the whole time
loop compiled into a single `lax.scan`:

- **1-D vibrating string** with fixed ends — pluck it and watch two waves
  counter-propagate, reflect, and invert (the d'Alembert solution).
- **2-D drum membrane** with a fixed rim — strike it off-center and watch a
  ring wave expand and interfere.

**Visualizations** (`wasax/viz.py`) — a cohesive dark neon theme:

| file | what |
|------|------|
| `01_oscillators.png` | the oscillator bank, each waveform with a glow |
| `02_signal_lab.png` | plucked voice + ADSR, FM spectrum, phase portrait |
| `03_string_spacetime.png` | string displacement as a space-time heatmap |
| `04_string.gif` | the string vibrating, with a fading motion trail |
| `05_membrane.gif` | the 2-D drum membrane as a glowing heatmap |

## OFDM vs OTFS

```bash
uv run python ofdm_otfs_demo.py   # → output/10_*, 11_*, 12_*
```

An intuitive, side-by-side look at the two waveforms. The whole story is
*which plane the data sits in*:

- **OFDM** places each symbol on the **time-frequency** grid — a symbol is
  *localized* (one subcarrier, one OFDM symbol).
- **OTFS** places each symbol in the **delay-Doppler** grid, then the ISFFT
  spreads it across the *entire* time-frequency plane as a 2-D wave — so every
  symbol sees the whole channel and gets full time+frequency diversity.

| file | what |
|------|------|
| `10_symbol_spread.png` | one symbol: OFDM lights 1 cell / 1 slot; OTFS fills every cell & the whole frame |
| `11_channel_domains.png` | the same doubly-dispersive channel — **3 sparse taps** in delay-Doppler, a smeared time-varying surface in time-frequency |
| `12_otfs_basis.gif` | sweep a delay-Doppler cell; each one is a distinct 2-D wave in time-frequency (delay → frequency, Doppler → tilt) |

The transforms (`wasax/modem.py`) are the real ISFFT/SFFT (verified unitary and
inverse-consistent) plus a Heisenberg transform (the OFDM modulator) and a
sparse doubly-dispersive channel model.

### High-speed train: Doppler dispersion in 3-D

```bash
uv run python hst_demo.py   # → output/20_*, 21_*, 22_*
```

A geometric high-speed-train channel (`wasax/hst.py`): the train runs along a
track past a gNB, with reflectors at different angles. Only the train moves, so
each path's Doppler is `(v/λ)·cos(φ_p)` — forward rays get `+f_d,max`, backward
rays get `−f_d,max`, giving a wide **Doppler spread**. The illustrative scenario
is mmWave (28 GHz), 500 km/h → `f_d,max ≈ 13 kHz`, normalized Doppler `ε ≈ 0.43`.

| file | what |
|------|------|
| `20_hst_scenario.png` | top-view geometry (train, gNB, rays) + the classic Doppler S-curve |
| `21_dispersion_3d.png` | **3-D**: OFDM's frequency channel `\|H[m,m′]\|` smeared into off-diagonal ICI ridges, vs OTFS's few sharp, separated delay-Doppler taps |
| `22_hst_pass.gif` | the train passing the gNB — OTFS taps slide along Doppler (the S-curve) but stay sharp, while OFDM stays a smeared ICI mess |

The point: the same Doppler spread that couples every OFDM subcarrier (ICI,
here ~1 dB SIR) is just a handful of clean taps for OTFS.

## Radiation faults in space + forward error correction

```bash
uv run python rad_demo.py   # → output/30_*, 31_*, 32_*, 33_*
```

A satellite in low Earth orbit gets its memory flipped by radiation (galactic
cosmic rays + the trapped-particle South Atlantic Anomaly). `wasax/rad.py`
implements a **real Reed-Solomon codec** over GF(256) — the CCSDS deep-space
standard `RS(255,223)`, correcting up to `t = 16` symbol errors per codeword —
verified to recover 100% of ≤16-error cases and detect (never silently
miscorrect) beyond that. Radiation strikes are a Poisson process whose rate
spikes over the SAA; each strike is a single-event upset (1 symbol) or a
multi-bit-upset burst (adjacent symbols).

| file | what |
|------|------|
| `30_rad_scenario.png` | the orbit, the SAA hotspot, and the particle-flux profile with SEU/MBU strikes |
| `31_fec_repair.png` | a codeword as a symbol grid: encoded → hit by radiation → Reed-Solomon repair (12 errors recovered; 21 flagged uncorrectable) |
| `32_coding_gain.png` | codeword failure rate vs raw error rate — the FEC "cliff", with Monte-Carlo decodes landing on the RS theory curve |
| `33_orbit_pass.gif` | one orbit: strikes spike over the SAA, RS corrects the drizzle, and gets overwhelmed only at the very peak (live BER before/after) |

Reed-Solomon is symbol-based, so it shrugs off the *bursts* that a single ion
track produces — exactly why it (and its LDPC/turbo successors) guard
spacecraft data.

## Bandwidth of recent (2026) waveform methods + diagnostics

```bash
uv run python bw_demo.py   # → output/40_*, 41_*, 42_*
```

Surveys recent methods and shows what "bandwidth" actually means for them.
`wasax/afdm.py` implements **AFDM** (Affine Frequency Division Multiplexing — a
chirp/IDAFT-based waveform, a 2026 6G/ISAC candidate) and computes real
diagnostics from the simulation.

The honest finding, straight from the computed spectra:

| file | what |
|------|------|
| `40_psd_bandwidth.png` | computed Welch PSD + 99% occupied bandwidth. With the *same* 56/256 guard bins, OFDM/OTFS leave clean guard bands (0.78×Fs) but **AFDM's chirps fill the whole band (0.99×Fs)** |
| `41_spectral_efficiency.png` | OFDM/OTFS/AFDM share the band (same SE); **AFDM-FTN** (faster-than-Nyquist, α=0.7) packs ×1.43 more into it; and raw 6G carriers scale 20 MHz → 100 MHz → **400 MHz (MWC 2026)** → sub-THz 1–30 GHz |
| `42_diagnostics.png` | PAPR CCDF + summary table: OFDM ≈ OTFS ≈ AFDM all suffer ~10.7 dB PAPR (AFDM does **not** fix it), vs ~4.9 dB for RRC single-carrier |

Recent methods surveyed (searched July 2026): **AFDM-FTN** (arXiv:2607.12510),
**AFDM for ISAC** (ScienceDirect S2214914726000061), the **Ericsson–Qualcomm
400 MHz** carrier at MWC 2026 (3GPP Rel-20), and **sub-THz** 6G bands.

## uNOW + DDAM (two more recent 6G methods)

```bash
uv run python unow_ddam_demo.py   # → output/60_*, 61_*, 62_*
```

**uNOW** (Unified Non-Orthogonal Waveform, `wasax/unow.py`) — a DFT-s-OFDM
enhancement (π/2-BPSK + frequency-domain spectral shaping) built for **low
PAPR**, which is what matters at mmWave/sub-THz where power amplifiers are
non-linear. Verified ordering from the sim: OFDM 10.2 dB → DFT-s-OFDM 7.4 dB →
**uNOW 6.6 dB** back-off (CCDF 10⁻³) — 3.5 dB less amplifier back-off than OFDM.

**DDAM** (Delay-Doppler Alignment Modulation, `wasax/ddam.py`) — a massive-MIMO
method (Xiao & Zeng): with many more antennas than paths, per-path delay +
Doppler pre-compensation and path-based beamforming **collapse a
doubly-dispersive channel into a single time-invariant, ISI-free tap**. No CP,
no equaliser. Verified: 5 taps → 1 tap; residual ISI −14 dB (M=4) → −50 dB
(M=256), i.e. the M ≫ L requirement.

| file | what |
|------|------|
| `60_unow_papr.png` | uNOW PAPR CCDF (vs OFDM / DFT-s-OFDM) + FDSS-shaped spectrum + signal envelope |
| `61_ddam_channel.png` | the doubly-dispersive channel (many rippling taps) collapsing to one static tap after DDAM, plus the array's per-path beams |
| `62_ddam_diagnostics.png` | residual ISI vs antenna count (M ≫ L), and the delay-Doppler footprint collapsing to a point |

Sources: [uNOW (DFT-s-OFDM enhancement)](https://ieeexplore.ieee.org/document/9978001/),
[Low-PAPR 6G Waveform (IEICE 2025)](https://ieeexplore.ieee.org/document/11062512/),
[DDAM for sparse massive MIMO (arXiv:2309.00792)](https://arxiv.org/abs/2309.00792),
[OTFS with DDAM (arXiv:2407.05641)](https://arxiv.org/pdf/2407.05641).

## Layout

```
wasax/
  synth.py      # JAX oscillators, FM, envelopes, filters, chords
  pde.py        # 1-D string & 2-D membrane wave-equation solvers + spectrum
  viz.py        # shared theme + static figures + GIF animations
  modem.py      # OFDM/OTFS transforms (ISFFT/SFFT, Heisenberg) + channel
  modem_viz.py  # OFDM-vs-OTFS figures + basis-function animation
  hst.py        # geometric high-speed-train channel + OFDM ICI matrix
  hst_viz.py    # HST geometry, Doppler S-curve, 3-D dispersion figures
  rad.py        # Reed-Solomon RS(255,223) codec + radiation strike model
  rad_viz.py    # orbit scenario, FEC-repair grid, coding-gain, orbit animation
  afdm.py       # AFDM (DAFT) waveform + PSD/occupied-BW/PAPR diagnostics
  bw_viz.py     # bandwidth, spectral-efficiency, and diagnostics figures
  unow.py       # uNOW / DFT-s-OFDM (π/2-BPSK + FDSS) low-PAPR waveform
  ddam.py       # DDAM massive-MIMO delay-Doppler alignment + steering/beams
  unow_ddam_viz.py   # uNOW PAPR + DDAM channel-collapse figures
demo.py             # renders the synth/PDE gallery into ./output/
ofdm_otfs_demo.py   # renders the OFDM-vs-OTFS comparison into ./output/
hst_demo.py         # renders the high-speed-train 3-D comparison into ./output/
rad_demo.py         # renders the radiation + FEC visualisations into ./output/
bw_demo.py          # renders the recent-waveform bandwidth diagnostics
unow_ddam_demo.py   # renders the uNOW + DDAM visualisations
```

Runs on CPU out of the box; install a CUDA `jaxlib` to use a GPU.
