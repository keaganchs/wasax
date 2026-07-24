"""DDAM -- Delay-Doppler Alignment Modulation (Xiao & Zeng).

A massive-MIMO / mmWave idea: when the base station has many more antennas ``M``
than the channel has resolvable paths ``L``, the large array can point a
separate beam at each path.  DDAM then pre-compensates every path's *delay* and
*Doppler* at the transmitter and uses path-based (MRT) beamforming, so all paths
arrive **aligned in time and stationary** -- the doubly-dispersive channel
collapses to a single time-invariant, ISI-free tap.  No CP, no equaliser.

We model a downlink to a single-antenna user.  For path ``l`` (delay ``τ_l``,
Doppler ``ν_l``, gain ``g_l``, angle ``θ_l``) the TX array response is the
steering vector ``a(θ_l)``.  The transmitter sends, per path, a delay- and
Doppler-pre-compensated, MRT-beamformed copy of the stream; the spatial
inner product ``a(θ_l)ᵀ a(θ_l')*`` is ≈1 on the diagonal and ≈0 off it once
``M ≫ L``.

References (2024-26): arXiv:2309.00792 (DDAM for sparse massive MIMO),
arXiv:2407.05641 (OTFS with DDAM), "Rethinking Waveform for 6G".
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

TWO_PI = 2.0 * np.pi


def steering(theta, M: int):
    """Half-wavelength ULA steering vector (unit-norm), shape ``(M,)``."""
    m = jnp.arange(M)
    return jnp.exp(1j * jnp.pi * m * jnp.sin(theta)) / jnp.sqrt(M)


def spatial_corr(thetas, M: int):
    """``L×L`` matrix ``ρ[l,l'] = a(θ_l)ᵀ conj(a(θ_l'))`` (≈ identity for M≫L)."""
    A = jax.vmap(lambda th: steering(th, M))(jnp.asarray(thetas))  # (L, M)
    return A @ jnp.conj(A).T


def default_paths():
    """A sparse mmWave channel: 5 paths at distinct angles/delays/Dopplers."""
    delays = jnp.array([0, 3, 7, 11, 16])                  # samples
    dopplers = jnp.array([0.02, -0.03, 0.05, -0.045, 0.01])  # normalized (cyc/sample)
    gains = jnp.array([1.0, 0.7 + 0.2j, -0.6 + 0.3j, 0.5 - 0.4j, 0.45 + 0.1j])
    thetas = jnp.array([0.0, 0.5, -0.6, 1.0, -1.1])        # radians (broadside=0)
    return delays, dopplers, gains, thetas


# --------------------------------------------------------------------------
# Effective delay-time channel  h(n, τ)  seen by the user.
# --------------------------------------------------------------------------
def baseline_channel(paths, T: int):
    """Conventional single-stream channel: doubly-dispersive (multi-tap, and
    time-varying through the per-path Doppler).  Returns ``(T, Dmax+1)``."""
    delays, dopplers, gains, _ = paths
    D = int(jnp.max(delays))
    n = jnp.arange(T)[:, None]
    h = jnp.zeros((T, D + 1), dtype=jnp.complex64)
    for l in range(delays.shape[0]):
        col = jnp.exp(1j * TWO_PI * dopplers[l] * n[:, 0]) * gains[l]
        h = h.at[:, int(delays[l])].add(col)
    return h


def ddam_channel(paths, T: int, M: int):
    """Effective channel after DDAM delay+Doppler pre-comp and path beamforming.

    The diagonal (matched) terms land on a single tap at ``τ = Dmax`` and are
    time-invariant; off-diagonal spatial leakage (∝ ρ_{l,l'}) leaves small
    residual taps that vanish as ``M → ∞``.  Returns ``(T, Dmax+1)``.
    """
    delays, dopplers, gains, thetas = paths
    L = delays.shape[0]
    D = int(jnp.max(delays))
    rho = np.asarray(spatial_corr(thetas, M))
    delays = np.asarray(delays); dopplers = np.asarray(dopplers)
    gains = np.asarray(gains)
    n = np.arange(T)
    h = np.zeros((T, D + 1), dtype=np.complex128)
    # per-path phase pre-comp so the aligned taps add coherently (MRT)
    psi = -np.angle(gains * np.exp(1j * TWO_PI * dopplers * D))
    for l in range(L):
        kappa_l = D - delays[l]           # delay pre-comp for the RX-side path l
        for lp in range(L):
            # TX beam for path lp reaches RX path l with spatial gain rho[l, lp]
            tap = int(delays[l] + (D - delays[lp]))
            if tap > D:
                continue
            phase_t = np.exp(1j * TWO_PI * (dopplers[l] - dopplers[lp]) * n)
            const = (gains[l] * rho[l, lp]
                     * np.exp(1j * TWO_PI * dopplers[lp] * (delays[l] + (D - delays[lp])))
                     * np.exp(1j * psi[lp]))
            h[:, tap] += const * phase_t
    return jnp.asarray(h)


def residual_isr_db(paths, M: int) -> float:
    """Residual-interference-to-signal ratio (dB): power off the aligned tap."""
    delays = np.asarray(paths[0])
    D = int(delays.max())
    h = np.abs(np.asarray(ddam_channel(paths, 64, M))) ** 2
    sig = h[:, D].mean()
    resid = (h.sum(axis=1) - h[:, D]).mean()
    return 10 * np.log10(resid / (sig + 1e-15) + 1e-15)


def beam_pattern(thetas, M: int, grid=721):
    """MRT array gain (dB) vs angle for beams pointed at each path."""
    ang = np.linspace(-np.pi / 2, np.pi / 2, grid)
    A = np.asarray(jax.vmap(lambda th: steering(th, M))(jnp.asarray(ang)))  # (grid, M)
    patterns = []
    for th in np.asarray(thetas):
        w = np.asarray(steering(float(th), M))          # beam toward this path
        g = np.abs(A @ np.conj(w)) ** 2
        patterns.append(10 * np.log10(g / g.max() + 1e-6))
    return ang, patterns
