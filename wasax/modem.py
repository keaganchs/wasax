"""OFDM vs OTFS: the transforms that place data in different domains.

The whole intuition lives in *which plane the data symbols sit in*:

* **OFDM** puts each symbol on the **time-frequency** grid (one subcarrier,
  one OFDM symbol).  A symbol is *localized*.
* **OTFS** puts each symbol on the **delay-Doppler** grid, then spreads it
  across the *entire* time-frequency plane with the ISFFT.  A symbol is
  *spread everywhere* -> it sees the whole channel -> full diversity.

Grid convention: ``M`` delay bins ( = subcarriers), ``N`` Doppler bins
( = time slots).  A delay-Doppler array has shape ``(M, N)`` with axis 0 =
delay ``l`` and axis 1 = Doppler ``k``.  A time-frequency array has the same
shape with axis 0 = subcarrier ``m`` and axis 1 = time slot ``n``.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp


# --------------------------------------------------------------------------
# The two OTFS transforms (both unitary, so energy is preserved).
# --------------------------------------------------------------------------
@jax.jit
def isfft(x_dd: jax.Array) -> jax.Array:
    """Inverse Symplectic FFT: delay-Doppler  ->  time-frequency.

    FFT along the delay axis, IFFT along the Doppler axis.  A single point in
    delay-Doppler becomes a full-grid 2-D complex exponential in time-freq.
    """
    return jnp.fft.fft(jnp.fft.ifft(x_dd, axis=1, norm="ortho"), axis=0, norm="ortho")


@jax.jit
def sfft(x_tf: jax.Array) -> jax.Array:
    """Symplectic FFT: time-frequency  ->  delay-Doppler (inverse of isfft).

    Inverts ``isfft`` axis-for-axis: IFFT along the delay axis undoes the FFT,
    FFT along the Doppler axis undoes the IFFT.
    """
    return jnp.fft.fft(jnp.fft.ifft(x_tf, axis=0, norm="ortho"), axis=1, norm="ortho")


# --------------------------------------------------------------------------
# Heisenberg transform: time-frequency grid  ->  transmitted time waveform.
# This is just the OFDM modulator (one IFFT per time slot, concatenated).
# --------------------------------------------------------------------------
@jax.jit
def heisenberg(x_tf: jax.Array) -> jax.Array:
    """Turn a time-frequency grid into one continuous time-domain waveform."""
    per_slot = jnp.fft.ifft(x_tf, axis=0, norm="ortho")  # (M, N): time within slot
    return per_slot.T.reshape(-1)  # concat slots -> length M*N


def ofdm_tx(x_tf: jax.Array) -> jax.Array:
    """OFDM: data already lives on the time-frequency grid -> waveform."""
    return heisenberg(x_tf)


def otfs_tx(x_dd: jax.Array) -> jax.Array:
    """OTFS: data lives in delay-Doppler; ISFFT lifts it to TF, then modulate."""
    return heisenberg(isfft(x_dd))


# --------------------------------------------------------------------------
# Doubly-dispersive channel: a few paths, each with delay + Doppler + gain.
# --------------------------------------------------------------------------
def channel_dd(M: int, N: int, paths) -> jax.Array:
    """Sparse delay-Doppler channel: one spike per path. Shape ``(M, N)``.

    ``paths`` is an iterable of ``(delay_bin, doppler_bin, complex_gain)``.
    In this domain the channel is compact and essentially stationary -- the
    reason OTFS is nice to equalize.
    """
    h = jnp.zeros((M, N), dtype=jnp.complex64)
    for l, k, g in paths:
        h = h.at[int(l) % M, int(k) % N].add(jnp.asarray(g, dtype=jnp.complex64))
    return h


def channel_tf(M: int, N: int, paths) -> jax.Array:
    """The same channel seen in time-frequency: a smeared, time-varying surface.

    ``H_tf[m, n] = sum_p g_p * exp(j2pi n k_p / N) * exp(-j2pi m l_p / M)`` --
    frequency-selective (from delays) *and* time-varying (from Dopplers).
    """
    m = jnp.arange(M)[:, None]
    n = jnp.arange(N)[None, :]
    H = jnp.zeros((M, N), dtype=jnp.complex64)
    for l, k, g in paths:
        phase = jnp.exp(1j * 2 * jnp.pi * (n * k / N - m * l / M))
        H = H + jnp.asarray(g, dtype=jnp.complex64) * phase
    return H


# --------------------------------------------------------------------------
# Small helpers for building example data grids.
# --------------------------------------------------------------------------
def impulse(M: int, N: int, row: int, col: int) -> jax.Array:
    """A single unit symbol at ``(row, col)`` on an otherwise empty grid."""
    return jnp.zeros((M, N), dtype=jnp.complex64).at[row, col].set(1.0 + 0j)


def qam_grid(M: int, N: int, seed: int = 0) -> jax.Array:
    """A grid of random unit-power QPSK symbols."""
    key = jax.random.PRNGKey(seed)
    bits = jax.random.randint(key, (M, N, 2), 0, 2).astype(jnp.float32)
    sym = (2 * bits[..., 0] - 1) + 1j * (2 * bits[..., 1] - 1)
    return sym / jnp.sqrt(2.0)
