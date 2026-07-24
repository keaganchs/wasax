"""AFDM (Affine Frequency Division Multiplexing) + bandwidth diagnostics.

AFDM is a 2020s chirp-based multicarrier waveform (a strong 6G / ISAC
candidate) that modulates symbols with the inverse *discrete affine Fourier
transform* (IDAFT): mutually-orthogonal chirp subcarriers instead of the plain
complex exponentials of OFDM.  Two chirp parameters ``c1, c2`` tune it to a
doubly-dispersive channel (``c1`` set from the max Doppler).

This module implements AFDM mod/demod, oversampled waveform synthesis for
OFDM / OTFS / AFDM, and bandwidth diagnostics (power spectral density,
occupied bandwidth, out-of-band leakage, PAPR).  The point of the comparison:
OFDM, OTFS and AFDM all occupy essentially the *same* RF bandwidth -- the
recent advances are in diversity and (for faster-than-Nyquist) packing more
bits into that bandwidth.

References (2026): AFDM-FTN arXiv:2607.12510; AFDM-ISAC ScienceDirect
S2214914726000061.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from scipy import signal as sps

from . import modem

TWO_PI = 2.0 * np.pi


def qpsk(key, shape):
    b = jax.random.randint(key, shape + (2,), 0, 2).astype(jnp.float32)
    return ((2 * b[..., 0] - 1) + 1j * (2 * b[..., 1] - 1)) / jnp.sqrt(2.0)


# --------------------------------------------------------------------------
# The discrete affine Fourier transform pair (unitary).
# --------------------------------------------------------------------------
def daft(x, c1, c2):
    """Forward DAFT:  Lambda(c2) . F . Lambda(c1)  (time -> affine domain)."""
    n = jnp.arange(x.shape[0])
    l1 = jnp.exp(-1j * TWO_PI * c1 * n ** 2)
    l2 = jnp.exp(-1j * TWO_PI * c2 * n ** 2)
    return l2 * jnp.fft.fft(l1 * x, norm="ortho")


def idaft(X, c1, c2):
    """Inverse DAFT (AFDM modulator):  affine-domain symbols -> time signal."""
    n = jnp.arange(X.shape[0])
    l1 = jnp.exp(-1j * TWO_PI * c1 * n ** 2)
    l2 = jnp.exp(-1j * TWO_PI * c2 * n ** 2)
    return jnp.conj(l1) * jnp.fft.ifft(jnp.conj(l2) * X, norm="ortho")


def afdm_c1(max_doppler_bins: float, N: int, guard: int = 1) -> float:
    """Set c1 from the max normalized Doppler so chirps separate the paths."""
    return (2 * (max_doppler_bins + guard) + 1) / (2 * N)


# --------------------------------------------------------------------------
# Critical-rate per-symbol synthesis.  ``guard`` nulls that many bins at the
# band edges (OFDM/OTFS) or in the affine domain (AFDM).
# --------------------------------------------------------------------------
def _active_mask(N, guard):
    m = np.zeros(N, dtype=bool)
    lo = guard // 2
    m[lo: N - (guard - lo)] = True
    return m


def ofdm_symbol(data, N, guard):
    """One OFDM symbol: active band centred on DC, guard bins nulled."""
    band = np.zeros(N, dtype=complex)
    band[_active_mask(N, guard)] = data
    return np.fft.ifft(np.fft.ifftshift(band)) * np.sqrt(N)


def afdm_symbol(data, N, guard, c1, c2):
    """One AFDM symbol: symbols on the affine (chirp) subcarriers via IDAFT."""
    X = np.zeros(N, dtype=complex)
    X[_active_mask(N, guard)] = data
    return np.asarray(idaft(jnp.asarray(X), c1, c2))


def _stream(symbol_fn, n_syms, N, cp, key, n_active):
    """Concatenate ``n_syms`` symbols with a cyclic prefix of ``cp`` samples."""
    stream, syms = [], []
    keys = jax.random.split(key, n_syms)
    for i in range(n_syms):
        s = symbol_fn(np.asarray(qpsk(keys[i], (n_active,))))
        syms.append(s)
        stream.append(np.concatenate([s[-cp:], s]) if cp else s)
    return np.concatenate(stream), np.array(syms)


def ofdm_stream(n_syms, N, guard, cp, key):
    n_active = int(_active_mask(N, guard).sum())
    return _stream(lambda d: ofdm_symbol(d, N, guard), n_syms, N, cp, key, n_active)


def afdm_stream(n_syms, N, guard, cp, key, c1, c2):
    n_active = int(_active_mask(N, guard).sum())
    return _stream(lambda d: afdm_symbol(d, N, guard, c1, c2),
                   n_syms, N, cp, key, n_active)


def otfs_stream(n_syms, N, guard, cp, key):
    """OTFS shares the OFDM (Heisenberg) modulator, so its spectrum matches
    OFDM's -- spread a delay-Doppler column, then OFDM-modulate it."""
    n_active = int(_active_mask(N, guard).sum())
    keys = jax.random.split(key, n_syms)
    stream, syms = [], []
    for i in range(n_syms):
        dd = np.asarray(qpsk(keys[i], (N, 1)))
        tf = np.asarray(modem.isfft(jnp.asarray(dd)))[:, 0]
        s = ofdm_symbol(tf[_active_mask(N, guard)], N, guard)
        syms.append(s)
        stream.append(np.concatenate([s[-cp:], s]) if cp else s)
    return np.concatenate(stream), np.array(syms)


# --------------------------------------------------------------------------
# Diagnostics.
# --------------------------------------------------------------------------
def welch_psd(stream, fs, nperseg=1024):
    f, p = sps.welch(np.asarray(stream), fs=fs, nperseg=min(nperseg, len(stream)),
                     return_onesided=False, detrend=False)
    order = np.argsort(f)
    f, p = f[order], p[order]
    p_db = 10 * np.log10(p / p.max() + 1e-15)
    return f, p_db


def occupied_bw(stream, fs, frac=0.99, nperseg=1024):
    f, p = sps.welch(np.asarray(stream), fs=fs, nperseg=min(nperseg, len(stream)),
                     return_onesided=False, detrend=False)
    order = np.argsort(f)
    f, p = f[order], p[order]
    total = p.sum()
    csum = np.cumsum(p)
    lo = f[np.searchsorted(csum, (1 - frac) / 2 * total)]
    hi = f[np.searchsorted(csum, (1 + frac) / 2 * total)]
    return hi - lo


def papr_db(symbol_matrix):
    """Per-symbol PAPR in dB from an (n_syms, samples) array."""
    s = np.asarray(symbol_matrix)
    peak = np.max(np.abs(s) ** 2, axis=1)
    mean = np.mean(np.abs(s) ** 2, axis=1)
    return 10 * np.log10(peak / mean)


def rrc_filter(beta, span, sps):
    """Root-raised-cosine pulse (normalized), ``span`` symbols, ``sps`` samples/sym."""
    n = span * sps
    t = (np.arange(n + 1) - n / 2) / sps
    h = np.zeros_like(t)
    for i, ti in enumerate(t):
        if abs(ti) < 1e-8:
            h[i] = 1 - beta + 4 * beta / np.pi
        elif beta > 0 and abs(abs(ti) - 1 / (4 * beta)) < 1e-8:
            h[i] = (beta / np.sqrt(2)) * (
                (1 + 2 / np.pi) * np.sin(np.pi / (4 * beta))
                + (1 - 2 / np.pi) * np.cos(np.pi / (4 * beta)))
        else:
            num = np.sin(np.pi * ti * (1 - beta)) + 4 * beta * ti * np.cos(np.pi * ti * (1 + beta))
            den = np.pi * ti * (1 - (4 * beta * ti) ** 2)
            h[i] = num / den
    return h / np.sqrt(np.sum(h ** 2))


def single_carrier_stream(n_syms, N, key, sps=4, beta=0.25):
    """RRC-pulse-shaped QPSK (a realistic single-carrier reference for PAPR)."""
    syms = np.asarray(qpsk(key, (n_syms, N)))
    h = rrc_filter(beta, 8, sps)
    out = []
    for row in syms:
        up = np.zeros(N * sps, dtype=complex)
        up[::sps] = row
        out.append(np.convolve(up, h, "same"))
    return np.array(out)


def papr_ccdf(symbol_matrix, grid=None):
    p = papr_db(symbol_matrix)
    if grid is None:
        grid = np.linspace(0, 13, 200)
    ccdf = np.array([(p > g).mean() for g in grid])
    return grid, ccdf
