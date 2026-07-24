"""uNOW -- Unified Non-Orthogonal Waveform (a DFT-s-OFDM enhancement for 6G).

uNOW keeps DFT-s-OFDM's single-carrier-like structure and adds two knobs that
crush the peak-to-average power ratio (PAPR) -- the property that matters most
at mmWave/sub-THz where power amplifiers are highly non-linear:

  * **π/2-BPSK** constellation rotation (each symbol turned 90° from the last),
    which smooths the signal envelope; and
  * **FDSS** (frequency-domain spectral shaping): a taper applied to the
    DFT-spread symbols that both lowers PAPR and softens the spectral edges.

Chain:  symbols → M-point DFT (spread) → FDSS taper → subcarrier map → N-IFFT.
Lower PAPR ⇒ less amplifier back-off ⇒ more usable transmit power ⇒ throughput.

References: uNOW (IEEE, DFT-s-OFDM enhancement, arXiv/ResearchGate 361584954);
"Low-PAPR 6G Waveform ... with 5G NR Backward Compatibility" (IEICE 2025).
"""

from __future__ import annotations

import numpy as np


def qpsk(rng, n):
    b = rng.integers(0, 2, (n, 2))
    return ((2 * b[:, 0] - 1) + 1j * (2 * b[:, 1] - 1)) / np.sqrt(2.0)


def pi2_bpsk(rng, n):
    """π/2-BPSK: BPSK rotated by 90° each symbol -> smooth envelope."""
    b = rng.integers(0, 2, n) * 2 - 1
    k = np.arange(n)
    return b * np.exp(1j * np.pi / 2 * k)


def fdss_window(M, rolloff=0.25):
    """Raised-cosine frequency-domain taper of length ``M`` (unit average power)."""
    k = np.arange(M)
    w = np.ones(M)
    edge = int(rolloff * M / 2)
    if edge > 0:
        ramp = 0.5 * (1 - np.cos(np.pi * (np.arange(edge) + 0.5) / edge))
        w[:edge] = ramp
        w[-edge:] = ramp[::-1]
    return w / np.sqrt(np.mean(w ** 2))


# --------------------------------------------------------------------------
# Waveform symbol synthesis (oversampled by placing M carriers in an N-IFFT).
# --------------------------------------------------------------------------
def ofdm_symbol(sym, N):
    """Plain OFDM: symbols straight onto subcarriers (high PAPR reference)."""
    spec = np.zeros(N, dtype=complex)
    start = (N - len(sym)) // 2
    spec[start:start + len(sym)] = sym
    return np.fft.ifft(np.fft.ifftshift(spec)) * np.sqrt(N)


def dft_s_ofdm_symbol(sym, N, fdss=None):
    """DFT-s-OFDM (SC-FDMA), optional FDSS taper -> this is uNOW when both the
    π/2-BPSK input and the FDSS window are used."""
    M = len(sym)
    spread = np.fft.fft(sym) / np.sqrt(M)
    if fdss is not None:
        spread = spread * fdss
    spec = np.zeros(N, dtype=complex)
    start = (N - M) // 2
    spec[start:start + M] = np.fft.fftshift(spread)
    return np.fft.ifft(np.fft.ifftshift(spec)) * np.sqrt(N)


def stream(kind, n_syms, M, U, seed=0):
    """Return an ``(n_syms, U*M)`` array of oversampled symbols for ``kind`` in
    {'OFDM', 'DFT-s-OFDM', 'uNOW'}."""
    rng = np.random.default_rng(seed)
    N = U * M
    fdss = fdss_window(M, 0.3)
    syms = []
    for _ in range(n_syms):
        if kind == "OFDM":
            syms.append(ofdm_symbol(qpsk(rng, M), N))
        elif kind == "DFT-s-OFDM":
            syms.append(dft_s_ofdm_symbol(qpsk(rng, M), N))
        elif kind == "uNOW":
            syms.append(dft_s_ofdm_symbol(pi2_bpsk(rng, M), N, fdss=fdss))
        else:
            raise ValueError(kind)
    return np.array(syms)


# --------------------------------------------------------------------------
# Diagnostics.
# --------------------------------------------------------------------------
def papr_db(symbol_matrix):
    s = np.asarray(symbol_matrix)
    peak = np.max(np.abs(s) ** 2, axis=1)
    mean = np.mean(np.abs(s) ** 2, axis=1)
    return 10 * np.log10(peak / mean)


def papr_ccdf(symbol_matrix, grid=None):
    p = papr_db(symbol_matrix)
    if grid is None:
        grid = np.linspace(0, 13, 240)
    return grid, np.array([(p > g).mean() for g in grid])


def welch_like_psd(symbol_matrix, cp_frac=0.07):
    """Average periodogram over symbols (with a small CP) -> normalized PSD dB."""
    from scipy import signal as sps
    s = np.asarray(symbol_matrix)
    L = s.shape[1]
    cp = int(cp_frac * L)
    stream_sig = np.concatenate([np.concatenate([row[-cp:], row]) for row in s]) \
        if cp else s.reshape(-1)
    f, p = sps.welch(stream_sig, fs=1.0, nperseg=min(1024, len(stream_sig)),
                     return_onesided=False, detrend=False)
    order = np.argsort(f)
    return f[order], 10 * np.log10(p[order] / p.max() + 1e-15)


def amplifier_backoff_db(symbol_matrix, ccdf_target=1e-3):
    """PAPR at a target CCDF -> the back-off an amplifier must reserve."""
    return float(np.percentile(papr_db(symbol_matrix), 100 * (1 - ccdf_target)))
