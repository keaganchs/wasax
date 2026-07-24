"""Radiation-induced faults in space + forward error correction.

Two parts:

1. A **Reed-Solomon codec** over GF(256) -- the real CCSDS deep-space standard
   ``RS(255, 223)`` (32 parity symbols, corrects up to ``t = 16`` symbol errors
   per codeword).  Reed-Solomon is symbol-based, so it shrugs off the *bursts*
   that radiation produces (a single ion can flip several adjacent bits).

2. A **radiation model**: a satellite in low Earth orbit sweeps through the
   South Atlantic Anomaly (SAA) and hits cosmic rays; energetic particles strike
   memory as a Poisson process whose rate spikes over the SAA.  Each strike is a
   single-event upset (SEU, one symbol) or a multi-bit upset (MBU, a short burst
   of adjacent symbols).

The RS algebra is integer/sequential (plain NumPy); the stochastic radiation
model uses ``jax.random`` so it stays on-theme and on the GPU.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

# --------------------------------------------------------------------------
# GF(256) with primitive polynomial 0x11D (x^8+x^4+x^3+x^2+1), generator a=2.
# This is the CCSDS / QR / DVB field.
# --------------------------------------------------------------------------
_PRIM = 0x11D
_EXP = np.zeros(512, dtype=np.int32)
_LOG = np.zeros(256, dtype=np.int32)
_x = 1
for _i in range(255):
    _EXP[_i] = _x
    _LOG[_x] = _i
    _x <<= 1
    if _x & 0x100:
        _x ^= _PRIM
for _i in range(255, 512):
    _EXP[_i] = _EXP[_i - 255]


def _mul(a, b):
    if a == 0 or b == 0:
        return 0
    return int(_EXP[_LOG[a] + _LOG[b]])


def _pow(a, n):
    return int(_EXP[(int(_LOG[a]) * int(n)) % 255])


def _inv(a):
    return int(_EXP[255 - _LOG[a]])


def _poly_mul(p, q):
    r = np.zeros(len(p) + len(q) - 1, dtype=np.int32)
    for i in range(len(p)):
        for j in range(len(q)):
            r[i + j] ^= _mul(int(p[i]), int(q[j]))
    return r


def _poly_eval(p, x):
    y = int(p[0])
    for c in p[1:]:
        y = _mul(y, x) ^ int(c)
    return y


def _poly_scale(p, x):
    return np.array([_mul(int(c), x) for c in p], dtype=np.int32)


def _poly_add(p, q):
    r = np.zeros(max(len(p), len(q)), dtype=np.int32)
    r[len(r) - len(p):] ^= np.asarray(p, dtype=np.int32)
    r[len(r) - len(q):] ^= np.asarray(q, dtype=np.int32)
    return r


def _poly_div(dividend, divisor):
    out = np.asarray(dividend, dtype=np.int32).copy()
    for i in range(len(dividend) - (len(divisor) - 1)):
        coef = int(out[i])
        if coef != 0:
            for j in range(1, len(divisor)):
                if divisor[j] != 0:
                    out[i + j] ^= _mul(int(divisor[j]), coef)
    sep = -(len(divisor) - 1)
    return out[:sep], out[sep:]


# --------------------------------------------------------------------------
# Reed-Solomon codec.
# --------------------------------------------------------------------------
class ReedSolomon:
    """Systematic RS(n, k) over GF(256).  ``t = (n - k) // 2`` correctable."""

    def __init__(self, n: int = 255, k: int = 223):
        self.n, self.k = n, k
        self.nsym = n - k
        self.t = self.nsym // 2
        g = np.array([1], dtype=np.int32)
        for i in range(self.nsym):
            g = _poly_mul(g, np.array([1, _pow(2, i)], dtype=np.int32))
        self.gen = g

    def encode(self, msg: np.ndarray) -> np.ndarray:
        """Append ``nsym`` parity symbols to a length-``k`` message."""
        msg = np.asarray(msg, dtype=np.int32)
        out = np.zeros(self.n, dtype=np.int32)
        out[: self.k] = msg
        # polynomial long division remainder of msg*x^nsym by gen
        for i in range(self.k):
            coef = int(out[i])
            if coef != 0:
                for j in range(1, len(self.gen)):
                    out[i + j] ^= _mul(int(self.gen[j]), coef)
        out[: self.k] = msg  # restore message (division clobbered it)
        return out

    def _syndromes(self, cw):
        # leading 0 keeps indexing consistent with Berlekamp-Massey below
        return np.array([0] + [_poly_eval(cw, _pow(2, i)) for i in range(self.nsym)],
                        dtype=np.int32)

    def _error_locator(self, synd):
        err_loc = np.array([1], dtype=np.int32)
        old_loc = np.array([1], dtype=np.int32)
        synd_shift = len(synd) - self.nsym
        for i in range(self.nsym):
            K = i + synd_shift
            delta = int(synd[K])
            for j in range(1, len(err_loc)):
                delta ^= _mul(int(err_loc[-(j + 1)]), int(synd[K - j]))
            old_loc = np.append(old_loc, 0)
            if delta != 0:
                if len(old_loc) > len(err_loc):
                    new_loc = _poly_scale(old_loc, delta)
                    old_loc = _poly_scale(err_loc, _inv(delta))
                    err_loc = new_loc
                err_loc = _poly_add(err_loc, _poly_scale(old_loc, delta))
        err_loc = np.trim_zeros(err_loc, "f")
        return err_loc

    def _find_errors(self, err_loc):
        n_err = len(err_loc) - 1
        positions = [self.n - 1 - i for i in range(self.n)
                     if _poly_eval(err_loc, _pow(2, i)) == 0]
        return positions if len(positions) == n_err else None

    def _error_values(self, synd, positions):
        """Forney: return error magnitude for each position (syndromes at α^0..)."""
        X = [_pow(2, (self.n - 1 - p) % 255) for p in positions]
        # error locator Lambda(x) = prod (1 + X_i x), big-endian coefficients
        lam = np.array([1], dtype=np.int32)
        for Xi in X:
            lam = _poly_mul(lam, np.array([Xi, 1], dtype=np.int32))
        # syndrome polynomial S(x) = sum_{j=0}^{2t-1} S_j x^j, big-endian
        s_be = np.asarray(synd[1:], dtype=np.int32)[::-1]
        omega = _poly_mul(s_be, lam)[-self.nsym:]  # Omega = S*Lambda mod x^{2t}
        vals = []
        for i, Xi in enumerate(X):
            Xi_inv = _inv(Xi)
            denom = 1
            for j in range(len(X)):
                if j != i:
                    denom = _mul(denom, 1 ^ _mul(X[j], Xi_inv))
            num = _poly_eval(omega, Xi_inv)
            vals.append(_mul(num, _inv(denom)) if denom != 0 else 0)
        return vals

    def decode(self, cw: np.ndarray):
        """Return ``(message, n_corrected, ok)``.

        ``ok`` is False if the error count exceeds ``t`` (decoder failure --
        detected but uncorrectable).
        """
        cw = np.asarray(cw, dtype=np.int32).copy()
        synd = self._syndromes(cw)
        if not synd[1:].any():
            return cw[: self.k].copy(), 0, True
        err_loc = self._error_locator(synd)
        n_err = len(err_loc) - 1
        if n_err > self.t:
            return cw[: self.k].copy(), n_err, False
        # Chien search runs on the reciprocal locator (roots -> reciprocal roots)
        positions = self._find_errors(err_loc[::-1])
        if positions is None:
            return cw[: self.k].copy(), n_err, False
        values = self._error_values(synd, positions)
        for p, v in zip(positions, values):
            cw[p] ^= v
        if self._syndromes(cw)[1:].any():
            return cw[: self.k].copy(), n_err, False
        return cw[: self.k].copy(), len(positions), True


def _poly_scale(p, x):
    return np.array([_mul(int(c), x) for c in p], dtype=np.int32)


def _poly_add(p, q):
    r = np.zeros(max(len(p), len(q)), dtype=np.int32)
    r[len(r) - len(p):] ^= p
    r[len(r) - len(q):] ^= q
    return r


# --------------------------------------------------------------------------
# Radiation model.
# --------------------------------------------------------------------------
def saa_flux(orbit_phase: jax.Array, base: float = 0.15,
             saa_peak: float = 6.0, saa_center: float = 0.35,
             saa_width: float = 0.06) -> jax.Array:
    """Relative particle flux vs orbital phase (0..1): a quiet baseline of
    galactic cosmic rays plus a strong bump while crossing the SAA."""
    p = jnp.asarray(orbit_phase)
    bump = saa_peak * jnp.exp(-0.5 * ((p - saa_center) / saa_width) ** 2)
    bump2 = 0.5 * saa_peak * jnp.exp(-0.5 * ((p - (saa_center + 0.5)) / saa_width) ** 2)
    return base + bump + bump2


def strikes(key, flux: jax.Array, gain: float = 4.0):
    """Poisson number of particle strikes in each time bin given the flux."""
    return jax.random.poisson(key, gain * jnp.asarray(flux))


def inject(key, codeword: np.ndarray, n_strikes: int, p_mbu: float = 0.35,
           mbu_max: int = 4):
    """Corrupt a codeword with ``n_strikes`` particle hits.

    Each hit is an SEU (1 symbol) or an MBU (a short burst of adjacent symbols).
    Returns ``(corrupted, error_mask)``.
    """
    cw = np.asarray(codeword, dtype=np.int32).copy()
    n = len(cw)
    mask = np.zeros(n, dtype=bool)
    keys = jax.random.split(key, max(int(n_strikes), 1) * 3)
    for s in range(int(n_strikes)):
        pos = int(jax.random.randint(keys[3 * s], (), 0, n))
        is_mbu = float(jax.random.uniform(keys[3 * s + 1])) < p_mbu
        burst = int(jax.random.randint(keys[3 * s + 2], (), 2, mbu_max + 1)) if is_mbu else 1
        for b in range(burst):
            q = pos + b
            if q < n:
                # flip some bits (a fresh non-zero error pattern)
                err = 1 + (int(_EXP[(pos + b + s) % 255]) % 255)
                cw[q] ^= err
                mask[q] = True
    return cw, mask
