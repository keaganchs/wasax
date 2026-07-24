"""High-speed-train (HST) doubly-dispersive channel -- a geometric model.

The train runs along a straight track; a base station (gNB) sits a short
distance off to the side; a handful of reflectors (terrain, gantries, a ground
bounce) sit at various positions.  Only the train moves, so every path's
Doppler shift is set by the angle between the train's velocity and the
direction that ray leaves the train:

    nu_p = (v / lambda) * cos(phi_p)

Rays leaving forward (small angle) get ~ +f_d,max; rays leaving backward get
~ -f_d,max.  Because the reflectors sit at different angles, the paths land at
*different* Doppler shifts -> a spread of Dopplers ("Doppler dispersion").
That spread is exactly what wrecks OFDM subcarrier orthogonality but shows up
as a few clean, separated taps for OTFS.

Everything is JAX so the ICI matrix (the expensive part) is jitted and can be
``vmap``-ed over train positions for the animation.
"""

from __future__ import annotations

import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp

C = 299_792_458.0  # speed of light, m/s


class Scenario(NamedTuple):
    v: float              # train speed, m/s
    fc: float             # carrier frequency, Hz
    lam: float            # wavelength, m
    fd_max: float         # max Doppler shift, Hz
    bs: jax.Array         # base-station position (x, y), m
    reflectors: jax.Array # (R, 2) reflector positions, m
    refl_gain: jax.Array  # (R,) complex reflector gains
    los_gain: complex     # line-of-sight gain


def make_scenario(v_kmh: float = 500.0, fc: float = 28e9, d_min: float = 30.0,
                  k_factor_db: float = 6.0) -> Scenario:
    """A plausible mmWave HST scenario (5G FR2-style, illustrative).

    ``d_min`` is the gNB's perpendicular offset from the track.  A Rician
    ``k_factor`` keeps the line-of-sight dominant, as it is for rail.
    """
    v = v_kmh / 3.6
    lam = C / fc
    fd_max = v / lam
    k = 10 ** (k_factor_db / 10)
    los = (k / (k + 1)) ** 0.5
    nlos = (1.0 / (k + 1)) ** 0.5
    # Reflectors: (ahead-far, behind, side gantry, near ground-bounce ahead).
    reflectors = jnp.array([[800.0, 15.0], [-500.0, 25.0], [50.0, 120.0], [200.0, 8.0]])
    # Fixed pseudo-random reflection coefficients (deterministic for repeatability).
    phases = jnp.array([0.3, 2.1, 4.4, 5.6])
    weights = jnp.array([0.6, 0.7, 0.45, 0.5])
    refl_gain = nlos * weights * jnp.exp(1j * phases)
    return Scenario(v=v, fc=fc, lam=lam, fd_max=fd_max,
                    bs=jnp.array([0.0, d_min]), reflectors=reflectors,
                    refl_gain=refl_gain, los_gain=complex(los))


def paths_at(x_train: float, sc: Scenario):
    """Return ``(delays, dopplers, gains)`` for the train at position ``x_train``.

    ``delays`` are seconds (relative to the earliest path), ``dopplers`` are Hz,
    ``gains`` are complex.  Path 0 is the line-of-sight.
    """
    train = jnp.array([x_train, 0.0])
    vhat = jnp.array([1.0, 0.0])  # velocity direction (+x)

    def ray(endpoint, second_leg):
        d = endpoint - train
        dist = jnp.linalg.norm(d)
        cos_phi = jnp.dot(vhat, d / dist)
        doppler = sc.v / sc.lam * cos_phi
        total_len = dist + second_leg
        return total_len / C, doppler

    # Line of sight: train -> gNB.
    tau_los, dop_los = ray(sc.bs, 0.0)

    # Reflected paths: train -> reflector -> gNB.
    def refl(pos):
        second = jnp.linalg.norm(sc.bs - pos)
        return ray(pos, second)

    tau_r, dop_r = jax.vmap(refl)(sc.reflectors)

    delays = jnp.concatenate([tau_los[None], tau_r])
    dopplers = jnp.concatenate([dop_los[None], dop_r])
    gains = jnp.concatenate([jnp.array([sc.los_gain]), sc.refl_gain])

    delays = delays - jnp.min(delays)              # earliest path -> 0
    gains = gains / jnp.sqrt(jnp.sum(jnp.abs(gains) ** 2))  # unit total power
    return delays, dopplers, gains


# --------------------------------------------------------------------------
# OFDM: the Inter-Carrier-Interference (ICI) matrix.
#
# A time-varying (Doppler) channel is NOT diagonal in frequency: subcarrier m'
# leaks into m by a Dirichlet kernel of the fractional Doppler.  Zero Doppler
# -> perfect diagonal; Doppler spread -> off-diagonal skirts = lost
# orthogonality.
# --------------------------------------------------------------------------
def _dirichlet(delta, N):
    """Aliased-sinc (Dirichlet) kernel; ->1 as delta->0, ->0 at nonzero ints."""
    num = jnp.sin(jnp.pi * delta)
    den = N * jnp.sin(jnp.pi * delta / N)
    phase = jnp.exp(1j * jnp.pi * delta * (N - 1) / N)
    small = jnp.abs(den) < 1e-9
    ratio = jnp.where(small, 1.0, num / jnp.where(small, 1.0, den))
    return phase * ratio


@functools.partial(jax.jit, static_argnums=(3,))
def ici_matrix(delays, dopplers, gains, N: int, df: float) -> jax.Array:
    """N x N frequency-domain channel matrix ``H[m, m']`` for one OFDM symbol."""
    Ts = 1.0 / (N * df)
    m = jnp.arange(N)
    M, Mp = jnp.meshgrid(m, m, indexing="ij")  # received m, transmitted m'

    eps = dopplers / df                 # normalized Doppler (cycles / symbol)
    ell = jnp.round(delays / Ts)        # integer delay in samples

    def one_path(g, e, l):
        delta = e - (M - Mp)
        return g * jnp.exp(-2j * jnp.pi * Mp * l / N) * _dirichlet(delta, N)

    H = jax.vmap(one_path)(gains, eps, ell)   # (P, N, N)
    return jnp.sum(H, axis=0)


def normalized_doppler(sc: Scenario, df: float) -> float:
    """Max normalized Doppler eps_max = f_d,max / subcarrier-spacing."""
    return float(sc.fd_max / df)


def doppler_trajectory(x_positions, sc: Scenario) -> jax.Array:
    """Line-of-sight Doppler (Hz) vs train position -- the classic HST S-curve."""
    def los_dop(x):
        d = sc.bs - jnp.array([x, 0.0])
        cos_phi = jnp.dot(jnp.array([1.0, 0.0]), d / jnp.linalg.norm(d))
        return sc.v / sc.lam * cos_phi
    return jax.vmap(los_dop)(jnp.asarray(x_positions))
