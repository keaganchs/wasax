"""Wave-equation simulators built on ``jax.lax.scan``.

These integrate the classical wave equation with an explicit finite-difference
leapfrog scheme.  The whole time loop is a single compiled ``scan``, so a few
thousand steps run in one XLA kernel launch.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp


# --------------------------------------------------------------------------
# 1-D: a vibrating string, u_tt = c^2 u_xx  with fixed (Dirichlet) ends.
# --------------------------------------------------------------------------
def pluck_initial(n: int, position: float = 0.3, width: float = 0.08) -> jax.Array:
    """A smooth localized displacement -- like plucking a guitar string."""
    x = jnp.linspace(0.0, 1.0, n)
    bump = jnp.exp(-0.5 * ((x - position) / width) ** 2)
    bump = bump - bump * (x < 1e-6)  # keep endpoints pinned
    bump = bump.at[0].set(0.0).at[-1].set(0.0)
    return bump


@functools.partial(jax.jit, static_argnums=(1, 2))
def simulate_string(
    u0: jax.Array,
    n_steps: int,
    save_every: int = 4,
    c: float = 1.0,
    dx: float = 1.0,
    dt: float = 0.4,
    damping: float = 0.0005,
) -> jax.Array:
    """Leapfrog-integrate a plucked string; return saved displacement frames.

    Returns an array of shape ``(n_frames, n_points)``.
    """
    r2 = (c * dt / dx) ** 2

    def laplacian(u):
        left = jnp.concatenate([u[:1], u[:-1]])
        right = jnp.concatenate([u[1:], u[-1:]])
        return left - 2.0 * u + right

    u_prev = u0
    u_curr = u0 + 0.5 * r2 * laplacian(u0)  # first half-step (zero initial velocity)

    def step(carry, _):
        u_prev, u_curr = carry
        u_next = (
            2.0 * u_curr
            - u_prev
            + r2 * laplacian(u_curr)
            - damping * (u_curr - u_prev)
        )
        u_next = u_next.at[0].set(0.0).at[-1].set(0.0)  # clamp fixed ends
        return (u_curr, u_next), u_next

    (_, _), frames = jax.lax.scan(step, (u_prev, u_curr), None, length=n_steps)
    return frames[::save_every]


# --------------------------------------------------------------------------
# 2-D: a drum membrane, u_tt = c^2 (u_xx + u_yy) with a fixed rim.
# --------------------------------------------------------------------------
def strike_initial(n: int, cx: float = 0.35, cy: float = 0.6, width: float = 0.06):
    """A Gaussian bump -- like striking a drum head off-centre."""
    xs = jnp.linspace(0.0, 1.0, n)
    x, y = jnp.meshgrid(xs, xs)
    bump = jnp.exp(-0.5 * (((x - cx) ** 2 + (y - cy) ** 2) / width**2))
    return _clamp_rim(bump)


def _clamp_rim(u: jax.Array) -> jax.Array:
    u = u.at[0, :].set(0.0).at[-1, :].set(0.0)
    return u.at[:, 0].set(0.0).at[:, -1].set(0.0)


@functools.partial(jax.jit, static_argnums=(1, 2))
def simulate_membrane(
    u0: jax.Array,
    n_steps: int,
    save_every: int = 3,
    c: float = 1.0,
    dt: float = 0.3,
    damping: float = 0.001,
) -> jax.Array:
    """Leapfrog-integrate a struck 2-D membrane; return ``(n_frames, n, n)``."""
    r2 = (c * dt) ** 2

    def laplacian(u):
        return (
            -4.0 * u
            + jnp.roll(u, 1, 0)
            + jnp.roll(u, -1, 0)
            + jnp.roll(u, 1, 1)
            + jnp.roll(u, -1, 1)
        )

    u_prev = u0
    u_curr = _clamp_rim(u0 + 0.5 * r2 * laplacian(u0))

    def step(carry, _):
        u_prev, u_curr = carry
        u_next = (
            2.0 * u_curr - u_prev + r2 * laplacian(u_curr) - damping * (u_curr - u_prev)
        )
        u_next = _clamp_rim(u_next)
        return (u_curr, u_next), u_next

    (_, _), frames = jax.lax.scan(step, (u_prev, u_curr), None, length=n_steps)
    return frames[::save_every]


# --------------------------------------------------------------------------
# Spectral analysis helper (also JAX).
# --------------------------------------------------------------------------
@jax.jit
def spectrum(signal: jax.Array, sample_rate: int = 44100):
    """One-sided magnitude spectrum (in dB) and its frequency axis."""
    n = signal.shape[0]
    window = jnp.hanning(n)
    mags = jnp.abs(jnp.fft.rfft(signal * window))
    freqs = jnp.fft.rfftfreq(n, d=1.0 / sample_rate)
    db = 20.0 * jnp.log10(mags / (jnp.max(mags) + 1e-12) + 1e-12)
    return freqs, db
