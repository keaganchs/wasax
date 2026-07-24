"""JAX-based waveform synthesis engine.

Everything here is written as pure functions over JAX arrays so they can be
``jit``-compiled and ``vmap``-ed. A "waveform" is just a 1-D array of samples
over a time axis produced by :func:`timebase`.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp

TWO_PI = 2.0 * jnp.pi


def timebase(duration: float, sample_rate: int) -> jax.Array:
    """Return the sample time axis (seconds) for ``duration`` at ``sample_rate``."""
    n = int(round(duration * sample_rate))
    return jnp.arange(n) / sample_rate


# --------------------------------------------------------------------------
# Oscillators.  Each takes the time axis ``t`` plus frequency/phase and returns
# samples in [-1, 1].  Band-unlimited (naive) shapes -- good enough for viz.
# --------------------------------------------------------------------------
def sine(t: jax.Array, freq: float, phase: float = 0.0) -> jax.Array:
    return jnp.sin(TWO_PI * freq * t + phase)


def square(t: jax.Array, freq: float, phase: float = 0.0) -> jax.Array:
    return jnp.sign(sine(t, freq, phase))


def sawtooth(t: jax.Array, freq: float, phase: float = 0.0) -> jax.Array:
    frac = (freq * t + phase / TWO_PI) % 1.0
    return 2.0 * frac - 1.0


def triangle(t: jax.Array, freq: float, phase: float = 0.0) -> jax.Array:
    frac = (freq * t + phase / TWO_PI) % 1.0
    return 2.0 * jnp.abs(2.0 * frac - 1.0) - 1.0


def fm(
    t: jax.Array,
    carrier: float,
    ratio: float = 2.0,
    index: float = 4.0,
) -> jax.Array:
    """Two-operator FM synthesis: a classic bell/electric-piano timbre."""
    modulator = jnp.sin(TWO_PI * carrier * ratio * t)
    return jnp.sin(TWO_PI * carrier * t + index * modulator)


def band_limited_saw(t: jax.Array, freq: float, n_harmonics: int = 40) -> jax.Array:
    """Additive (Fourier) sawtooth -- sums ``n_harmonics`` sine partials.

    Uses ``vmap`` over the harmonic index to build the partials in parallel,
    showing off JAX's vectorisation.
    """
    k = jnp.arange(1, n_harmonics + 1)

    def partial(k_):
        return jnp.sin(TWO_PI * freq * k_ * t) / k_

    partials = jax.vmap(partial)(k)  # (n_harmonics, n_samples)
    return (2.0 / jnp.pi) * jnp.sum(partials, axis=0)


# --------------------------------------------------------------------------
# Envelopes and effects.
# --------------------------------------------------------------------------
@functools.partial(jax.jit, static_argnums=(0,))
def adsr(
    n: int,
    attack: float = 0.05,
    decay: float = 0.1,
    sustain: float = 0.6,
    release: float = 0.3,
) -> jax.Array:
    """Attack-Decay-Sustain-Release envelope, fractions of the total length."""
    x = jnp.linspace(0.0, 1.0, n)
    a, d, r = attack, decay, release
    s_end = 1.0 - r

    attack_seg = jnp.clip(x / a, 0.0, 1.0)
    decay_seg = 1.0 - (1.0 - sustain) * jnp.clip((x - a) / d, 0.0, 1.0)
    release_seg = jnp.where(
        x > s_end,
        sustain * (1.0 - jnp.clip((x - s_end) / r, 0.0, 1.0)),
        sustain,
    )
    env = jnp.minimum(jnp.minimum(attack_seg, decay_seg), release_seg)
    return jnp.clip(env, 0.0, 1.0)


@jax.jit
def one_pole_lowpass(x: jax.Array, alpha: float = 0.05) -> jax.Array:
    """Simple leaky-integrator low-pass via ``lax.scan`` (a real IIR filter)."""

    def step(y_prev, x_n):
        y = y_prev + alpha * (x_n - y_prev)
        return y, y

    _, y = jax.lax.scan(step, 0.0, x)
    return y


def pluck(
    t: jax.Array,
    freq: float,
    *,
    ratio: float = 1.5,
    index: float = 6.0,
    brightness: float = 0.2,
) -> jax.Array:
    """A plucked/struck tone: FM voice shaped by an ADSR and a low-pass."""
    voice = fm(t, freq, ratio=ratio, index=index)
    env = adsr(t.shape[0], attack=0.01, decay=0.25, sustain=0.35, release=0.5)
    return one_pole_lowpass(voice * env, alpha=brightness)


# --------------------------------------------------------------------------
# Chords / polyphony via vmap.
# --------------------------------------------------------------------------
def chord(t: jax.Array, freqs, voice=pluck) -> jax.Array:
    """Sum several plucked voices (one per frequency) using ``vmap``."""
    freqs = jnp.asarray(freqs, dtype=jnp.float32)
    voices = jax.vmap(lambda f: voice(t, f))(freqs)
    mix = jnp.sum(voices, axis=0)
    return mix / jnp.max(jnp.abs(mix) + 1e-9)
