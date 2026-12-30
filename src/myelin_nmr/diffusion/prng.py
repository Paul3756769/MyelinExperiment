"""Thread-safe deterministic SplitMix64 PRNG helpers for Numba parallel (prange) loops.

Using explicit per-spin uint64 state eliminates global RNG state races and guarantees
bit-identical outputs across any NUMBA_NUM_THREADS setting.
"""

from __future__ import annotations

import numpy as np
from numba import njit

_SM_INC = np.uint64(0x9E3779B97F4A7C15)
_SM_M1 = np.uint64(0xBF58476D1CE4E5B9)
_SM_M2 = np.uint64(0x94D049BB133111EB)
_INV_2POW53 = 1.0 / 9007199254740992.0  # 2^-53
_TWO_PI = 2.0 * np.pi


@njit(inline="always")
def splitmix64_next(state: np.uint64) -> tuple[np.uint64, np.uint64]:
    """Advance SplitMix64 state and return (random_uint64, next_state)."""
    s = state + _SM_INC
    z = s
    z = (z ^ (z >> np.uint64(30))) * _SM_M1
    z = (z ^ (z >> np.uint64(27))) * _SM_M2
    z = z ^ (z >> np.uint64(31))
    return z, s


@njit(inline="always")
def seed_spin_state(rng_seed: int, spin_idx: int) -> np.uint64:
    """Derive a decorrelated, warmed-up uint64 PRNG state for one spin."""
    s = np.uint64(rng_seed) ^ (np.uint64(spin_idx + 1) * _SM_INC)
    _, s = splitmix64_next(s)
    _, s = splitmix64_next(s)
    return s


@njit(inline="always")
def rand_u01(state: np.uint64) -> tuple[float, np.uint64]:
    """Return uniform float64 strictly in [1e-16, 1.0) and updated state."""
    z, s = splitmix64_next(state)
    u = float(z >> np.uint64(11)) * _INV_2POW53
    if u < 1.0e-16:
        u = 1.0e-16
    return u, s


@njit(inline="always")
def rand_normal_pair(state: np.uint64) -> tuple[float, float, np.uint64]:
    """Return two independent standard normal float64 values via Box-Muller."""
    u1, s = rand_u01(state)
    u2, s = rand_u01(s)
    r = np.sqrt(-2.0 * np.log(u1))
    ang = _TWO_PI * u2
    return r * np.cos(ang), r * np.sin(ang), s


@njit(inline="always")
def rand_normal(state: np.uint64) -> tuple[float, np.uint64]:
    """Return one standard normal float64 value and updated state."""
    n0, _, s = rand_normal_pair(state)
    return n0, s


@njit(inline="always")
def rand_int(state: np.uint64, high: int) -> tuple[np.int64, np.uint64]:
    """Return uniform integer in [0, high) and updated state."""
    z, s = splitmix64_next(state)
    if high <= 1:
        return np.int64(0), s
    return np.int64(z % np.uint64(high)), s
