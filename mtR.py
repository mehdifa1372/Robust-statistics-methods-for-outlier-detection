"""Generate random variates using R's Mersenne Twister stream."""

from __future__ import annotations

from typing import Any

import numpy as np


_UINT32_MASK = 0xFFFFFFFF
_RNG_KIND_MERSENNE_TWISTER = 3
_RNG_KIND_INVERSION = 4
_RNG_KIND_REJECTION = 1
_RNG_KIND_CODE = (
    _RNG_KIND_MERSENNE_TWISTER
    + 100 * _RNG_KIND_INVERSION
    + 10000 * _RNG_KIND_REJECTION
)
_N = 624
_M = 397
_MATRIX_A = 0x9908B0DF
_UPPER_MASK = 0x80000000
_LOWER_MASK = 0x7FFFFFFF
_stream_state: tuple[np.ndarray, int] | None = None


def _r_seed(seed: int) -> tuple[np.ndarray, int]:
    """Build the initial MT state using R's seed initialization procedure."""
    value = int(seed) & _UINT32_MASK
    for _ in range(50):
        value = (69069 * value + 1) & _UINT32_MASK
    words = np.empty(_N, dtype=np.uint32)
    for i in range(_N + 1):
        value = (69069 * value + 1) & _UINT32_MASK
        if i:
            words[i - 1] = value
    if not np.any(words):
        words[0] = 1
    return words, _N


def _load_state(state: Any) -> tuple[np.ndarray, int]:
    values = np.asarray(state).reshape(-1)
    if values.size != 626:
        raise ValueError("Rstate must contain 626 integers from R's .Random.seed.")
    if int(values[0]) % 100 != _RNG_KIND_MERSENNE_TWISTER:
        raise ValueError("Rstate must use the Mersenne Twister generator.")
    position = int(values[1])
    if not 0 <= position <= _N:
        raise ValueError("Rstate contains an invalid Mersenne Twister position.")
    keys = np.asarray(values[2:], dtype=np.int64).astype(np.uint32)
    return keys.copy(), position


def _state_vector(state: tuple[np.ndarray, int]) -> np.ndarray:
    keys, position = state
    unsigned = np.concatenate(([position], keys.astype(np.uint64))).astype(np.uint32)
    return np.concatenate(
        (np.asarray([_RNG_KIND_CODE], dtype=np.int64), unsigned.astype(np.int64))
    ).astype(np.int32)


def _uint32(state: tuple[np.ndarray, int]) -> tuple[int, tuple[np.ndarray, int]]:
    keys, position = state
    if position >= _N:
        for i in range(_N):
            y = (int(keys[i]) & _UPPER_MASK) | (int(keys[(i + 1) % _N]) & _LOWER_MASK)
            keys[i] = np.uint32(
                int(keys[(i + _M) % _N]) ^ (y >> 1) ^ (_MATRIX_A if y & 1 else 0)
            )
        position = 0
    y = int(keys[position])
    position += 1
    y ^= y >> 11
    y ^= (y << 7) & 0x9D2C5680
    y ^= (y << 15) & 0xEFC60000
    y ^= y >> 18
    return y & _UINT32_MASK, (keys, position)


def mtR(
    n: int = 1,
    distrib: Any = None,
    Rstate: Any = None,
    *,
    return_state: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Generate uniforms or normals matching R's Mersenne Twister generator.

    ``distrib=0`` generates uniforms on [0, 1); any other scalar generates
    standard normals. A three-element ``distrib`` specifies a uniform range
    ``[low, high]`` or a normal distribution ``(mean, standard deviation)``.
    A nonnegative scalar ``Rstate`` initializes the stream; a negative value
    continues the current stream. A 626-element R ``.Random.seed`` vector
    resumes a saved stream. Set ``return_state`` to also return the updated
    R-compatible state vector.
    """
    global _stream_state

    if isinstance(n, bool) or int(n) != n or int(n) < 0:
        raise ValueError("n must be a nonnegative integer.")
    count = int(n)

    if Rstate is None:
        state = _r_seed(0)
        _stream_state = state
    elif np.asarray(Rstate).ndim == 0:
        seed = int(Rstate)
        if seed < 0:
            if _stream_state is None:
                _stream_state = _r_seed(0)
            state = _stream_state
        else:
            state = _r_seed(seed)
            _stream_state = state
    else:
        state = _load_state(Rstate)
        _stream_state = state

    spec = np.asarray([] if distrib is None else distrib, dtype=float).reshape(-1)
    if spec.size == 0:
        kind, first, second = 0, 0.0, 1.0
    elif spec.size == 1:
        kind, first, second = int(spec[0]), 0.0, 1.0
    elif spec.size == 3:
        kind, first, second = int(spec[0]), float(spec[1]), float(spec[2])
    else:
        raise ValueError("distrib must be empty, scalar, or [type, parameter1, parameter2].")
    if not np.all(np.isfinite(spec)):
        raise ValueError("distrib values must be finite.")
    if spec.size == 3 and ((kind == 0 and spec[2] < spec[1]) or (kind != 0 and second < 0)):
        raise ValueError("Uniform limits must be ordered and a normal scale must be nonnegative.")

    uniforms = np.empty(count, dtype=float)
    for i in range(count):
        word, state = _uint32(state)
        uniform = word / 4294967296.0
        if uniform <= 0.0:
            uniform = 0.5 / 4294967296.0
        elif uniform >= 1.0:
            uniform = 1.0 - 0.5 / 4294967296.0
        uniforms[i] = uniform
    _stream_state = state

    if kind == 0:
        values = first + (float(spec[2]) - first) * uniforms if spec.size == 3 else uniforms
    else:
        try:
            from scipy.special import ndtri

            normals = ndtri(uniforms)
        except ImportError:
            from statistics import NormalDist

            inverse = np.frompyfunc(NormalDist().inv_cdf, 1, 1)
            clipped = np.clip(uniforms, np.finfo(float).tiny, 1.0 - np.finfo(float).eps)
            normals = inverse(clipped).astype(float)
        values = first + second * normals if spec.size == 3 else normals

    if return_state:
        return values, _state_vector(state)
    return values


__all__ = ["mtR"]
