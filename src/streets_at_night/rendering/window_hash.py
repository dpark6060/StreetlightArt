"""The window renderers' shared random hash: a numpy port of the WGSL one.

``gpu/shaders/city_buildings.wgsl`` draws every window's randomness from
``rand01`` (a chain of PCG hashes). The CPU building pass and the window table
use this port, so both renderers make the same draws from the same keys.
"""

import numpy as np

_U32 = np.uint32


def pcg(v: np.ndarray) -> np.ndarray:
    """PCG hash of uint32 values (wraps like WGSL u32 arithmetic)."""
    with np.errstate(over="ignore"):  # wraparound is the point; numpy scalars warn on it
        state = v * _U32(747796405) + _U32(2891336453)
        word = ((state >> ((state >> _U32(28)) + _U32(4))) ^ state) * _U32(277803737)
    return (word >> _U32(22)) ^ word


def rand01(a: object, b: object, c: object, d: object, salt: int) -> np.ndarray:
    """Uniform float32 in [0, 1] from a four-part key and a salt, as WGSL rand01.

    Args:
        a: First key part (int or uint32 array; arrays broadcast).
        b: Second key part.
        c: Third key part.
        d: Fourth key part.
        salt (int): Which draw this is for the key.

    Returns:
        np.ndarray: float32 values, broadcast over the key parts.
    """
    parts = [np.asarray(part, dtype=_U32) for part in (a, b, c, d)]
    h = pcg(parts[0] ^ pcg(parts[1] ^ pcg(parts[2] ^ pcg(parts[3] ^ pcg(_U32(salt))))))
    return np.asarray(h, dtype=_U32).astype(np.float32) / np.float32(4294967295.0)
