"""A shader's uniform struct as named members, so nothing counts float positions."""

import typing as t

import numpy as np

_VEC4_BYTES: int = 16


class UniformBlock:
    """The members of one WGSL uniform struct, in order, each a whole number of vec4s."""

    def __init__(self, members: dict[str, int]) -> None:
        """Describe a struct.

        Args:
            members: How many vec4s each member takes, by its name in the struct,
                in the struct's order: 1 for a vec4, 4 for a mat4x4.
        """
        self.members = members

    @property
    def size(self) -> int:
        """Bytes of the packed block."""
        return sum(self.members.values()) * _VEC4_BYTES

    def pack(self, values: dict[str, t.Any]) -> bytes:
        """Pack every member's values as little-endian float32.

        Args:
            values: Each member's floats, in any shape that fills its vec4s.

        Returns:
            ``size`` bytes.

        Raises:
            ValueError: A member is missing, unknown, or has the wrong number of values.
        """
        if values.keys() != self.members.keys():
            raise ValueError(f"Uniform members differ: {values.keys() ^ self.members.keys()}")
        rows = [
            np.asarray(values[name], dtype="<f4").reshape(count, 4)
            for name, count in self.members.items()
        ]
        return np.concatenate(rows).tobytes()

    def unpack(self, data: bytes) -> dict[str, np.ndarray]:
        """Each member's values back out of a packed block.

        Args:
            data: Bytes from ``pack``.

        Returns:
            (4,) float32 for a member of one vec4, else (N, 4), by name.
        """
        rows = np.frombuffer(data, dtype="<f4").reshape(-1, 4)
        unpacked, start = {}, 0
        for name, count in self.members.items():
            unpacked[name] = rows[start] if count == 1 else rows[start:start + count]
            start += count
        return unpacked
