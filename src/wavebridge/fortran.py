"""Reading and writing Fortran sequential unformatted files (gfortran/ifort)."""

from __future__ import annotations

import struct

import numpy as np

from .errors import WaveBridgeError

_MAX_SUBRECORD = 2**31 - 9


class FortranReader:
    """Iterate over the records of a file, joining split records (> 2 GiB)."""

    def __init__(self, path):
        self.path = str(path)
        self._f = open(path, "rb")
        self._f.seek(0, 2)
        self.size = self._f.tell()
        self._f.seek(0)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._f.close()

    def at_end(self) -> bool:
        return self._f.tell() >= self.size

    def _marker(self) -> int:
        raw = self._f.read(4)
        if len(raw) != 4:
            raise WaveBridgeError(f"{self.path}: file ends in the middle of a record (truncated?)")
        return struct.unpack("<i", raw)[0]

    def record(self) -> bytes:
        parts = []
        while True:
            head = self._marker()
            n = abs(head)
            if self._f.tell() + n + 4 > self.size:
                raise WaveBridgeError(
                    f"{self.path}: not a readable Fortran file, or the file is truncated"
                )
            parts.append(self._f.read(n))
            tail = self._marker()
            if abs(tail) != n:
                raise WaveBridgeError(f"{self.path}: damaged record (markers {head} and {tail})")
            if head >= 0:  # a negative head means that the record goes on
                break
        return parts[0] if len(parts) == 1 else b"".join(parts)

    def rows(self, count: int, n: int) -> np.ndarray:
        """`count` records of n doubles each, as a (count, n) array."""
        kind = np.dtype([("head", "<i4"), ("data", "<f8", (n,)), ("tail", "<i4")])
        start = self._f.tell()
        raw = self._f.read(count * kind.itemsize)
        if len(raw) == count * kind.itemsize:
            table = np.frombuffer(raw, kind)
            if (table["head"] == 8 * n).all() and (table["tail"] == 8 * n).all():
                return np.ascontiguousarray(table["data"])
        self._f.seek(start)  # unusual or damaged: let the careful way decide
        return np.array([self.doubles() for _ in range(count)])

    def ints(self) -> np.ndarray:
        return np.frombuffer(self.record(), "<i4")

    def doubles(self) -> np.ndarray:
        return np.frombuffer(self.record(), "<f8")


class FortranWriter:
    def __init__(self, path):
        self._f = open(path, "wb")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._f.close()

    def record(self, *arrays) -> None:
        data = b"".join(a if isinstance(a, bytes) else np.asarray(a).tobytes() for a in arrays)
        n = len(data)
        if n <= _MAX_SUBRECORD:
            mark = struct.pack("<i", n)
            self._f.write(mark + data + mark)
            return
        pos = 0
        while pos < n:
            size = min(_MAX_SUBRECORD, n - pos)
            more = pos + size < n
            self._f.write(struct.pack("<i", -size if more else size))
            self._f.write(data[pos : pos + size])
            self._f.write(struct.pack("<i", -size if pos > 0 else size))
            pos += size

    def ints(self, *values) -> None:
        self.record(*[np.asarray(v, "<i4") for v in values])

    def doubles(self, *values) -> None:
        self.record(*[np.asarray(v, "<f8") for v in values])
