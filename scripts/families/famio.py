"""Binary batch format shared by the family generators and tests/common/family_matrices.hpp.

Layout (little endian):
  bytes  0..7   magic "DGEEVFAM"
  bytes  8..11  int32 version (1)
  bytes 12..15  int32 n
  bytes 16..23  int64 batch
  bytes 24..31  reserved (0)
  then batch * n * n float64, matrix after matrix, each COLUMN-major (LAPACK layout, lda = n).
"""
import struct
import numpy as np

MAGIC = b"DGEEVFAM"


def write_batch(path, mats):
    """mats: array (batch, n, n) in natural (row, col) indexing; stored column-major."""
    mats = np.asarray(mats, dtype=np.float64)
    assert mats.ndim == 3 and mats.shape[1] == mats.shape[2]
    b, n, _ = mats.shape
    with open(path, "wb") as f:
        f.write(MAGIC + struct.pack("<iiqq", 1, n, b, 0))
        # column-major per matrix == C-order of the transpose
        f.write(np.ascontiguousarray(mats.transpose(0, 2, 1)).tobytes())


def read_batch(path):
    with open(path, "rb") as f:
        h = f.read(32)
        assert h[:8] == MAGIC
        ver, n, b, _ = struct.unpack("<iiqq", h[8:])
        data = np.frombuffer(f.read(), dtype=np.float64).reshape(b, n, n)
    return data.transpose(0, 2, 1).copy()
