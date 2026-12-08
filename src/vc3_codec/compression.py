import zlib

import numpy as np

from vc3_codec.types_and_constants import (
    LITTLE_ENDIAN_4_BYTE_INT,
    LITTLE_ENDIAN_8_BYTE_INT,
    Int64Array,
)


def compress(data: Int64Array, dtype) -> bytes:
    raw = data.astype(dtype).tobytes()
    # level 6 is default compression, level 9 is max
    packed = zlib.compress(raw, level=9)
    return packed


def decompress(packed: bytes, dtype) -> Int64Array:
    raw = zlib.decompress(packed)
    data = np.frombuffer(raw, dtype=dtype).astype(np.int64)
    return data
