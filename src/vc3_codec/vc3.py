import numpy as np
from numpy.typing import NDArray

from vc3_codec.header import VC3_HEADER_STRUCT, AudioHeader
from vc3_codec.types_and_constants import LITTLE_ENDIAN_4_BYTE_INT


def write_vc3(destination: str, header: AudioHeader, packed: bytes):
    "Writes a VC3 file."
    packed_header = header.to_vc3_header()
    with open(destination, "wb") as f:
        f.write(packed_header)
        f.write(packed)


def read_vc3(source: str) -> tuple[AudioHeader, bytes] | None:
    "Reads a VC3 file."
    with open(source, "rb") as f:
        packed_header = f.read(VC3_HEADER_STRUCT.size)
        header = AudioHeader.from_vc3_header(packed_header)
        if header is None:
            print(f"{source} is not a VC3 file")
            return None
        packed = f.read()
    return header, packed
