import enum
import struct


class Vc3Version(enum.IntEnum):
    UNDEFINED = 0  # no version specified
    LOSSLESS = 1   # lossless encoding
    LOSSY = 2      # lossy encoding


# define the VC3 file header
#
# struct syntax:
# - `<` means little-endian
# - `4s` is a 4-byte string (the type signature)
# - `I` is an unsigned 4-byte int
# - `H` is an unsigned 2-byte int
# - `B` is an unsigned 1-byte int / char
#
# VC3 header format: 17 bytes
# bytes 0-3:    type signature
# byte  4:      version
# bytes 5-8:    sample rate
# bytes 9-10:   sample width
# bytes 11-12:  number of channels
# bytes 13-16:  number of frames
VC3_HEADER_STRUCT = struct.Struct("<4sBIHHI")
# the 4-byte type signature at the start of the file header
VC3_TYPE_SIGNATURE = b"VC3 "


class AudioHeader:
    def __init__(
        self,
        version: Vc3Version,
        samp_rate: int,
        samp_width: int,
        n_channels: int,
        n_frames: int,
    ):
        self.version = version
        self.samp_rate = samp_rate
        self.samp_width = samp_width
        self.n_channels = n_channels
        self.n_frames = n_frames

    def to_vc3_header(self) -> bytes:
        return VC3_HEADER_STRUCT.pack(
            VC3_TYPE_SIGNATURE,
            self.version,
            self.samp_rate,
            self.samp_width,
            self.n_channels,
            self.n_frames,
        )

    @staticmethod
    def from_vc3_header(packed: bytes) -> AudioHeader | None:
        type_sig, version, samp_rate, samp_width, n_channels, n_frames = (
            VC3_HEADER_STRUCT.unpack(packed)
        )
        if type_sig != VC3_TYPE_SIGNATURE:
            # not a VC3 file
            return None
        return AudioHeader(version, samp_rate, samp_width, n_channels, n_frames)
