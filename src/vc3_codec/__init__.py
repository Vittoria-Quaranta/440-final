import struct
import sys

import numpy as np

from vc3_codec.compression import compress, decompress
from vc3_codec.header import AudioHeader, Vc3Version
from vc3_codec.numerical_analysis import decode_residuals, encode_residuals
from vc3_codec.types_and_constants import (
    LITTLE_ENDIAN_4_BYTE_INT,
    LITTLE_ENDIAN_8_BYTE_INT,
    Int64Array,
)
from vc3_codec.vc3 import read_vc3, write_vc3
from vc3_codec.wav import read_wav, write_wav
from vc3_codec.mdct import mdct, imdct
from vc3_codec.quantize import quantize, dequantize


def lossless_encode(
    header: AudioHeader, channels: Int64Array
) -> tuple[AudioHeader, bytes]:
    header.version = Vc3Version.LOSSLESS
    match header.samp_width:
        case 1 | 2: byte_width = LITTLE_ENDIAN_4_BYTE_INT
        case 4:     byte_width = LITTLE_ENDIAN_8_BYTE_INT
        case _:     raise ValueError(f"Unsupported sample width: {header.samp_width}")
    seeds = np.empty((header.n_channels, 5), dtype=np.int64)
    residuals_2d = []
    for i in range(header.n_channels):
        seed, residuals = encode_residuals(channels[:, i])
        seeds[i] = seed
        residuals_2d.append(residuals)
    residuals_2d = np.concatenate(residuals_2d)
    packed_seeds = np.asarray(seeds).astype(LITTLE_ENDIAN_4_BYTE_INT).tobytes()
    packed_residuals = compress(residuals_2d, byte_width)
    packed = b"".join([packed_seeds, packed_residuals])
    return header, packed


def lossy_encode(
    header: AudioHeader,
    channels: Int64Array,
    hop_length: np.int16,
    quant_step: np.int16,
) -> tuple[AudioHeader, bytearray]:
    header.version = Vc3Version.LOSSY
    quantized_2d = []
    for i in range(header.n_channels):
        transformed = mdct(channels[:, i], hop_length)
        quantized = quantize(transformed, quant_step, np.int32)
        quantized_2d.append(quantized.ravel())
    quantized_2d = np.concatenate(quantized_2d)
    packed_quantized = compress(quantized_2d, LITTLE_ENDIAN_4_BYTE_INT)
    prefix = struct.pack("<HH", hop_length, quant_step)
    packed = b"".join([prefix, packed_quantized])
    return header, packed


def smart_decode(
    header: AudioHeader, packed: bytes
) -> tuple[AudioHeader, Int64Array] | None:
    match header.version:
        case Vc3Version.LOSSLESS:
            match header.samp_width:
                case 1 | 2: byte_width = LITTLE_ENDIAN_4_BYTE_INT
                case 4:     byte_width = LITTLE_ENDIAN_8_BYTE_INT
                case _:     raise ValueError(f"unsupported sample width: {header.samp_width}")
            # each seed is 5 4-byte integers
            seeds_length = header.n_channels * 5 * 4
            packed_seeds = packed[:seeds_length]
            packed = packed[seeds_length:]
            seeds = (
                np.frombuffer(packed_seeds, dtype=LITTLE_ENDIAN_4_BYTE_INT)
                .astype(np.int64)
                .reshape(header.n_channels, 5)
            )
            residuals_2d = decompress(packed, byte_width)
            n_residual = max(header.n_frames - 5, 0)
            channels = np.empty((header.n_frames, header.n_channels), dtype=np.int64)
            for i in range(header.n_channels):
                residuals = residuals_2d[i * n_residual : (i + 1) * n_residual]
                channels[:, i] = decode_residuals(seeds[i], residuals)[
                    : header.n_frames
                ]
        case Vc3Version.LOSSY:
            # prefix is 2 2-byte ints
            prefix_length = 2 * 2
            hop_length, quant_step = struct.unpack("<HH", packed[:prefix_length])
            packed = packed[prefix_length:]
            quantized_2d = decompress(packed, LITTLE_ENDIAN_4_BYTE_INT).reshape(
                -1, header.n_channels
            )
            channels = np.empty((header.n_frames, header.n_channels), dtype=np.int64)
            for i in range(header.n_channels):
                quantized = quantized_2d[:, i].reshape(-1, hop_length)
                transformed = dequantize(quantized, quant_step)
                channels[:, i] = imdct(transformed, header.n_frames)
        case _:
            print(f"Unimplemented VC3 version: {header.version}")
            return None
    return header, channels


def encode():
    if len(sys.argv) < 4:
        print("bad args; need input.wav output.vc3 version")
        return
    header, channels = read_wav(sys.argv[1])
    match sys.argv[3]:
        case "lossless":
            header, packed = lossless_encode(header, channels)
        case "lossy":
            hop_length = 512 if len(sys.argv) < 5 else int(sys.argv[4])
            quant_step = 512 if len(sys.argv) < 6 else int(sys.argv[5])
            header, packed = lossy_encode(header, channels, hop_length, quant_step)
        case _:
            print(f"Unimplemented VC3 version: {sys.argv[3]}")
            return
    write_vc3(sys.argv[2], header, packed)


def decode():
    if len(sys.argv) != 3:
        print("bad args; need input.vc3 output.wav")
        return
    result = read_vc3(sys.argv[1])
    if result is None:
        return
    header, packed = result
    result = smart_decode(header, packed)
    if result is None:
        return
    header, channels = result
    write_wav(sys.argv[2], header, channels)
