import numpy as np
from scipy.fft import dct
from vc3_codec.types_and_constants import Int64Array


def sine_window(n):
    return np.sin(np.pi * (np.arange(2 * n) + 0.5) / (2 * n))


def mdct(sequence: Int64Array, hop_length: np.int16):
    """
    The Modified Discrete Cosine Transform.  Uses the Discrete Cosine Transform
    Type-IV, which in turn uses the Fast Fourer Transform.
    """
    assert hop_length & 1 == 0, "hop length must be even"
    sequence = np.asarray(sequence, dtype=np.float64)
    # pad sequence at both start and end, keeping it divisible into hops
    sequence = np.pad(
        sequence, (hop_length, hop_length + (-len(sequence)) % hop_length)
    )
    # break into frames
    frames = np.lib.stride_tricks.sliding_window_view(sequence, 2 * hop_length)[
        ::hop_length
    ]
    # apply DCT-IV
    a, b, c, d = np.split(frames * sine_window(hop_length), 4, axis=1)
    folded = np.hstack((-c[:, ::-1] - d, a - b[:, ::-1]))
    return dct(folded, type=4, axis=1) / 2


def imdct(transformed, sequence_length: np.int16):
    "The Inverse Modified Discrete Cosine Transform."
    transform_length, hop_length = transformed.shape
    # reverse the DCT-IV
    p, q = np.split(dct(transformed, type=4, axis=1) / hop_length, 2, axis=1)
    frames = np.hstack((q, -q[:, ::-1], -p[:, ::-1], -p)) * sine_window(hop_length)
    # rebuild original sequence
    sequence = np.zeros((transform_length + 1) * hop_length)
    for i, frame in enumerate(frames):
        sequence[i * hop_length : (i + 2) * hop_length] += frame
    # remove the added padding
    sequence = sequence[hop_length : hop_length + sequence_length]
    # convert back to ints, applying the proper rounding and clipping
    info = np.iinfo(np.int64)
    return np.clip(np.rint(sequence), info.min, info.max).astype(np.int64)
