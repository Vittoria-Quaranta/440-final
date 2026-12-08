import numpy as np


def quantize(sequence, step, dtype):
    return np.round(sequence / step).astype(dtype)


def dequantize(quantized, step):
    return quantized.astype(np.int64) * step
