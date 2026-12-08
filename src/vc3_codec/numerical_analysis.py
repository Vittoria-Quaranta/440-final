import numpy as np

from vc3_codec.types_and_constants import Int64Array, Int64OrArray


def fivepoint_endpoint(
    f0: Int64OrArray,
    f1: Int64OrArray,
    f2: Int64OrArray,
    f3: Int64OrArray,
    f4: Int64OrArray,
) -> Int64OrArray:
    "Estimates the derivative using the five-point endpoint formula."
    return (25 * f4 - 48 * f3 + 36 * f2 - 16 * f1 + 3 * f0) // 12


def encode_residuals(sequence: Int64Array) -> tuple[Int64Array, Int64Array]:
    """
    Predicts the next value in the sequence using the five-point endpoint
    derivative and stores the differences (the residual).  Returns the first
    5 values in the sequence, and the next n - 5 residuals.
    """
    n = len(sequence)
    if n <= 5:
        # nothing to compress
        seed = np.zeros(5, dtype=np.int64)
        seed[:n] = sequence
        return seed, np.empty(0, dtype=np.int64)
    seed = sequence[:5].copy()
    # approximate derivative with 5-point endpoint formula
    f4 = sequence[4 : n - 1]
    f3 = sequence[3 : n - 2]
    f2 = sequence[2 : n - 3]
    f1 = sequence[1 : n - 4]
    f0 = sequence[0 : n - 5]
    derivatives = fivepoint_endpoint(f0, f1, f2, f3, f4)
    # find residual between calculated derivative and real difference
    differences = sequence[5:] - f4
    residuals = derivatives - differences
    return seed, residuals


def decode_residuals(seed: Int64Array, residuals: Int64Array) -> Int64Array:
    "Decodes residuals produced by `encode_residuals`."
    n = len(seed) + len(residuals)
    sequence = np.empty(n, dtype=np.int64)
    sequence[: len(seed)] = seed
    for i in range(5, n):
        # reconstruct original audio by reversing residual calculation
        f0, f1, f2, f3, f4 = (
            sequence[i - 5],
            sequence[i - 4],
            sequence[i - 3],
            sequence[i - 2],
            sequence[i - 1],
        )
        derivative = fivepoint_endpoint(f0, f1, f2, f3, f4)
        difference = derivative - residuals[i - 5]
        sequence[i] = f4 + difference
    return sequence
