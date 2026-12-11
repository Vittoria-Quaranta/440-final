"""Plot the lossy VC3 compression ratio as a function of hop length and quantization.

For every combination of hop length and quantization step this script encodes a
sample WAV with the lossy VC3 codec, records the encoded size, and renders the
compression ratio (original WAV size / encoded size) as an annotated 2D heatmap.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from vc3_codec import lossy_encode
from vc3_codec.vc3 import write_vc3
from vc3_codec.wav import read_wav

HOP_LENGTHS = [16, 32, 64, 128, 256, 512, 1024]
QUANT_STEPS = [128, 512, 1024, 2048, 4096]

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

SAMPLE_WAV = PROJECT_ROOT / "sample-wavs" / "sample-9s.wav"


def compression_ratio(
    header,
    channels,
    hop_length: int,
    quant_step: int,
    original_size: int,
    work_dir: Path,
) -> float:

    encoded = work_dir / f"{hop_length}-{quant_step}.vc3"

    _, packed = lossy_encode(header, channels, hop_length, quant_step)
    write_vc3(str(encoded), header, packed)

    ratio = original_size / encoded.stat().st_size

    encoded.unlink(missing_ok=True)

    return ratio


def plot_heatmap(
    ratios: np.ndarray,
    source_name: str,
    destination: Path,
) -> None:
    figure, axes = plt.subplots(figsize=(9, 6))

    image = axes.imshow(ratios, origin="lower", cmap="viridis", aspect="auto")
    colorbar = figure.colorbar(image, ax=axes)
    colorbar.set_label("compression ratio (original / encoded)")

    axes.set_xticks(range(len(QUANT_STEPS)), QUANT_STEPS)
    axes.set_yticks(range(len(HOP_LENGTHS)), HOP_LENGTHS)
    axes.set_xlabel("quantization step")
    axes.set_ylabel("hop length")
    axes.set_title(f"VC3 (lossy) compression ratio: {source_name} (higher is better)")

    threshold = (ratios.min() + ratios.max()) / 2
    for row in range(len(HOP_LENGTHS)):
        for column in range(len(QUANT_STEPS)):
            value = ratios[row, column]
            axes.text(
                column,
                row,
                f"{value:.2f}x",
                ha="center",
                va="center",
                color="black" if value > threshold else "white",
            )

    figure.tight_layout()
    figure.savefig(destination, dpi=150)
    plt.close(figure)


def main() -> int:
    header, channels = read_wav(str(SAMPLE_WAV))
    original_size = SAMPLE_WAV.stat().st_size

    work_dir = Path(tempfile.mkdtemp(prefix="vc3-hop-quant-"))

    ratios = np.empty((len(HOP_LENGTHS), len(QUANT_STEPS)))

    for row, hop_length in enumerate(HOP_LENGTHS):
        for column, quant_step in enumerate(QUANT_STEPS):
            ratios[row, column] = compression_ratio(
                header, channels, hop_length, quant_step, original_size, work_dir
            )

    work_dir.rmdir()

    plot_heatmap(ratios, SAMPLE_WAV.name, PROJECT_ROOT / "hop-vs-quant.png")

    return 0


main()
