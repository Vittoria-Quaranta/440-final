"""Benchmark the VC3 codec (lossless and lossy) against MP3, WavPack, and FLAC.

For every WAV file in the test directory this script:

1. encodes the WAV with each codec, timing the encode,
2. records the encoded size,
3. decodes the encoded file, timing the decode,

and then reports the average encode time, decode time, and compression ratio
for each codec.
"""

from __future__ import annotations

import csv
import shutil
import statistics
import subprocess
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from vc3_codec import lossless_encode, lossy_encode, smart_decode
from vc3_codec.vc3 import read_vc3, write_vc3
from vc3_codec.wav import read_wav, write_wav

EncodeFn = Callable[[str, str], None]
DecodeFn = Callable[[str, str], None]


@dataclass(frozen=True)
class Codec:
    name: str
    extension: str
    encode: EncodeFn
    decode: DecodeFn


@dataclass
class Measurement:
    codec: str
    source: str
    encode_time: float
    decode_time: float
    original_size: int
    encoded_size: int

    @property
    def compression_ratio(self) -> float:
        return self.original_size / self.encoded_size


def _run_ffmpeg(args: list[str]) -> None:
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-v", "error", "-nostdin", "-y", *args],
        capture_output=True,
        text=True,
        check=False,
    )


def make_ffmpeg_codec(
    name: str,
    extension: str,
    encode_args: list[str],
) -> Codec:
    def encode(source: str, destination: str) -> None:
        _run_ffmpeg(["-i", source, *encode_args, destination])

    def decode(source: str, destination: str) -> None:
        _run_ffmpeg(["-i", source, "-c:a", "pcm_s16le", destination])

    return Codec(name, extension, encode, decode)


def make_vc3_codec(
    mode: str,
    hop_length: int,
    quant_step: int,
) -> Codec:
    def encode(source: str, destination: str) -> None:
        header, channels = read_wav(source)
        if mode == "lossless":
            header, packed = lossless_encode(header, channels)
        else:
            header, packed = lossy_encode(header, channels, hop_length, quant_step)
        write_vc3(destination, header, packed)

    def decode(source: str, destination: str) -> None:
        result = read_vc3(source)
        header, channels = smart_decode(*result)
        write_wav(destination, header, channels)

    return Codec(f"vc3-{mode}", ".vc3", encode, decode)


def benchmark_file(
    codec: Codec,
    source: Path,
    work_dir: Path,
) -> Measurement:
    encoded = work_dir / f"{source.stem}.{codec.name}{codec.extension}"
    decoded = work_dir / f"{source.stem}.{codec.name}-decoded.wav"

    encode_times: list[float] = []
    decode_times: list[float] = []
    encoded_size = 0

    start = time.perf_counter()
    codec.encode(str(source), str(encoded))
    encode_times.append(time.perf_counter() - start)

    encoded_size = encoded.stat().st_size

    start = time.perf_counter()
    codec.decode(str(encoded), str(decoded))
    decode_times.append(time.perf_counter() - start)

    encoded.unlink(missing_ok=True)
    decoded.unlink(missing_ok=True)

    return Measurement(
        codec=codec.name,
        source=source.name,
        encode_time=statistics.fmean(encode_times),
        decode_time=statistics.fmean(decode_times),
        original_size=source.stat().st_size,
        encoded_size=encoded_size,
    )


def export_summary_csv(
    measurements: list[Measurement],
    codecs: list[Codec],
    destination: Path,
) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)

    with destination.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            ["Codec", "Average Encode (s)", "Average Decode (s)", "Average Ratio"]
        )

        for codec in codecs:
            rows = [m for m in measurements if m.codec == codec.name]
            if not rows:
                writer.writerow([codec.name, "", "", ""])
                continue
            avg_encode = statistics.fmean(m.encode_time for m in rows)
            avg_decode = statistics.fmean(m.decode_time for m in rows)
            avg_ratio = statistics.fmean(m.compression_ratio for m in rows)
            writer.writerow(
                [
                    codec.name,
                    f"{avg_encode:.4f}",
                    f"{avg_decode:.4f}",
                    f"{avg_ratio:.2f}",
                ]
            )


def main() -> int:

    if shutil.which("ffmpeg") is None:
        print("error: ffmpeg is required!")
        return 1

    samples_dir = Path(__file__).resolve().parent.parent.parent / "sample-wavs"
    wav_files = sorted(samples_dir.glob("*.wav"))

    codecs = [
        make_vc3_codec("lossless", 512, 512),
        make_vc3_codec("lossy", 512, 512),
        make_ffmpeg_codec("mp3", ".mp3", ["-c:a", "libmp3lame", "-b:a", "192k"]),
        make_ffmpeg_codec("wavpack", ".wv", ["-c:a", "wavpack"]),
        make_ffmpeg_codec("flac", ".flac", ["-c:a", "flac"]),
    ]

    work_dir = Path(tempfile.mkdtemp(prefix="vc3-benchmark-"))
    measurements: list[Measurement] = []

    for file in wav_files:
        for codec in codecs:
            measurement = benchmark_file(codec, file, work_dir)
            measurements.append(measurement)

    shutil.rmtree(work_dir, ignore_errors=True)

    results_path = Path(__file__).resolve().parent.parent.parent / "comparisons.csv"
    export_summary_csv(measurements, codecs, results_path)

    return 0


main()
